"""QLoRA on assistant tool actions only, then paired unconstrained local inference."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import torch
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, set_seed

from .investigation import Session
from .online import outcomes


def prefix(tok,msgs):
    return tok.apply_chat_template(msgs,tokenize=True,return_dict=False,add_generation_prompt=True,
                                   enable_thinking=False)


def examples(path,tok):
    result=[]
    for line in path.read_text().splitlines():
        messages=json.loads(line)["messages"]
        for i,m in enumerate(messages):
            if m["role"]=="assistant":
                ins=prefix(tok,messages[:i])
                answer=tok.encode(m["content"],add_special_tokens=False)+[tok.eos_token_id]
                result.append(dict(input_ids=ins+answer,labels=[-100]*len(ins)+answer))
    return result


def batcher(pad):
    def collate(rows):
        length=max(len(r["input_ids"]) for r in rows)
        ids=[]; masks=[]; targets=[]
        for r in rows:
            n=length-len(r["input_ids"])
            ids.append([pad]*n+r["input_ids"])
            masks.append([0]*n+[1]*(length-n))
            targets.append([-100]*n+r["labels"])
        keep=1+max(sum(t!=-100 for t in r["labels"]) for r in rows)
        return dict(input_ids=torch.tensor(ids),attention_mask=torch.tensor(masks),
                    labels=torch.tensor(targets)[:,-keep:].contiguous(),logits_to_keep=keep)
    return collate


def load_model(path,training):
    tok=AutoTokenizer.from_pretrained(path)
    m=AutoModelForCausalLM.from_pretrained(path,device_map={"":0},dtype=torch.bfloat16)
    m.config.use_cache=not training
    m=prepare_model_for_kbit_training(m,use_gradient_checkpointing=training,
                                      gradient_checkpointing_kwargs={"use_reentrant":False})
    return tok,m


def train(args):
    args.out.mkdir(parents=True,exist_ok=False)
    set_seed(71)
    tok,base=load_model(args.model,True)
    model=get_peft_model(base,LoraConfig(task_type="CAUSAL_LM",r=8,lora_alpha=16,
                  target_modules=["q_proj","k_proj","v_proj","o_proj"]))
    model.train()  # activate gradient checkpointing during the backward-pass probe
    train=examples(args.data/"train.jsonl",tok)
    val=examples(args.data/"val.jsonl",tok)
    collate=batcher(tok.pad_token_id)
    # Longest two genuine training turns; a backward pass without an optimizer update.
    worst=collate(sorted(train,key=lambda r:len(r["input_ids"]),reverse=True)[:2])
    worst={k:v.cuda() if isinstance(v,torch.Tensor) else v for k,v in worst.items()}
    torch.cuda.reset_peak_memory_stats()
    t=perf_counter()
    with torch.autocast("cuda",dtype=torch.bfloat16):
        model(**worst).loss.backward()
    torch.cuda.synchronize()
    seconds=perf_counter()-t
    probe=dict(gpu=torch.cuda.get_device_name(),capacity_GiB=torch.cuda.get_device_properties(0).total_memory/2**30,
               peak_GiB=torch.cuda.max_memory_allocated()/2**30,seconds=seconds,
               real_tokens_per_s=int(worst["attention_mask"].sum())/seconds)
    (args.out/"gpu_probe.json").write_text(json.dumps(probe,indent=2))
    model.zero_grad(set_to_none=True)
    del worst
    model.print_trainable_parameters()
    config=TrainingArguments(output_dir=str(args.out),num_train_epochs=2,per_device_train_batch_size=2,
               per_device_eval_batch_size=2,gradient_accumulation_steps=4,learning_rate=1e-4,
               bf16=True,prediction_loss_only=True,logging_steps=10,eval_strategy="epoch",
               save_strategy="no",report_to="none",seed=71)
    trainer=Trainer(model=model,args=config,train_dataset=train,eval_dataset=val,data_collator=collate)
    result=trainer.train()
    trainer.save_metrics("train",result.metrics)
    trainer.save_state()
    model.save_pretrained(args.out/"adapter")
    tok.save_pretrained(args.out/"adapter")


def generate(model,tok,msgs):
    ids=torch.tensor([prefix(tok,msgs)],device="cuda")
    start=perf_counter()
    with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16):
        seq=model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),do_sample=False,
                           max_new_tokens=40,use_cache=True,pad_token_id=tok.pad_token_id)
    tokens=seq[0,ids.shape[1]:].tolist()
    return tok.decode(tokens,skip_special_tokens=True),dict(input_tokens=ids.shape[1],output_tokens=len(tokens),
                                                           generation_ms=1000*(perf_counter()-start))


def evaluate(args):
    args.out.mkdir(parents=True,exist_ok=False)
    held=joblib.load(args.data/(args.split+".joblib"))
    tok,base=load_model(args.model,False)
    model=PeftModel.from_pretrained(base,args.adapter).eval()
    rows=[]; scores={}
    with (args.out/"traces.jsonl").open("x") as f:
        for j,(key,i,env,target) in enumerate(held):
            for arm in (("Base","SFT") if j%2==0 else ("SFT","Base")):
                s=Session(env)
                with model.disable_adapter() if arm=="Base" else nullcontext():
                    start=perf_counter()
                    while s.selected is None:
                        raw,cost=generate(model,tok,s.dialogue())
                        s.step(raw)
                        s.trace[-1].update(cost)
                    elapsed=(perf_counter()-start)*1000
                # No target labels, target scores or outcome-dependent feedback enter the session.
                y=target["y"]; p=target["scores"][s.selected];cut=target["cuts"][s.selected]
                metrics=outcomes(y,p,p>cut)
                verify=next((r["observation"] for r in s.trace if "supported" in r["observation"]),{})
                result=s.trace[-1]["observation"]["result"]
                row=dict(domain=env.domain,key=key,window=i,inc=env.inc,arm=arm,selected=s.selected,
                         n=len(y),positives=int(y.sum()),steps=len(s.trace),
                         fmt=sum(t["format_ok"] for t in s.trace),legal=sum(t["legal"] for t in s.trace),
                         verified=bool(verify),supported=verify.get("supported",False),
                         unsafe=bool(verify and not verify["safe"]),guard=result=="guard_rollback",
                         rollback=s.selected==env.inc,active_stop=result=="rollback",invalid=result=="invalid_rollback",
                         input_tokens=sum(t["input_tokens"] for t in s.trace),
                         output_tokens=sum(t["output_tokens"] for t in s.trace),ms=elapsed,cut=cut,**metrics)
                rows.append(row)
                f.write(json.dumps(dict(**row,spans=env.spans,diagnosis=env.profile,trace=s.trace))+"\n");f.flush()
                scores[f"{arm}_{key}"]=p
                scores[f"y_{key}"]=y
            print(key,flush=True)
    pd.DataFrame(rows).to_csv(args.out/"windows.csv",index=False)
    np.savez_compressed(args.out/"scores.npz",**scores)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage",choices=("train","evaluate"))
    ap.add_argument("--model",type=Path,default=Path("data/qwen3-8b-nf4"))
    ap.add_argument("--data",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--adapter",type=Path)
    ap.add_argument("--split",choices=("validation","evaluation"),default="evaluation")
    args=ap.parse_args()
    (train if args.stage=="train" else evaluate)(args)
