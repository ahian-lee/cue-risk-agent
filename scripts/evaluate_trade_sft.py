"""Paired batch-one NF4 inference on the same chronological development windows."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from cue_agent.pretrained import messages, prepare
from compare_pretrained import summary


def score_trade(model, tokenizer, label_ids, state, readout="native"):
    return score_messages(model, tokenizer, label_ids, messages(state), readout)


def score_messages(model, tokenizer, label_ids, prompt, readout):
    import torch
    ids = tokenizer.apply_chat_template(prompt, add_generation_prompt=True, tokenize=True,
                                        enable_thinking=False, return_dict=False, return_tensors="pt")
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        ids = ids.to("cuda")
        if readout == "native":
            pair = model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[0, -1, label_ids]
        else:
            # The active LoRA layers live inside this same backbone.
            lm = model.get_base_model() if hasattr(model, "get_base_model") else model
            hidden = lm.base_model(input_ids=ids, use_cache=False).last_hidden_state[0, -1]
            head = lm.get_output_embeddings()
            with torch.autocast("cuda", enabled=False):
                bias = head.bias[label_ids].float() if head.bias is not None else None
                pair = torch.nn.functional.linear(hidden.float(), head.weight[label_ids].float(), bias)
        return float(pair.float().softmax(dim=0)[0].item())


def report(reference, score, latency):
    held = reference.split.eq("eval").to_numpy()
    ranks = np.argsort(-score[held], kind="stable")
    k = max(1, int(held.sum() * .01))
    hits = int(reference.label.to_numpy()[held][ranks[:k]].sum())
    return dict(**summary(reference, score), top1pct_reviews=k, top1pct_hits=hits,
                p50_ms=np.median(latency[held]), p99_ms=np.quantile(latency[held], .99))


def compare_windows(frame):
    held = frame[frame.split == "eval"]
    blocks = [g for _, g in held.groupby("window")]
    rng = np.random.default_rng(71)
    differences = []
    for draw in rng.integers(len(blocks), size=(2000, len(blocks))):
        sample = pd.concat([blocks[i] for i in draw], ignore_index=True)
        y = sample.label
        if y.any():
            differences.append(average_precision_score(y, sample.sft) - average_precision_score(y, sample.base))
    return np.quantile(differences, [.025, .975]).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--readout", choices=("native", "fp32-ab"), default="native")
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--development", type=Path, default=Path("data/gox_v5_history_dev.csv"))
    args = parser.parse_args()
    import torch
    from peft import PeftModel, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    rows = [r for r in prepare(pd.read_csv(args.development), 64) if r["split"] in ("cal", "eval")]
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    label_ids = [tokenizer.encode(s, add_special_tokens=False) for s in ("A", "B")]
    if any(len(ids) != 1 for ids in label_ids):
        raise ValueError("expected single-token answers")
    label_ids = [ids[0] for ids in label_ids]
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
    base = AutoModelForCausalLM.from_pretrained(args.model, quantization_config=quant, device_map={"": 0})
    base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=False)
    model = PeftModel.from_pretrained(base, args.adapter).eval()
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "predictions.jsonl").open("x") as f:
        for index, row in enumerate(rows):
            record = {k: v for k, v in row.items() if k != "state"}
            # Alternate which model goes first to reduce differences due to machine load.
            for name in (("base", "sft") if index % 2 == 0 else ("sft", "base")):
                with model.disable_adapter() if name == "base" else nullcontext():
                    torch.cuda.synchronize()
                    start = perf_counter_ns()
                    record[name] = score_trade(model, tokenizer, label_ids, row["state"], args.readout)
                    record[name + "_ms"] = (perf_counter_ns() - start) / 1e6
            f.write(json.dumps(record) + "\n")
            f.flush()
    df = pd.read_json(args.output / "predictions.jsonl", lines=True, precise_float=True)
    results = {k: report(df, df[k].to_numpy(), df[k + "_ms"].to_numpy()) for k in ("base", "sft")}
    results["ap_difference_95pct_window_bootstrap"] = compare_windows(df)
    (args.output / "metrics.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
