"""Replay saved model actions against separately rebuilt development-only tool data."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
from transformers import AutoTokenizer

from .investigation import Session
from .investigation_data import build
from .online import outcomes


def replay(evaluation, dataset, model, version):
    tok=AutoTokenizer.from_pretrained(model,local_files_only=True)
    receipts=[json.loads(s) for s in (evaluation/"traces.jsonl").read_text().splitlines()]
    with TemporaryDirectory() as temp:
        folder=Path(temp)/"corpus"
        build(folder,version)
        for name in ("train.jsonl","val.jsonl","excluded.json"):
            if (folder/name).read_bytes()!=(dataset/name).read_bytes():
                raise ValueError("training data rebuild mismatch: "+name)
        split="validation" if "-val-" in receipts[0]["key"] else "evaluation"
        lookup={k:(env,target) for k,_,env,target in joblib.load(folder/(split+".joblib"))}
        count=0
        keys=set()
        with np.load(evaluation/"scores.npz") as ranks:
            for r in receipts:
                env,target=lookup[r["key"]]
                s=Session(env)
                for t in r["trace"]:
                    ids=tok.apply_chat_template(s.dialogue(),tokenize=True,return_dict=False,
                                                add_generation_prompt=True,enable_thinking=False)
                    assert len(ids)==t["input_tokens"]
                    assert s.step(t["raw"])==t["observation"]
                    assert s.trace[-1]["legal"]==t["legal"] and s.trace[-1]["format_ok"]==t["format_ok"]
                    count+=1
                assert s.selected==r["selected"]
                y=target["y"];p=target["scores"][s.selected];cut=target["cuts"][s.selected]
                assert np.array_equal(ranks[r["arm"]+"_"+r["key"]],p) and np.array_equal(ranks["y_"+r["key"]],y)
                assert r["cut"]==cut and tuple(r["spans"])==env.spans
                assert all(v==r[k] for k,v in outcomes(y,p,p>cut).items())
                keys.add((r["arm"],r["key"]))
        assert keys=={(a,k) for a in ("Base","SFT") for k in lookup} and len(keys)==len(receipts)
        print("Exact replay:",len(keys),"paired-arm case records,",count,"actions, inputs, tool results, scores and alerts")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evaluation",type=Path)
    parser.add_argument("dataset",type=Path)
    parser.add_argument("--model",type=Path,default=Path("data/qwen3-8b-nf4"))
    parser.add_argument("--version",choices=("original","stable"),default="original")
    args=parser.parse_args()
    replay(args.evaluation,args.dataset,args.model,args.version)
