"""Learn a conditional pairwise recipe policy from the exported Ethereum preferences."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from .ledger import DEFAULT, RECIPES, divide, fit_bank
from .ledger_eval import parse
from .online import outcomes, threshold

FIELDS = ("n", "median_gas", "zero_amount", "median_size")
N = len(RECIPES)


def context(prompt):
    data = json.loads(prompt.split("Prior time window: ")[1].splitlines()[0])
    return np.log1p([data[k] for k in FIELDS])


def features(recipe, draft, z):
    table = np.zeros((N, len(z)+1))
    table[recipe] = np.r_[1, z]
    return np.r_[table.ravel(), float(recipe == draft)]


def train(out):
    rows = [json.loads(line) for line in Path("outputs/dpo_trajectories.jsonl").read_text().splitlines()]
    if any(not r["task_id"].startswith(("fit-", "cal-")) for r in rows):
        raise ValueError("unexpected training phase")
    x = np.stack([context(r["prompt"]) for r in rows])
    mean, scale = x.mean(axis=0), np.maximum(x.std(axis=0), 1e-6)
    deltas, seen = [], set()
    for r, z in zip(rows, (x-mean)/scale):
        draft = int(r["prompt"].rsplit("Draft ",1)[1].split(".")[0])
        better, worse = parse(r["chosen"])[0], parse(r["rejected"])[0]
        seen.update((better, worse))
        deltas.append(features(better,draft,z)-features(worse,draft,z))
    a = np.stack(deltas)
    fit = LogisticRegression(C=1., fit_intercept=False).fit(np.r_[a,-a], np.repeat([1,0], len(a)))
    policy = dict(mean=mean.tolist(), scale=scale.tolist(), coef=fit.coef_[0].tolist(),
                  eligible=sorted(seen), pairs=len(a), ids=[r["task_id"] for r in rows])
    with (out/"policy.json").open("x") as stream:
        json.dump(policy,stream,indent=2)


def evaluate(out):
    policy = json.loads((out/"policy.json").read_text())
    dev = pd.read_csv("data/ptx_development.csv")
    test = pd.read_csv("data/ptx_sealed.csv")  # previously published V4 Ethereum test
    if dev.block.max() >= test.block.min() or set(dev.hash) & set(test.hash):
        raise ValueError("overlapping development/test transactions")
    tr,val,*_ = divide(dev,(.62,.69,.77,.87))
    scores = fit_bank(tr,val,test)
    # Historical threshold buffer is later than both base training and Platt calibration.
    buffer = divide(dev,(.87,))[-1]
    hist = fit_bank(tr,val,buffer)
    cuts = [threshold(buffer.label,s) for s in hist]
    blocks = divide(test,np.arange(1,8)/8)
    traces, preds = [], {}
    for i,block in enumerate(blocks):
        ids = test.block.searchsorted(block.block.iloc[0]) + np.arange(len(block))
        for run in range(3):
            prefix = f"blind-{i:02}-{run}"
            receipt = json.loads((Path("outputs/ledger_confirm")/(prefix+"-draft.json")).read_text())
            draft = parse(receipt["text"])[0]
            z = (context(receipt["prompt"])-policy["mean"])/policy["scale"]
            eligible = sorted(set(policy["eligible"]) | {draft})
            chosen = max(eligible,key=lambda j: np.dot(features(j,draft,z),policy["coef"]))
            for arm, recipe in (("default",DEFAULT),("draft",draft),("preference",chosen),("uniform",None)):
                p = scores[:,ids].mean(axis=0) if recipe is None else scores[recipe,ids]
                cut = threshold(buffer.label,hist.mean(axis=0)) if recipe is None else cuts[recipe]
                y = block.label.to_numpy()
                traces.append(dict(window=i, run=run, arm=arm, draft=draft, recipe=recipe, n=len(y),
                                   positives=int(y.sum()), draft_tokens=receipt["usage"]["total_tokens"]
                                   if arm in ("draft","preference") else 0, **outcomes(y,p,p>cut)))
                preds.setdefault((arm,run),[]).append((y,p,p>cut))
    pd.DataFrame(traces).to_csv(out/"windows.csv",index=False)
    summary=[]
    for (arm,run),ps in preds.items():
        y,p,a=map(np.concatenate,zip(*ps))
        summary.append(dict(arm=arm,run=run,**outcomes(y,p,a)))
    pd.DataFrame(summary).to_csv(out/"runs.csv",index=False)
    print(pd.DataFrame(summary).groupby("arm").mean().to_string())


if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage",choices=("train","evaluate"))
    ap.add_argument("out",type=Path)
    args=ap.parse_args()
    if args.stage == "train":
        args.out.mkdir(parents=True,exist_ok=False)
        train(args.out)
    else:
        evaluate(args.out)
