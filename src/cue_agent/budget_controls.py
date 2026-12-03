"""Exact three-fit controls with private fitted-model caches and delayed labels."""
import argparse
from itertools import combinations
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .drift import learn
from .market import history_features, local_models, micro_features, model_predict, spec_predictor, trade_cases
from .online import threshold, outcomes
from .reuse import quality

ARCHIVE = Path("outputs/v5_market_refresh")
ARMS = ("local", "cue", "periodic", "random", "cost", "search", "retrain", "rf", "hybrid")


def load(name):
    return json.loads((ARCHIVE / name).read_text())


def random_spec(columns, seed):
    rng = np.random.default_rng(seed)
    ops = [[str(rng.choice(["difference","gap","product"])), *rng.choice(columns,2,replace=False).tolist()]
           for _ in range(int(rng.integers(1,5)))]
    return dict(ops=ops, trees=int(rng.integers(20,161)), leaves=int(rng.integers(3,64)),
                child=int(rng.integers(5,301)), history_fraction=float(rng.uniform(.1,1)))


def detector(x, y, end, family):
    if family == "rf":
        # Gox author RF settings; training medians and strictly available features.
        cols = x.columns
        med = x.iloc[:end].median().fillna(0)
        def design(a,b):
            return x.iloc[a:b][cols].fillna(med).to_numpy()
        fit = RandomForestClassifier(n_estimators=100, max_depth=5, max_features="sqrt",
                                     class_weight="balanced", random_state=42, n_jobs=4)
        fit.fit(design(0,end),y[:end])
        return lambda a,b: fit.predict_proba(design(a,b))[:,1]
    return model_predict(x,y,end//2,end,list(x),15,80,120)


def assess(scores, frozen, labels, guard_end):
    w = max((.25,.5,.75,1.), key=lambda v: quality(labels[:guard_end],
            (1-v)*frozen[:guard_end] + v*scores[:guard_end]))
    mix = (1-w)*frozen + w*scores
    return mix, quality(labels[:guard_end],mix[:guard_end])


def exact_budget(i, spent, proposed, budget=3):
    left = budget-spent
    return left > 0 and (8-i == left or proposed and spent+1 <= (i+2)//2)


def experiment(out, delays=(0,1,2), arms=ARMS):
    out.mkdir(parents=True,exist_ok=False)
    df = pd.read_csv("data/gox_v5_history_dev.csv")
    x = micro_features(df,history_features(df))
    y = df.wash.to_numpy()
    edges = trade_cases(df)
    local = local_models(x,y,edges[1])
    fixed = np.mean([m(0,len(df)) for m in local],axis=0)
    archive = load("router.json")
    fit_rows=[]
    for i in range(8):
        r=load(f"fit-{i}-0-always.json")
        skip=load(f"marginal-{i}.json")
        fit_rows.append(dict(r,diag=skip["context"],local_scores=skip["skip_scores"],
                             local_threshold=skip["skip_threshold"]))
    rows, arrays = [], {}
    masks = [m for m in combinations(range(8),3) if all(j+1 <= (i+2)//2 for j,i in enumerate(m))]
    for delay in delays:
        # A fit target ending after the first available label must not train the router.
        matured=fit_rows[:8-delay]
        fit_x=[r["diag"] for r in matured]
        ridge=learn(matured,fp_cost=4)
        ref=ridge.predict(fit_x)
        if delay==0 and not np.allclose(ref,archive["ref"]):
            raise ValueError("router mismatch")
        cost=make_pipeline(StandardScaler(), Ridge(alpha=2)).fit(fit_x,[r["tokens"] for r in matured])
        def estimate(z):
            return float(ridge.predict([z])[0])
        for run in range(3):
            random_mask = masks[np.random.default_rng(71+run).integers(len(masks))]
            cue_mask = set()
            for arm in arms:
                active = None
                spent = 0
                prior = list(ref)
                if arm == "cost":
                    prior = [s/max(1,c) for s,c in zip(prior,cost.predict(fit_x))]
                for i in range(8):
                    k = 13+i
                    tr,g,h,mature = edges[k-3-delay:k+1-delay]
                    a,b = edges[k:k+2]
                    r = load(f"cal-{i}-{run}-always.json")
                    base = fixed[g:b]
                    guard_y = y[g:h]
                    best, q = base, quality(guard_y, base[:h-g])
                    q0 = q
                    start = perf_counter()
                    if active is not None:
                        cand, score = assess(active(g,b),base,guard_y,h-g)
                        if score>q:
                            best,q = cand,score
                    z=[*r["diag"],q-q0,q0]
                    score = estimate(z)
                    if arm=="cost":
                        score /= max(1,cost.predict([z])[0])
                    trigger = score>max(0,float(np.median(prior[-8:])))
                    prior.append(score)
                    if arm == "periodic":
                        trigger = i in (0,3,6)
                    if arm == "random":
                        trigger = i in random_mask
                    take = arm!="local" and exact_budget(i,spent,trigger)
                    if arm in ("search","retrain","rf","hybrid"):
                        take = i in cue_mask
                    fallback=False
                    new_fit=0
                    token_cost=0
                    if take:
                        spent+=1
                        if arm=="cue":
                            cue_mask.add(i)
                        if arm in ("rf","retrain"):
                            candidate=detector(x,y,tr,arm)
                        elif arm=="search" or (arm=="hybrid" and r["diag"][1] <=
                                np.median([v[1] for v in fit_x])):
                            candidate=spec_predictor(random_spec(list(x.columns),7100+100*run+i),x,y,tr)
                        else:
                            token_cost=r["tokens"]
                            fallback=r["status"] not in ("adapted","validation_local")
                            candidate=detector(x,y,tr,"retrain") if fallback else spec_predictor(r["plan"],x,y,tr)
                        if candidate is not None:
                            new_fit=1
                            cand,score=assess(candidate(g,b),base,guard_y,h-g)
                            if score>q:
                                best, q, active=cand,score,candidate
                    cut=threshold(y[h:mature],best[h-g:mature-g])
                    pred=best[a-g:]
                    alert=pred>cut
                    key=f"d{delay}_{arm}_{run}_{i}"
                    arrays[key]=pred
                    rows.append(dict(arm=arm,run=run,window=i,delay=delay,high=r["high"],
                               start=a,end=b,train_end=tr,guard_end=h,label_end=mature,cut=cut,
                               proposed=int(take),fallback=fallback,fits=new_fit,charged_tokens=token_cost,
                               compute_ms=(perf_counter()-start)*1000,**outcomes(y[a:b],pred,alert)))
                if arm!="local" and spent!=3:
                    raise RuntimeError("unmatched refresh quota")
        print("completed delay",delay,flush=True)
    pd.DataFrame(rows).to_csv(out/"windows.csv",index=False)
    arrays["labels"]=y[edges[13]:]
    arrays["edges"]=np.array(edges[13:])-edges[13]
    np.savez_compressed(out/"scores.npz",**arrays)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out",type=Path)
    experiment(ap.parse_args().out)
