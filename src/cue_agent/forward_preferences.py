"""Frozen preference policy on a fresh, chronological, earlier Mt. Gox development slice."""
import argparse
from itertools import combinations
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.special import expit, logit
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from .market import history_features, micro_features, split_rows
from .online import outcomes, threshold

SOURCE = "data/gox_earlier_dev.csv"
NAMES = ("compact","rich","author_rf","repeat","micro")
K = len(NAMES)


def boundaries():
    time = pd.read_csv(SOURCE,usecols=["time"])
    base = split_rows(time,(.4,.45,.5))
    return base[:3]+[base[3]+j for j in split_rows(time.iloc[base[3]:],np.arange(1,28)/28)]


def design(n=None):
    df=pd.read_csv(SOURCE,nrows=n)
    return micro_features(df,history_features(df)), df.wash.to_numpy()


def fit_experts(x,y,end,val):
    base=["size","rounded","sin","cos","count900","dev900"]
    columns=[base,list(x),list(x),base+["repeat_count","repeat_gap"],
             base+[c for c in x if c.startswith("prior") or c.endswith("_step")]]
    models=[]
    for i,cols in enumerate(columns):
        if i==2:
            model=RandomForestClassifier(n_estimators=100,max_depth=5,max_features="sqrt",
                                         class_weight="balanced",random_state=42,n_jobs=4)
        else:
            model=LGBMClassifier(n_estimators=100,num_leaves=15,min_child_samples=60,
                                 n_jobs=4,random_state=71,verbosity=-1,deterministic=True,force_col_wise=True)
        median=x[cols].iloc[:end].median().fillna(0)
        matrix=x[cols].iloc[:val].fillna(median)
        model.fit(matrix.iloc[:end],y[:end])
        raw=model.predict_proba(matrix.iloc[end:val])[:,1]
        platt=LogisticRegression().fit(logit(np.clip(raw,1e-7,1-1e-7))[:,None],y[end:val])
        models.append((model,cols,median,float(platt.intercept_[0]),max(.01,float(platt.coef_[0,0]))))
    return models


def predict(models,x):
    return np.stack([expit(offset+slope*logit(np.clip(m.predict_proba(x[cols].fillna(median))[:,1],1e-7,1-1e-7)))
                     for m,cols,median,offset,slope in models])


def point(scores, labels):
    return average_precision_score(labels,scores) if labels.any() else 0.


def contexts(p,y,previous,start):
    return [len(y[previous:start]),float(y[previous:start].mean()),
            float(p[:,previous:start].std(axis=0).mean()),
            *[point(v[previous:start],y[previous:start]) for v in p]]


def phi(i,z):
    a=np.zeros((K,len(z)+1))
    a[i]=np.r_[1,z]
    return a.ravel()


def train(out):
    out.mkdir(parents=True,exist_ok=False)
    edges=boundaries()
    cutoff=edges[15]  # 3 initial boundaries plus 12 full preference windows
    x,y=design(cutoff)
    models=fit_experts(x,y,edges[1],edges[2])
    joblib.dump(models,out/"experts.joblib")
    p=predict(models,x)
    pairs=[]; values=[]
    for k in range(3,15):
        prev,a,b=edges[k-1:k+2]
        ctx=contexts(p,y,prev,a)
        utilities=[]
        for v in p:
            cut=threshold(y[prev:a],v[prev:a])
            metrics=outcomes(y[a:b],v[a:b],v[a:b]>cut)
            utilities.append((metrics["ap"] or 0)+(metrics["tp"]-4*metrics["fp"])/(b-a))
        values.append(utilities)
        for i,j in combinations(range(K),2):
            if utilities[i]==utilities[j]:
                continue
            good,bad=(i,j) if utilities[i]>utilities[j] else (j,i)
            pairs.append(dict(task_id=f"earlier-{k-3:02}",prompt=json.dumps(ctx),chosen=NAMES[good],
                              rejected=NAMES[bad],net_utility_margin=abs(utilities[i]-utilities[j])))
    export=out/"preferences.jsonl"
    export.write_text("".join(json.dumps(r)+"\n" for r in pairs))
    records=[json.loads(line) for line in export.read_text().splitlines()]
    facts=np.array([json.loads(r["prompt"]) for r in records])
    mean,scale=facts.mean(axis=0),np.maximum(facts.std(axis=0),1e-6)
    d=np.stack([phi(NAMES.index(r["chosen"]),z)-phi(NAMES.index(r["rejected"]),z)
                for r,z in zip(records,(facts-mean)/scale)])
    fit=LogisticRegression(C=1.,fit_intercept=False).fit(np.r_[d,-d],np.repeat([1,0],len(d)))
    artifact=dict(mean=mean.tolist(),scale=scale.tolist(),coef=fit.coef_[0].tolist(),
                  fixed=int(np.argmax(np.mean(values,axis=0))),end=cutoff,pairs=len(records))
    with (out/"policy.json").open("x") as f:
        json.dump(artifact,f,indent=2)


def evaluate(out):
    policy=json.loads((out/"policy.json").read_text())
    edges=boundaries()
    assert edges[15]==policy["end"]
    x,y=design()
    p=predict(joblib.load(out/"experts.joblib"),x)
    rows=[]; arrays={}
    for k in range(15,len(edges)-1):
        prev,a,b=edges[k-1:k+2]
        z=(np.asarray(contexts(p,y,prev,a))-policy["mean"])/policy["scale"]
        chosen=int(np.argmax([phi(i,z)@policy["coef"] for i in range(K)]))
        policies={**{name:v for name,v in zip(NAMES,p)}, "preference":p[chosen],"uniform":p.mean(axis=0),
                  "best_history":p[policy["fixed"]],"previous_AP":p[int(np.argmax(zero_ap(p,y,prev,a)))]}
        for name,v in policies.items():
            cut=threshold(y[prev:a],v[prev:a])
            i=k-15
            rows.append(dict(arm=name,window=i,run=0,high=False,delay=0,start=a,end=b,cut=cut,
                             selected=NAMES[chosen] if name=="preference" else None,
                             **outcomes(y[a:b],v[a:b],v[a:b]>cut)))
            arrays[f"d0_{name}_0_{i}"]=v[a:b]
    arrays.update(labels=y[edges[15]:],edges=np.array(edges[15:])-edges[15])
    np.savez_compressed(out/"scores.npz",**arrays)
    pd.DataFrame(rows).to_csv(out/"windows.csv",index=False)


def zero_ap(p,y,a,b):
    return [point(v[a:b],y[a:b]) for v in p]


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage",choices=("train","evaluate"))
    ap.add_argument("out",type=Path)
    args=ap.parse_args()
    (train if args.stage=="train" else evaluate)(args.out)
