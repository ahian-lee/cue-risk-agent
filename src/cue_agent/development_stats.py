"""Paired time-window evidence, with sampling variation kept separate from repeated calls."""
import argparse
from pathlib import Path
import json

import numpy as np
import pandas as pd

from .online import outcomes
from .drift_report import summarize, verdict


def interval(values, length):
    # Circular moving-block bootstrap, including length 1 as the IID-window sensitivity.
    v=np.asarray(values)
    rng=np.random.default_rng(71)
    starts=rng.integers(len(v),size=(5000,int(np.ceil(len(v)/length))))
    draw=(starts[:,:,None]+np.arange(length))%len(v)
    draws=v[draw.reshape(5000,-1)[:,:len(v)]].mean(axis=1)
    return np.quantile(draws,[.025,.975])


def contrasts(frame,pairs):
    results=[]
    for (delay,scope),g in frame.groupby(["delay","scope"]):
        w=g.groupby(["window","arm"])[["ap","net_per_1000"]].mean()
        for arm,reference in pairs:
            if not {arm,reference} <= set(g.arm):
                continue
            for metric in w:
                delta=(w[metric].xs(arm,level="arm")-w[metric].xs(reference,level="arm")).dropna()
                if len(delta)==0:
                    continue
                for length in (1,2):
                    lo,hi=interval(delta,length) if len(delta)>length else (np.nan,np.nan)
                    results.append(dict(delay=delay,scope=scope,arm=arm,reference=reference,metric=metric,
                                    windows=len(delta),block=length,mean=delta.mean(),lower=lo,upper=hi))
    return pd.DataFrame(results)


def process(root,out,name,pairs):
    folder=root/("mature_controls" if name=="controls" else name)
    rows=pd.read_csv(folder/"windows.csv")
    with np.load(folder/"scores.npz") as data:
        edges=data["edges"]
        y=data["labels"]
        runs=[]
        for (delay,arm,run),frame in rows.groupby(["delay","arm","run"]):
            for scope,sub in (("all",frame),("high",frame[frame.high])):
                if sub.empty:
                    continue
                values=[]
                for r in sub.itertuples():
                    p=data[f"d{delay}_{arm}_{run}_{r.window}"]
                    labels=y[edges[r.window]:edges[r.window+1]]
                    assert len(labels)==len(p)==r.end-r.start
                    values.append((labels,p,p>r.cut))
                labels,p,alerts=map(np.concatenate,zip(*values))
                res=dict(delay=delay,scope=scope,arm=arm,run=run,n=len(p),positives=int(labels.sum()),
                         windows=len(sub),macro_ap=sub.ap.mean(),**outcomes(labels,p,alerts))
                if "fits" in sub:
                    res.update(fits=sub.fits.sum(),proposals=sub.proposed.sum(),
                               equivalent_tokens=sub.charged_tokens.sum(skipna=False),fallbacks=sub.fallback.sum(),
                               compute_ms=sub.compute_ms.sum())
                runs.append(res)
    df=pd.DataFrame(runs)
    df.to_csv(out/(name+"_runs.csv"),index=False)
    tab=df.groupby(["delay","scope","arm"]).agg({k:["mean","std"] for k in df.columns
                      if k not in ("delay","scope","arm","run")})
    tab.to_csv(out/(name+"_summary.csv"))
    rows["net_per_1000"]=(rows.tp-4*rows.fp)*1000/(rows.end-rows.start)
    scopes=pd.concat([rows.assign(scope="all"),rows[rows.high].assign(scope="high")])
    contrasts(scopes,pairs).to_csv(out/(name+"_intervals.csv"),index=False)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    ap.add_argument("out",type=Path)
    args=ap.parse_args()
    root,out=args.root,args.out
    out.mkdir(exist_ok=True,parents=True)
    process(root,out,"controls",[("cue",p) for p in ("periodic","random","cost","search","retrain","rf","hybrid","local")])
    process(root,out,"earlier",[("preference",p) for p in ("best_history","previous_AP","uniform","author_rf")])
    eth=pd.read_csv(root/"ethereum/windows.csv")
    eth["net_per_1000"]=(eth.tp-4*eth.fp)*1000/eth.n
    contrasts(eth.assign(delay=0,scope="all"),[("preference",p) for p in ("draft","uniform","default")]).to_csv(
        out/"ethereum_intervals.csv",index=False)
    pd.read_csv(root/"ethereum/runs.csv").to_csv(out/"ethereum_runs.csv",index=False)
    live=[]
    for folder in sorted(root.glob("v5_market_*")):
        if not (folder/"runs.csv").exists():
            continue
        runs,_=summarize(folder)
        assert len(runs[runs.scope=="all"])==12
        row=dict(version=folder.name,**verdict(runs))
        live.append(row)
        runs.to_csv(out/(folder.name+"_runs.csv"),index=False)
        windows=[]
        for trace in folder.glob("cal-*.json"):
            r=json.loads(trace.read_text())
            p=np.asarray(r["scores"])
            m=outcomes(r["labels"],p,p>r["threshold"])
            windows.append(dict(arm=r["arm"],window=r["window"],high=r["high"],ap=m["ap"],
                                net_per_1000=1000*(m["tp"]-4*m["fp"])/len(p)))
        w=pd.DataFrame(windows)
        contrasts(pd.concat([w.assign(scope="all"),w[w.high].assign(scope="high")]).assign(delay=0),
                  [("cue","rule"),("cue","local"),("cue","always")]).to_csv(out/(folder.name+"_intervals.csv"),index=False)
    if live:
        pd.DataFrame(live).to_csv(out/"live_verdict.csv",index=False)


if __name__=="__main__":
    main()
