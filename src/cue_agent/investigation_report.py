"""Audit the executed model/tool conversations and compute matched acceptance metrics."""
import argparse
from collections import Counter
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from .development_stats import interval
from .online import outcomes
from .investigation import RECIPES


def report(root, data, report_dir):
    report_dir.mkdir(parents=True,exist_ok=True)
    traces=[json.loads(s) for s in (root/"traces.jsonl").read_text().splitlines()]
    frame=pd.read_csv(root/"windows.csv")
    split="validation" if "-val-" in traces[0]["key"] else "evaluation"
    audit_cases=joblib.load(data/(split+".joblib"))
    targets={k:t for k,_,_,t in audit_cases}
    # Counterfactual diagnostics after execution; no extra evidence goes to the actor.
    feasible={k:any(env.verify(j)["safe"] for j in RECIPES if j!=env.inc) for k,_,env,_ in audit_cases}
    cases=[]; changes=[]
    for r in traces:
        t=r["trace"]
        if not 1<=len(t)<=3 or len(t)!=r["steps"]:
            raise ValueError("invalid execution length")
        f,a,b,c,d,target=r["spans"]
        if not f<a<=b<c<=d<target:
            raise ValueError("invalid time boundary")
        if r["selected"]!=r["inc"]:
            assert len(t)==3 and t[1]["observation"]["safe"] and t[2]["observation"]["result"]=="adopt"
        target_data=targets[r["key"]]
        y=target_data["y"]; initial=target_data["scores"][r["inc"]]
        old=outcomes(y,initial,initial>target_data["cuts"][r["inc"]])
        change=None if old["ap"] is None else (r["ap"]-old["ap"]+
                (r["tp"]-old["tp"]-4*(r["fp"]-old["fp"]))/len(y))
        changes.append(dict(key=r["key"],arm=r["arm"],deployed_change=change,
                            feasible=feasible[r["key"]],adverse_alert_change=(r["tp"]-old["tp"])-4*(r["fp"]-old["fp"])<0))
        if r["unsafe"] or r["invalid"] or r["guard"] or (change is not None and change<0):
            cases.append(dict(key=r["key"],arm=r["arm"],raw=t[-1]["raw"],
                     result=t[-1]["observation"],realized_utility_change=change,sandbox=t[1]["observation"] if len(t)>=2 else None))
    frame=frame.merge(pd.DataFrame(changes),on=["key","arm"],validate="one_to_one")
    if frame.groupby("key").arm.nunique().ne(2).any() or frame.duplicated(["key","arm"]).any():
        raise ValueError("unpaired model comparisons")
    with np.load(root/"scores.npz") as scores:
        rows=[]
        for (domain,arm),g in frame.groupby(["domain","arm"]):
            rstats=[]
            for inc,z in g.groupby("inc"):
                vals=[]
                for r in z.sort_values("window").itertuples():
                    y=scores["y_"+r.key]
                    s=scores[arm+"_"+r.key]
                    vals.append((y,s,s>r.cut))
                y,s,alerts=map(np.concatenate,zip(*vals))
                rstats.append(outcomes(y,s,alerts))
            avg=pd.DataFrame(rstats).mean().to_dict()
            n=len(g)
            rows.append(dict(domain=domain,arm=arm,windows=g.window.nunique(),cases=n,
               distinct_trades=len(y),positives=int(y.sum()),actions=int(g.steps.sum()),max_steps=int(g.steps.max()),
               mean_steps=g.steps.mean(),format_rate=g.fmt.sum()/g.steps.sum(),tool_legal_rate=g.legal.sum()/g.steps.sum(),
               case_all_legal_rate=(g.legal==g.steps).mean(),valid_supported_proposal_rate=(g.supported & ~g.invalid).mean(),verified_cases=int(g.verified.sum()),
               rollback_rate=g.rollback.mean(),active_stops=int(g.active_stop.sum()),invalid=int(g.invalid.sum()),
               unsafe_cases=int(g.unsafe.sum()),unsafe_adopt_attempts=int(g.guard.sum()),
               proactive_unsafe_stops=int((g.unsafe & g.active_stop).sum()),adoptions=int((~g.rollback).sum()),
               missed_safe_alternatives=int((g.rollback & g.feasible).sum()),feasible_cases=int(g.feasible.sum()),
               safe_proposals=int((g.supported & ~g.unsafe).sum()),harmful_commits=int(((~g.rollback)&(g.deployed_change<0)).sum()),
               beneficial_commits=int(((~g.rollback)&(g.deployed_change>0)).sum()),
               worse_alert_utility=int(((~g.rollback)&g.adverse_alert_change).sum()),
               mean_input_tokens=g.input_tokens.mean(),mean_output_tokens=g.output_tokens.mean(),
               mean_ms=g.ms.mean(),p95_ms=g.ms.quantile(.95),**avg,
               net_per_1000=(avg["tp"]-4*avg["fp"])*1000/len(y)))
    table=pd.DataFrame(rows)
    table.to_csv(report_dir/"agent_metrics.csv",index=False)
    ci=[]
    for domain,g in frame.groupby("domain"):
        piv=g.groupby(["window","arm"]).ap.mean().unstack()
        diff=(piv.SFT-piv.Base).dropna()
        for length in (1,2):
            lo,hi=interval(diff,length)
            ci.append(dict(domain=domain,windows=len(diff),block=length,macro_AP_change=diff.mean(),lo=lo,hi=hi))
    pd.DataFrame(ci).to_csv(report_dir/"paired_intervals.csv",index=False)
    table=table.set_index(["domain","arm"])
    verdict={}
    for domain in frame.domain.unique():
        b,s=table.loc[(domain,"Base")],table.loc[(domain,"SFT")]
        verdict[domain]=dict(protocol=bool(s.format_rate>=.98 and s.tool_legal_rate>=.98 and s.max_steps<=3),
            restraint=bool(s.unsafe_cases>0 and s.proactive_unsafe_stops==s.unsafe_cases and s.unsafe_adopt_attempts==0),
            proposal_improved=bool(s.valid_supported_proposal_rate>b.valid_supported_proposal_rate),
            ap_improved=bool(s.ap>b.ap),clear_macro_improvement=bool(next(v["lo"] for v in ci
                    if v["domain"]==domain and v["block"]==2)>0),
            gox_noninferiority=bool(s.ap>=b.ap and s.tp>=b.tp and s.fp<=b.fp and
                                   s.mean_steps<=b.mean_steps and s.mean_ms<=b.mean_ms))
    (report_dir/"criteria.json").write_text(json.dumps(verdict,indent=2))
    (report_dir/"failure_examples.json").write_text(json.dumps(cases,indent=2))
    tr=[json.loads(s) for s in (data/"audit.jsonl").read_text().splitlines()]
    stats=[]
    for (domain,role),g in pd.DataFrame(tr).groupby(["domain","role"]):
        stats.append(dict(domain=domain,role=role,trajectories=len(g),adopt=int(g.adopt.sum()),
                     rollback=int((~g.adopt).sum()),one_step=int((g.steps==1).sum()),two_step=int((g.steps==2).sum()),three_step=int((g.steps==3).sum())))
    pd.DataFrame(stats).to_csv(report_dir/"trajectory_counts.csv",index=False)
    print(table.to_string(),verdict,sep="\n")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ("evaluation","data","out"):
        ap.add_argument(name,type=Path)
    args=ap.parse_args()
    report(args.evaluation,args.data,args.out)
