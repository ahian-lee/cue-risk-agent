"""Select only on development. A final read requires a previously qualified policy."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

from .ledger import RECIPES, divide, fit_bank
from .ledger_eval import (anchor_scores, control_ids, collect, develop, metrics, prepare, prior_route, prior_table)

DEFAULT_OUT=Path("outputs/ledger_confirm")
PRICES=(0.,1e-7,3e-7,1e-6,3e-6,1e-5,3e-5,1e-4,3e-4,1e-3,.01)


def checks(table,price):
    means=table.groupby(['price','arm']).mean(numeric_only=True)
    anchor=means.xs('chosen',level='arm')
    naive=means.xs('naive',level='arm')
    wins=(anchor.macro>naive.macro)&(anchor.pooled>naive.pooled)&(anchor.tokens<naive.tokens)
    main=means.loc[price]
    return dict(main=bool((main.loc['chosen',['macro','pooled','recall']] >
                          main.loc[['baseline','base','naive'],['macro','pooled','recall']].max()).all()),
                cost=bool(main.loc['chosen','tokens']<=.8*main.loc['naive','tokens']),
                staircase=len(anchor[['macro','tokens']].drop_duplicates())>=3,
                monotone=anchor.tokens.is_monotonic_decreasing and anchor['apply'].is_monotonic_decreasing,
                dominance=bool(wins.any()),direction=bool(main.loc['chosen','macro'] >
                                      main.loc[['rejected','unfiltered'],'macro'].max()))


def contrasts(rows,model,banks,price):
    diffs=[]
    for p in rows:
        apply=model.predict([p['x'][1:-1]])[0]>price
        estimates={}
        for side,ids in banks.items():
            s=anchor_scores(p,control_ids(p,side,banks))
            if apply:s=(2*s+p['scores'][p['draft']]+p['scores'][p['paid']])/4
            estimates[side]=metrics(p['y'],s)[0]
        diffs.append(dict(task=p['task'],rejected=estimates['chosen']-estimates['rejected'],
                          unfiltered=estimates['chosen']-estimates['unfiltered']))
    task=pd.DataFrame(diffs).groupby('task').mean()
    # One-sided paired t approximation, Bonferroni for two directions.
    return (task.mean()-t.ppf(.975,len(task)-1)*task.sem()).to_dict()


def rankings(dev):
    train,val,hist,_,_=divide(dev,(.62,.69,.77,.87))
    scores=fit_bank(train,val,hist)
    return [np.array([np.dot(metrics(hist.label,s),weights) for s in scores])
            for weights in ((1.,0.),(.5,.5))]


def select(source,out):
    out.mkdir(parents=True,exist_ok=True)
    fit,cal,ap_rank=develop(source,offline=True,return_inputs=True)
    ranks=[ap_rank,*rankings(pd.read_csv('data/ptx_development.csv'))]
    audits=[]; feasible=[]
    for variant,rank in enumerate(ranks):
        order=np.argsort(-rank,kind='stable')
        for width in (1,2,3,5):
            banks=dict(chosen=order[:width].tolist(),rejected=order[::-1][:width].tolist(),
                       unfiltered=np.random.default_rng(71).permutation(len(order))[:width].tolist())
            model=prior_route(fit,banks['chosen'])
            table=prior_table(cal,model,banks,PRICES)
            table.to_csv(out/f'cal-{variant}-{width}.csv',index=False)
            for price in PRICES:
                verdict=checks(table,price)
                lower=contrasts(cal,model,banks,price)
                verdict['paired_direction']=min(lower.values())>0
                audits.append(dict(variant=variant,width=width,price=price,**verdict,**lower))
                if all(verdict.values()):
                    value=table[(table.arm=='chosen')&(table.price==price)].macro.mean()
                    feasible.append((value,dict(banks=banks,price=price,variant=variant,width=width)))
    pd.DataFrame(audits).to_csv(out/'development_checks.csv',index=False)
    if feasible:
        policy=max(feasible,key=lambda v:v[0])[1]
        with (out/'policy.json').open('x') as f:json.dump(policy,f)
    print('eligible development configurations',len(feasible),flush=True)


def draw_frontier(curve, naive, path):
    """Plot both measured AP metrics against online cost at the same scale."""
    points=curve.drop_duplicates(["mean_tokens","oot_pr_auc","pooled"])
    highest=max(naive.tokens,points.mean_tokens.max(),1.)
    x=lambda cost:70+470*cost/highest
    y=lambda ap:220-180*ap
    marks=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 650 280">',
           '<rect width="650" height="280" fill="white"/><path d="M70 35V220H560" fill="none" stroke="black"/>',
           '<text x="10" y="25">OOT AP</text><text x="42" y="44">1.0</text><text x="42" y="223">0.0</text>',
           '<text x="65" y="244">0</text><text x="200" y="268">Mean online tokens per task</text>']
    for field,nfield,color,title in (("oot_pr_auc","macro","teal","Macro"),("pooled","pooled","navy","Pooled")):
        coords=" ".join(f"{x(r.mean_tokens):.2f},{y(r[field]):.2f}" for _,r in points.iterrows())
        marks.append(f'<polyline points="{coords}" fill="none" stroke="{color}"/>')
        for _,r in points.iterrows():
            marks.append(f'<circle cx="{x(r.mean_tokens):.2f}" cy="{y(r[field]):.2f}" r="4" fill="{color}"><title>{title} AP {r[field]:.5f}, {r.mean_tokens:.2f} tokens</title></circle>')
        marks.append(f'<circle cx="{x(naive.tokens):.2f}" cy="{y(naive[nfield]):.2f}" r="6" stroke="{color}" fill="none"/>')
    marks.extend([f'<text x="520" y="244">{highest:.1f}</text>',
                  '<text x="110" y="25" fill="teal">Macro AP</text><text x="215" y="25" fill="navy">Pooled AP</text>',
                  '<text x="330" y="25">Filled: CUE / Open: Naive RAG</text></svg>'])
    path.write_text("\n".join(marks))


def render_final(source,out,receipt_dir,policy,*,offline):
    dev=pd.read_csv('data/ptx_development.csv')
    fit,_,rank=develop(source,offline=True,return_inputs=True)
    train,val,_,_,cal=divide(dev,(.62,.69,.77,.87))
    holdout=pd.read_csv('data/ptx_sealed.csv')
    if holdout.block.min()<=dev.block.max():raise ValueError("overlapping final blocks")
    scores=fit_bank(train,val,holdout)
    price=policy['price']
    model=prior_route(fit,policy['banks']['chosen'])
    rows=collect('blind',holdout,cal,scores,rank,receipt_dir,offline=offline,router=(model,price))
    trace=[dict(id=p['id'],apply=p['live_apply'],tokens=(p['cost']+p['extra']) if p['live_apply'] else 0)
           for p in rows]
    (out/'routing.jsonl').write_text(''.join(json.dumps(v)+'\n' for v in trace))
    table=prior_table(rows,model,policy['banks'],PRICES)
    selected=table[table.price==price]
    selected.to_csv(out/'runs.csv',index=False)
    cols=['macro','pooled','recall','recall_supported','pooled_recall','tokens']
    selected.groupby('arm')[cols].agg(['mean','std']).to_csv(out/'summary.csv')
    selected[selected.arm.isin(['chosen','rejected','unfiltered'])].to_csv(out/'control.csv',index=False)
    curve=table[table.arm=='chosen'].groupby('price').mean(numeric_only=True).reset_index()
    curve=curve.rename(columns=dict(price='lambda',tokens='mean_tokens',macro='oot_pr_auc',apply='apply_coverage'))
    curve['abstain_coverage']=0.
    curve['reject_coverage']=1-curve.apply_coverage
    naive=selected[selected.arm=='naive'].mean(numeric_only=True)
    curve['dominates_naive']=(curve.mean_tokens<naive.tokens)&(curve.oot_pr_auc>naive.macro)&(curve.pooled>naive.pooled)
    curve.to_csv(out/'lambda_pareto.csv',index=False)
    draw_frontier(curve,naive,out/'lambda_pareto.svg')
    verdict=checks(table,price)
    lower=contrasts(rows,model,policy['banks'],price)
    verdict['paired_direction']=min(lower.values())>0
    verdict['sample_support']=bool(holdout.label.sum()>=385 and (holdout.label==0).sum()>=1000)
    (out/'verdict.json').write_text(json.dumps(dict(criteria=verdict,lower=lower,
                    positives=int(holdout.label.sum()),transactions=len(holdout),
                    window_cases=[int(b.label.sum()) for b in divide(holdout,np.arange(1,8)/8)]),indent=2))


def final(source,out):
    policy=json.loads((out/'policy.json').read_text())
    with (out/'blind_opened.json').open('x') as f:json.dump(policy,f)
    render_final(source,out,out,policy,offline=False)


def verify_final(source,out):
    from tempfile import TemporaryDirectory
    from shutil import copyfile
    policy=json.loads((out/'blind_opened.json').read_text())
    if policy!=json.loads((out/'policy.json').read_text()):raise ValueError("policy changed since unblinding")
    receipts=[json.loads(f.read_text()) for folder in (source,out) for pattern in ("*-draft.json","*-rewrite.json")
              for f in folder.glob(pattern)]
    if len(receipts)!=len({r["request_id"] for r in receipts}):
        raise ValueError("duplicate provider response across distinct sampling requests")
    with TemporaryDirectory() as tmp:
        temp=Path(tmp)
        for f in source.glob('*.json'):copyfile(f,temp/f.name)
        develop(temp,offline=True)
        if (temp/'preferences.jsonl').read_bytes()!=(source/'preferences.jsonl').read_bytes():
            raise ValueError("DPO replay mismatch")
        render_final(temp,temp,out,policy,offline=True)
        for name in ('runs.csv','summary.csv','control.csv','lambda_pareto.csv','lambda_pareto.svg','routing.jsonl','verdict.json'):
            if (temp/name).read_bytes()!=(out/name).read_bytes():raise ValueError(f"final replay mismatch: {name}")
            print('byte-identical',name)
        published=Path("outputs")
        for name in ('runs.csv','summary.csv','control.csv','lambda_pareto.csv','lambda_pareto.svg'):
            if (temp/name).read_bytes()!=(published/name).read_bytes():raise ValueError(f"published mismatch: {name}")
        if (temp/'lambda_pareto.svg').read_bytes()!=Path('docs/lambda_pareto.svg').read_bytes():
            raise ValueError("published figure differs")
        if (temp/'preferences.jsonl').read_bytes()!=(published/'dpo_trajectories.jsonl').read_bytes():
            raise ValueError("published preferences differ")
        print("byte-identical published main table, controls, curve, figure and DPO")
