"""Paired ledger experiment. Only the explicit final stage can read the sealed table."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .copilot_eval import propose, configuration
from .cascade import metrics
from .ledger import RECIPES, DEFAULT, divide, fit_bank

GRID=(0.,1e-6,1e-5,3e-5,1e-4,3e-4,.001,.01)
SCHEMA='Choose one LightGBM or ExtraTrees recipe for future Ethereum transaction fraud AP. Return only a JSON integer. Recipes (id, family, ratios, minimum leaf size): '+str(list(enumerate(RECIPES)))


def parse(text):
    choice=json.loads(text.strip())
    if isinstance(choice,dict) and set(choice)=={'recipe'}:
        choice=choice['recipe']
    if type(choice) is not int or not 0<=choice<len(RECIPES):
        raise ValueError("expected an integer recipe ID")
    return choice,text.strip()


def evidence(y,scores,blocks):
    """Paired AP gain against the mean alternative, averaged equally by historical block."""
    gains=[]
    for ids in blocks:
        value=np.array([average_precision_score(y[ids],s[ids]) for s in scores])
        gains.append(value-value.mean())
    return np.mean(gains,axis=0)


def collect(stage,frame,previous,scores,ranking,receipts,runs=3,offline=False,router=None):
    cfg={"CUE_MODEL":"glm-5.3-flash","offline":True} if offline else configuration()
    rows=[]
    for i,block in enumerate(divide(frame,np.arange(1,8)/8)):
        prefix=f'{stage}-{i:02}'
        desc=dict(n=len(previous), median_gas=float(previous.gas.median()),
                  zero_amount=float((previous.value==0).mean()),median_size=float(previous["size"].median()))
        route=None if router is None else bool(router[0].predict([list(desc.values())[1:]])[0]>router[1])
        prompt=SCHEMA+'\nPrior time window: '+json.dumps(desc)
        def fork(run):
            key=f'{prefix}-{run}'
            draft,cost,dtext=propose(cfg,prompt,receipts/(key+'-draft.json'),parser=parse)
            # Retrieval by closest recipe configuration. Similarity is separate from utility.
            family,derived,leaf=RECIPES[draft]
            candidates=sorted((j for j in range(len(RECIPES)) if j!=draft), key=lambda j:(
                RECIPES[j][0]!=family,RECIPES[j][1]!=derived,abs(RECIPES[j][2]-leaf),j))
            card=candidates[0]
            common=prompt+f'\nDraft {draft}. Choose the final recipe.'
            req=common+f' Historical matched recipe {card} had measured relative AP gain {ranking[card]:.6f}.'
            revised,extra,rtext=propose(cfg,req,receipts/(key+'-rewrite.json'),parser=parse)
            return dict(task=prefix,run=run,id=key,draft=draft,paid=revised,cost=cost,extra=extra,
                        prompt=common,base_text=dtext,paid_text=rtext,live_apply=route,x=list(desc.values())+[ranking[draft]])
        with ThreadPoolExecutor(max_workers=3) as pool:
            forks=list(pool.map(fork,range(runs)))
        start=frame.block.searchsorted(block.block.iloc[0])
        for p in forks:
            p['scores']=scores[:,start:start+len(block)]
            p['y']=block.label.to_numpy()
        rows.extend(forks)
        previous=block
    return rows


def local(p, ids):
    return np.mean(p['scores'][[p['draft'],*ids]],axis=0)


def gate_fit(rows,chosen):
    x,targets=[],[]
    for p in rows:
        cheap=local(p,chosen)
        rich=(cheap+p['scores'][p['paid']])/2
        gain=average_precision_score(p['y'],rich)-average_precision_score(p['y'],cheap)
        x.append(p['x'])
        targets.append(gain/p['extra'])
    return make_pipeline(StandardScaler(),Ridge(alpha=8)).fit(x,targets)


def summarize(rows, model, banks, price):
    observations=[]
    for p in rows:
        s=p['scores']; use=model.predict([p['x']])[0]>price
        arms={'baseline':(s[DEFAULT],0),'base':(s[p['draft']],p['cost']),
              'naive':(s[p['paid']],p['cost']+p['extra'])}
        for name,ids in banks.items():
            cheap=local(p,ids)
            arms[name]=((cheap+s[p['paid']])/2 if use else cheap,p['cost']+int(use)*p['extra'])
        for arm,(scores,tokens) in arms.items():
            ap,recall=metrics(p['y'],scores)
            observations.append(dict(task=p['task'],run=p['run'],arm=arm,macro=ap,recall=recall,
                                     tokens=tokens,y=p['y'],scores=scores))
    frame=pd.DataFrame(observations)
    result=[]
    for (arm,run),group in frame.groupby(['arm','run']):
        pooled=average_precision_score(np.concatenate(group.y.tolist()),np.concatenate(group.scores.tolist()))
        result.append(dict(price=price,arm=arm,run=run,pooled=pooled,
                           **group[['macro','recall','tokens']].mean().to_dict()))
    return pd.DataFrame(result)


def prepare(dev):
    train,val,hist,fit,cal=divide(dev,(.62,.69,.77,.87))
    for name,frame in zip(('train','val','history','fit','cal'),(train,val,hist,fit,cal)):
        print(name,len(frame),'positive',int(frame.label.sum()),flush=True)
        if frame.label.nunique()!=2:
            raise ValueError(f'{name} lacks two classes')
    targets=pd.concat([hist,fit,cal],ignore_index=True)
    scores=fit_bank(train,val,targets)
    chunks=divide(hist,np.arange(1,5)/5)
    ids=[np.arange(hist.block.searchsorted(b.block.iloc[0]),hist.block.searchsorted(b.block.iloc[0])+len(b)) for b in chunks]
    rank=evidence(hist.label.to_numpy(),scores[:,:len(hist)],ids)
    return train,val,hist,fit,cal,rank,scores[:,len(hist):]


def develop(out,offline=False, *, return_inputs=False):
    out.mkdir(parents=True,exist_ok=True)
    dev=pd.read_csv('data/ptx_development.csv')
    _,_,hist,fit,cal,rank,scores=prepare(dev)
    fitted=collect('fit',fit,hist,scores[:,:len(fit)],rank,out,offline=offline)
    evaluated=collect('cal',cal,fit,scores[:,len(fit):],rank,out,offline=offline)
    if return_inputs:
        return fitted,evaluated,rank
    order=np.argsort(-rank)
    tables=[]
    for width in (1,3,5):
        banks=dict(chosen=order[:width],rejected=order[::-1][:width],
                   unfiltered=np.random.default_rng(71).permutation(len(order))[:width])
        gate=gate_fit(fitted,banks['chosen'])
        for price in GRID:
            tab=summarize(evaluated,gate,banks,price)
            tab['width']=width
            tables.append(tab)
    table=pd.concat(tables,ignore_index=True)
    table.to_csv(out/'development.csv',index=False)
    dpo=[]
    for p in fitted+evaluated:
        if p['draft']==p['paid']:continue
        delta=average_precision_score(p['y'],p['scores'][p['paid']])-average_precision_score(p['y'],p['scores'][p['draft']])-.00001*p['extra']
        if abs(delta)<.001:continue
        a,b=(p['paid_text'],p['base_text']) if delta>0 else (p['base_text'],p['paid_text'])
        dpo.append(dict(task_id=p['id'],prompt=p['prompt'],chosen=a,rejected=b,net_utility_margin=abs(delta)))
    (out/'preferences.jsonl').write_text(''.join(json.dumps(v)+'\n' for v in dpo))
    return table


def anchor_scores(p, ids):
    return np.mean(p['scores'][ids], axis=0)


def prior_route(rows, ids):
    """Predict the value of *both* GLM calls before observing any current draft."""
    x, y = [], []
    for p in rows:
        local = anchor_scores(p, ids)
        rich = (2*local + p['scores'][p['draft']] + p['scores'][p['paid']])/4
        delta = average_precision_score(p['y'],rich) - average_precision_score(p['y'],local)
        x.append(p['x'][1:-1])  # last coordinate is the current draft's historical gain
        y.append(delta/(p['extra']+p['cost']))
    return make_pipeline(StandardScaler(), Ridge(alpha=8)).fit(x,y)


def control_ids(p,side,banks):
    if side!="unfiltered":
        return banks[side]
    # Balance inclusion across tasks and repeated draws without reading scores.
    order=np.random.default_rng(71).permutation(len(RECIPES))
    width=len(banks["chosen"])
    task=int(p["task"].rsplit("-",1)[1])
    offset=width*(3*task+p["run"])
    return order[(offset+np.arange(width))%len(order)]


def prior_table(rows, model, banks, prices):
    decisions=model.predict([p['x'][1:-1] for p in rows])
    result=[]
    for price in prices:
        records=[]
        for p,ratio in zip(rows,decisions):
            s=p['scores']; apply=ratio>price
            arms=dict(baseline=(s[DEFAULT],0),base=(s[p['draft']],p['cost']),
                      naive=(s[p['paid']],p['cost']+p['extra']))
            for side,ids in banks.items():
                local=anchor_scores(p,control_ids(p,side,banks))
                rich=(2*local+s[p['draft']]+s[p['paid']])/4
                arms[side]=(rich if apply else local,(p['cost']+p['extra']) if apply else 0)
            for name,(score,cost) in arms.items():
                ap,recall=metrics(p['y'],score)
                records.append(dict(task=p['task'],arm=name,run=p['run'],tokens=cost,macro=ap,
                                    recall=recall,scores=score,y=p['y'],apply=int(apply)))
        table=pd.DataFrame(records)
        for (arm,run),g in table.groupby(['arm','run']):
            result.append(dict(arm=arm,run=run,price=price,
                               pooled=average_precision_score(np.concatenate(g.y.tolist()),np.concatenate(g.scores.tolist())),
                               recall=float(g.recall.mean(skipna=False)),recall_supported=float(g.recall.mean()),
                               pooled_recall=metrics(np.concatenate(g.y.tolist()),np.concatenate(g.scores.tolist()))[1],
                               **g[['tokens','macro','apply']].mean().to_dict()))
    return pd.DataFrame(result)
