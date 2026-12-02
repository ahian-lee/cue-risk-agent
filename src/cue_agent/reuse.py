"""Stateful ablation: paid arms retain their most recent validated adapter."""
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from .adaptive import BudgetRouter,enrich
from .copilot_eval import configuration
from .drift import FIELDS,SCHEMA,learn,local_scorer,spec_model,tasks
from .ledger import divide
from .online import serve,threshold,outcomes


def quality(y,s):
    ap=average_precision_score(y,s)
    # Use older half of the guard to set the trial threshold, newer half to
    # compare false alarms and true alerts; final operational cut uses h only.
    mid=len(y)//2
    if not (np.asarray(y[:mid])==0).any():return ap
    cut=threshold(y[:mid],s[:mid])
    q=outcomes(y[mid:],s[mid:],s[mid:]>cut)
    return ap+(q["tp"]-4*q["fp"])/len(s[mid:])


def window(t,arm,router,cache,scorer,run,timeout=15):
    start=perf_counter()
    phase,i,b,_,past,g,gp,h,hp,diag,cuts=t
    flags=np.array(diag)>cuts
    def decide():
        if arm=="cue":return router.predict([diag])[0]>0
        return arm=="always" or (arm=="rule" and flags.any())
    local=scorer(b).mean(axis=0),threshold(h.label,hp.mean(axis=0))
    local_quality=quality(g.label,gp.mean(axis=0))
    enriched=None
    def materialize():
        nonlocal enriched
        if enriched is None:enriched=enrich([past,g,h,b])
        return enriched
    def candidate(predict):
        pt,gu,th,target=materialize()
        q=quality(g.label,(gp.mean(axis=0)+predict(gu))/2)
        if q<=local_quality:return local,q
        locked=threshold(h.label,(hp.mean(axis=0)+predict(th))/2)
        return ((local[0]+predict(target))/2,locked),q
    best,utility=local,local_quality
    if cache:
        trial,q=candidate(cache['predict'])
        if q>utility:best,utility=trial,q
    prompt=SCHEMA.replace("value,gas,price,nonce,size.", "value,gas,price,nonce,size,sender_count,recipient_count,sender_gap,recipient_gap,sender_mean_value,recipient_mean_value.")
    prompt+=json.dumps(dict(previous_disagreement=diag[0],previous_drift=diag[1],
                            incumbent_guard_utility=utility,local_guard_utility=local_quality,
                            previous_medians=h[list(FIELDS)].median().to_dict()))
    def adapt(spec,default):
        nonlocal best
        predictor=spec_model(spec,materialize()[0])
        trial,q=candidate(predictor)
        if q<=utility:return best,False
        cache.update(predict=predictor,plan=spec)
        return trial,True
    # A failed paid call falls back to the pristine local score. A clean skip
    # may execute a validated previously acquired model without another call.
    def route():
        return bool(decide())
    (scores,cut),log=serve(route,lambda:local,adapt,configuration,prompt,timeout)
    if log["status"]=="local":
        scores,cut=best
        if best is not local:log['status']='reuse'
    log["elapsed_ms"]=(perf_counter()-start)*1000
    return dict(phase=phase,window=i,run=run,arm=arm,high=bool(flags.any()),
                high_drift=bool(flags[1]),high_disagreement=bool(flags[0]),diag=diag,
                scores=scores.tolist(),threshold=cut,labels=b.label.tolist() if "label" in b else None,
                local_scores=local[0].tolist(),local_threshold=local[1],**log)


def development(out):
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    d=pd.read_csv('data/ptx_development.csv')
    train,val,*_=divide(d,(.62,.69,.77,.87))
    scorer=local_scorer(train,val);fit=[];history=[];routers=[]
    states={}
    for task in tasks():
        phase,i=task[:2]
        if len(history)>=4:task=(*task[:-1],np.quantile(history[-8:],.75,axis=0))
        if phase=='cal' and not routers:
            model=learn(fit);ref=model.predict([r['diag'] for r in fit])
            routers=[BudgetRouter(model,ref,.5) for _ in range(3)]
            (out/'router.json').write_text(json.dumps(dict(mean=model[0].mean_.tolist(),
                scale=model[0].scale_.tolist(),coef=model[1].coef_.tolist(),intercept=model[1].intercept_,
                reference=ref.tolist(),quantile=.5)))
            cuts = [int(f.block.min()) for f in (val, task[4][task[4].block>val.block.max()], task[5], task[7])]
            policy = json.loads((out/'router.json').read_text())
            policy.update(history_diag=history, history_cuts=cuts)
            (out/'service-policy.json').write_text(json.dumps(policy, indent=2))
        for run in range(1 if phase=='fit' else 3):
            for arm in (('always',) if phase=='fit' else ('local','rule','always','cue')):
                state=states.setdefault((phase,run,arm),{})
                row=window(task,arm,routers[run] if routers else None,state,scorer,run)
                (out/f'{phase}-{i}-{run}-{arm}.json').write_text(json.dumps(row))
                if phase=='fit':fit.append(row)
        history.append(task[-2])
        print(phase,i,flush=True)
