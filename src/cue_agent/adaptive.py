"""Causal wallet features. All transactions in one block see identical prior history."""
import numpy as np
import pandas as pd


def enrich(pieces):
    frame=pd.concat(pieces,ignore_index=True)
    for entity in ('sender','recipient','method'):
        key=frame[entity].fillna('missing')
        groups=frame.assign(entity=key).groupby(['entity','block'],sort=True).value.agg(['size','sum']).reset_index()
        agg=groups.groupby('entity',sort=False)
        count=agg['size'].cumsum()-groups['size']
        total=agg['sum'].cumsum()-groups['sum']
        groups[entity+'_count']=count
        groups[entity+'_mean_value']=total.div(count.where(count>0))
        groups[entity+'_gap']=groups.block-agg.block.shift()
        indexed=groups.set_index(['entity','block'])
        index=pd.MultiIndex.from_arrays([key,frame.block])
        for suffix in ('count','mean_value','gap'):
            col=entity+'_'+suffix
            frame[col]=indexed[col].reindex(index).to_numpy()
    cuts=np.cumsum([len(p) for p in pieces])
    return [frame.iloc[a:b] for a,b in zip([0,*cuts[:-1]],cuts)]


class BudgetRouter:
    """A preceding-window utility predictor with a non-borrowing request budget."""
    def __init__(self,model,reference,cutoff):
        self.model=model
        self.prior=list(reference)
        self.cutoff=cutoff
        self.seen=self.sent=0

    def predict(self,x):
        if len(x)!=1:raise ValueError("one online decision at a time")
        pred=float(self.model.predict(x)[0])
        self.seen+=1
        cut=max(0.,float(np.quantile(self.prior[-8:],self.cutoff)))
        take=pred>cut and (self.sent+1)*2<=self.seen
        self.sent+=int(take)
        self.prior.append(pred)
        return np.array([1. if take else -1.])


def budget_development(out):
    import json
    from pathlib import Path
    from .drift import execute, learn, local_scorer, tasks
    from .ledger import divide
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    frame=pd.read_csv("data/ptx_development.csv")
    train,val,*_=divide(frame,(.62,.69,.77,.87))
    predict=local_scorer(train,val)
    fit=[];previous=[];routers=[]
    for task in tasks():
        phase,i=task[:2]
        if len(previous)>=4:
            task=(*task[:-1],np.quantile(previous[-8:],.75,axis=0))
        if phase=='cal' and not routers:
            model=learn(fit);reference=model.predict([r['diag'] for r in fit])
            routers=[BudgetRouter(model,reference,.5) for _ in range(3)]
            (out/"router.json").write_text(json.dumps(dict(
                mean=model[0].mean_.tolist(),scale=model[0].scale_.tolist(),coef=model[1].coef_.tolist(),
                intercept=model[1].intercept_,reference=reference.tolist(),rolling_quantile=.5,
                request_budget=.5,rule_quantile=.75)))
        for run in range(1 if phase=='fit' else 3):
            for arm in (('always',) if phase=='fit' else ('local','rule','always','cue')):
                r=execute(task,arm,routers[run] if routers else None,15,scorer=predict,rich=True)
                r['run']=run
                (out/f'{phase}-{i}-{run}-{arm}.json').write_text(json.dumps(r))
                if phase=='fit':fit.append(r)
        previous.append(task[-2])
        print(phase,i,flush=True)
