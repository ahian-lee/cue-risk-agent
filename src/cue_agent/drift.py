"""Window-level online adaptation for block-ordered, labeled Ethereum benchmarks."""
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import average_precision_score
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from .adaptive import enrich, BudgetRouter
from .copilot_eval import configuration
from .ledger import design, divide, fit_bank
from .online import serve, threshold, outcomes

FIELDS=("value","gas","price","nonce","size")
SCHEMA=('Design a fraud model for the next Ethereum transaction window. Return a JSON object with '
        'ops: list of 1-4 triples [operator,field,field], operator in [ratio,product,gap], fields in '
        'value,gas,price,nonce,size. leaves: integer 3..63, child: integer 5..160, trees: integer 20..160, '
        'half_life: number 0.1..2 measured in fractions of training history. Optimize ranking and recall at '
        'one percent false-positive rate. Raw transaction fields and historical top methods are included. '
        'Use the preceding window diagnostics. Return JSON only.')


def matrix(df,methods,ops):
    x=design(df,methods,True)
    allowed=(*FIELDS,*(f"{e}_{field}" for e in ("sender","recipient","method") for field in ("count","mean_value","gap")))
    inputs=[k for k in allowed if k in df]
    col={k:np.log1p(df[k].to_numpy()) for k in inputs}
    parts=[x]
    if not isinstance(ops,list) or not 1<=len(ops)<=4:raise ValueError("invalid operator count")
    for op,a,b in ops:
        left,right=col[a],col[b]
        if op=="ratio":v=left-right
        elif op=="gap":v=abs(left-right)
        elif op=="product":v=left*right
        else:raise ValueError("invalid operator")
        parts.append(v[:,None])
    return np.column_stack(parts)


def spec_model(spec,train):
    for key,lo,hi in (("leaves",3,63),("child",5,160),("trees",20,160)):
        if type(spec[key]) is not int or not lo<=spec[key]<=hi:raise ValueError(key)
    life=spec["half_life"]
    if not isinstance(life,(int,float)) or not .1<=life<=2:raise ValueError("half_life")
    methods=train.method.value_counts().head(64).index.to_numpy()
    def transform(f):return matrix(f,methods,spec["ops"])
    model=LGBMClassifier(num_leaves=spec["leaves"],min_child_samples=spec["child"],n_estimators=spec["trees"],
                         n_jobs=4,verbosity=-1,deterministic=True,force_col_wise=True,random_state=71)
    age=(train.block.max()-train.block)/max(1,train.block.max()-train.block.min())
    model.fit(transform(train),train.label,sample_weight=np.exp2(-age/life))
    return lambda f:model.booster_.predict(transform(f),num_threads=4)


def diagnostics(f,components,center,scale):
    loc=np.median(np.log1p(f[list(FIELDS)].to_numpy()),axis=0)
    return [float(np.abs(components[0]-components[1]).mean()),float(np.abs((loc-center)/scale).mean())]


def tasks():
    d=pd.read_csv("data/ptx_development.csv")
    train,val,history,fit,cal=divide(d,(.62,.69,.77,.87))
    subsequent=pd.concat([history,fit,cal],ignore_index=True)
    pred=fit_bank(train,val,subsequent)[[0,3]]
    raw=np.log1p(train[list(FIELDS)].to_numpy())
    center=np.median(raw,axis=0)
    scale=np.maximum(.01,np.quantile(raw,.75,axis=0)-np.quantile(raw,.25,axis=0))
    offset=0
    hblocks=divide(history,np.arange(1,5)/5)
    refs=[]
    for b in hblocks:
        prior=pred[:,offset:offset+len(b)]
        refs.append(diagnostics(b,prior,center,scale))
        offset+=len(b)
    cuts=np.quantile(refs,.75,axis=0)
    past=pd.concat([past,*hblocks[:-2]])
    gate,threshold_frame=hblocks[-2:]
    gstart=offset-len(gate)-len(threshold_frame)
    gpred=pred[:,gstart:gstart+len(gate)]
    tpred=prior
    for phase,part in (("fit",fit),("cal",cal)):
        for i,b in enumerate(divide(part,np.arange(1,9)/9)):
            assert past.block.max()<gate.block.min()<=gate.block.max()<threshold_frame.block.min()<=threshold_frame.block.max()<b.block.min()
            diag=diagnostics(threshold_frame,tpred,center,scale)
            bp=pred[:,offset:offset+len(b)]
            yield phase,i,b,bp,past,gate,gpred,threshold_frame,tpred,diag,cuts
            past=pd.concat([past,gate])
            gate,gpred=threshold_frame,tpred
            threshold_frame,tpred=b,bp
            offset+=len(b)


def execute(task,arm,router,timeout,scorer=None,rich=False):
    started=perf_counter()
    phase,i,b,components,past,g,gp,h,hp,diag,cuts=task
    high=bool(np.any(np.array(diag)>cuts))
    locked_local=threshold(h.label,hp.mean(axis=0))
    def local():return (scorer(b) if scorer is not None else components).mean(axis=0),locked_local
    def decide():
        if arm=="local":return False
        if arm=="rule":return high
        if arm=="always":return True
        return bool(router.predict([diag])[0]>0)
    def adapt(spec,base):
        pt,guard,thresh,target=enrich([past,g,h,b]) if rich else (past,g,h,b)
        predict=spec_model(spec,pt)
        gs=(gp.mean(axis=0)+predict(guard))/2
        if average_precision_score(g.label,gs)<=average_precision_score(g.label,gp.mean(axis=0)):
            return base,False
        ts=(hp.mean(axis=0)+predict(thresh))/2
        locked=threshold(h.label,ts)
        return ((base[0]+predict(target))/2,locked),True
    schema=SCHEMA
    if rich:
        schema=schema.replace("value,gas,price,nonce,size.", "value,gas,price,nonce,size and sender_count,recipient_count,method_count,sender_gap,recipient_gap,sender_mean_value,recipient_mean_value.")
        schema+=" Prior counts, block gaps and amount means exclude the current block. Include behavioral features for drifting wallets."
    prompt=schema+json.dumps(dict(disagreement=diag[0],drift=diag[1],prior_rows=len(h),
                                  historical_disagreement_cut=cuts[0],historical_drift_cut=cuts[1],
                                  previous_medians=h[list(FIELDS)].median().to_dict()))
    # Reuse the observed local scores in the diagnostic receipt.
    observed=[]
    def measured_local():
        result=local()
        observed.append(result)
        return result
    (scores,cut),receipt=serve(decide,measured_local,adapt,configuration,prompt,timeout)
    receipt["elapsed_ms"]=(perf_counter()-started)*1000
    local_scores,local_cut=observed[0]
    return dict(phase=phase,window=i,arm=arm,high=high,high_drift=bool(diag[1]>cuts[1]),high_disagreement=bool(diag[0]>cuts[0]),diag=diag,threshold=cut,**receipt,
                labels=b.label.tolist() if 'label' in b else None,scores=scores.tolist(),local_scores=local_scores.tolist(),local_threshold=local_cut)


def learn(rows, fp_cost=1):
    y=[]
    for r in rows:
        s,l=np.array(r['scores']),np.array(r['local_scores'])
        a=outcomes(r['labels'],s,s>r['threshold'])
        b=outcomes(r['labels'],l,l>r['local_threshold'])
        y.append(a['ap']-b['ap']+(a['tp']-b['tp']-fp_cost*(a['fp']-b['fp']))/len(s))
    return make_pipeline(StandardScaler(),Ridge(alpha=2)).fit([r['diag'] for r in rows],y)


def development(out,runs=3):
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    fit=[]
    router=None
    for task in tasks():
        phase,i=task[:2]
        if phase=='cal' and router is None:router=learn(fit)
        for run in range(1 if phase=='fit' else runs):
            for arm in (('always',) if phase=='fit' else ('local','rule','always','cue')):
                r=execute(task,arm,router,25)
                r['run']=run
                (out/f'{phase}-{i}-{run}-{arm}.json').write_text(json.dumps(r))
                if phase=='fit':fit.append(r)
        print(phase,i,flush=True)


def local_scorer(train,val):
    """Prepare the two frozen boosting recipes (V4 IDs 0 and 3) once at startup."""
    from scipy.special import expit,logit
    from sklearn.linear_model import LogisticRegression
    methods=train.method.value_counts().head(64).index.to_numpy()
    fits=[]
    for derived in (False,True):
        model=LGBMClassifier(n_estimators=100,num_leaves=31,min_child_samples=5,n_jobs=4,random_state=71,
                             verbosity=-1,deterministic=True,force_col_wise=True)
        model.fit(design(train,methods,derived),train.label)
        margin=logit(np.clip(model.booster_.predict(design(val,methods,derived),num_threads=4),1e-7,1-1e-7))
        cal=LogisticRegression().fit(margin[:,None],val.label)
        fits.append((derived,model.booster_,cal.intercept_[0],max(.01,cal.coef_[0,0])))
    def predict(frame):
        scores=[]
        for derived,model,intercept,slope in fits:
            raw=model.predict(design(frame,methods,derived),num_threads=4)
            scores.append(expit(intercept+slope*logit(np.clip(raw,1e-7,1-1e-7))))
        return np.stack(scores)
    return predict


class OnlineRunner:
    """Keep frozen local models, drift history and budget state for one stream."""
    def __init__(self,train,val,arm,policy):
        self.arm=arm
        self.predict=local_scorer(train,val)
        self.train,self.val=train,val
        self.cache={}
        raw=np.log1p(train[list(FIELDS)].to_numpy())
        self.center=np.median(raw,axis=0)
        self.scale=np.maximum(.01,np.quantile(raw,.75,axis=0)-np.quantile(raw,.25,axis=0))
        self.diags=list(policy["history_diag"])
        class Frozen:
            def predict(self,x):
                return (np.array(x)-policy["mean"])/policy["scale"] @ policy["coef"]+policy["intercept"]
        self.router=BudgetRouter(Frozen(),policy["reference"],policy["quantile"])
        self.last_block=None

    def score(self,earlier,guard,threshold_data,target,timeout=15):
        from .reuse import window
        if not len(target) or not target.block.is_monotonic_increasing:
            raise ValueError("ordered score window required")
        if self.last_block is not None and target.block.min()<=self.last_block:
            raise ValueError("windows must advance")
        seq=[f for f in (self.train,self.val,earlier,guard,threshold_data,target) if len(f)]
        if any(not f.block.is_monotonic_increasing for f in seq) or any(
                a.block.max()>=b.block.min() for a,b in zip(seq,seq[1:])):
            raise ValueError("overlapping or unordered windows")
        start=perf_counter()
        gp,hp=self.predict(guard),self.predict(threshold_data)
        diag=diagnostics(threshold_data,hp,self.center,self.scale)
        cuts=np.quantile(self.diags[-8:],.75,axis=0)
        past=pd.concat([self.train,self.val,earlier])
        task=("online",self.router.seen,target,None,past,guard,gp,threshold_data,hp,diag,cuts)
        row=window(task,self.arm,self.router,self.cache,self.predict,0,timeout)
        row["elapsed_ms"]=(perf_counter()-start)*1000
        self.diags.append(diag)
        self.last_block=target.block.max()
        return row


def cli():
    from argparse import ArgumentParser
    parser=ArgumentParser(description="Score a block-ordered transaction window using previously adjudicated history.")
    parser.add_argument("--history",type=Path,required=True)
    parser.add_argument("--window",type=Path,required=True,nargs="+",help="ordered CSV windows sharing one live budget and cache")
    parser.add_argument("--policy",type=Path,required=True)
    parser.add_argument("--arm",choices=("local","rule","always","cue"),required=True)
    parser.add_argument("--timeout",type=float,default=25)
    args=parser.parse_args()
    history=pd.read_csv(args.history)
    policy=json.loads(args.policy.read_text())
    # Cut points are absolute historical block boundaries, never target quantiles.
    frames=np.split(history.index.to_numpy(),history.block.searchsorted(policy["history_cuts"]))
    parts=[history.loc[idx] for idx in frames]
    runner=OnlineRunner(parts[0],parts[1],args.arm,policy)
    earlier, guard, threshold_data = parts[2:]
    for index, path in enumerate(args.window):
        target = pd.read_csv(path)
        if index + 1 < len(args.window) and "label" not in target:
            parser.error("continuing the stream requires adjudicated labels for preceding windows")
        result = runner.score(earlier, guard, threshold_data, target.drop(columns="label", errors="ignore"), args.timeout)
        print(json.dumps(result), flush=True)
        earlier = pd.concat([earlier, guard])
        guard, threshold_data = threshold_data, target


if __name__=="__main__":
    cli()
