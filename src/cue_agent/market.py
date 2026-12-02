"""Decision-time features for the chronologically exported Mt. Gox trade sample."""
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from .online import threshold


def frame_features(frame):
    t=frame.time.to_numpy()
    if (np.diff(t)<0).any():raise ValueError("unordered trades")
    qty=frame.bitcoins.to_numpy()
    out=pd.DataFrame(dict(size=np.log1p(qty),rounded=frame.round_level,hour=frame.hours))
    out['sin']=np.sin(frame.hours.to_numpy()*np.pi/12)
    out['cos']=np.cos(frame.hours.to_numpy()*np.pi/12)
    right=t.searchsorted(t)
    total=np.r_[0.,np.cumsum(qty)]
    for span in (60,900,3600):
        left=t.searchsorted(t-span)
        n=right-left
        out[f'count{span}']=np.log1p(n)
        mean=(total[right]-total[left])/np.maximum(n,1)
        out[f'dev{span}']=out['size']-np.log1p(mean)
    return out


def model_predict(x,y,start,end,features,leaves,child,trees,ops=()):
    def transform(start,stop):
        part=x.iloc[start:stop]
        data=part[features].copy()
        for i,(operation,a,b) in enumerate(ops):
            a,b=part[a],part[b]
            if operation=='gap':col=abs(a-b)
            elif operation=='product':col=a*b
            elif operation=='difference':col=a-b
            else:raise ValueError("unsupported interaction")
            data[f'op{i}']=col
        return data
    booster = fit_booster(transform(start,end), y[start:end], leaves, child, trees)
    return lambda a,b:booster.predict(transform(a,b),num_threads=4)


def fit_booster(features, labels, leaves, child, trees):
    model = LGBMClassifier(num_leaves=leaves, min_child_samples=child, n_estimators=trees,
                           verbosity=-1, n_jobs=4, random_state=71, deterministic=True, force_col_wise=True)
    return model.fit(features, labels).booster_


def split_rows(df,fractions):
    ts=df.time.to_numpy()
    return [0,*[int(ts.searchsorted(ts[int(len(ts)*q)])) for q in fractions],len(df)]


def trade_cases(df):
    # Local training, reference/threshold buffer, router fit then router validation.
    cuts=split_rows(df,(.40,.50,.72))
    edges=[cuts[0],cuts[1]]
    for a,b,n in zip(cuts[1:],cuts[2:],(4,8,8)):
        edges.extend(a+i for i in split_rows(df.iloc[a:b],np.arange(1,n)/n)[1:])
    return edges


def specscores(plan,x,y,train_stop,begin,end):
    base=["size","rounded","sin","cos"]
    if 'repeat_gap' in x:
        base+=['repeat_gap','repeat_count','buyer_all_btc_sum10','seller_all_btc_sum10','price_deviation10']
    if "prior1_price_deviation_mean" in x:
        base += ["prior1_price_deviation_mean", "prior1_bitcoins_max", "prior2_bitcoins_mean",
                 "buyer_step", "seller_step"]
    for key,lo,hi in (("trees",20,160),("leaves",3,63),("child",5,300)):
        if type(plan[key]) is not int or not lo<=plan[key]<=hi:raise ValueError(key)
    history=plan['history_fraction']
    if not isinstance(history,(int,float)) or not .1<=history<=1:raise ValueError("history_fraction")
    ops=plan['ops']
    if not isinstance(ops,list) or not 1<=len(ops)<=4:raise ValueError('ops')
    start=int((1-history)*train_stop)
    predict=model_predict(x,y,start,train_stop,base,plan['leaves'],plan['child'],plan['trees'],ops)
    return predict(begin,end)


def local_specs(x):
    base = ["size", "rounded", "sin", "cos"]
    if "buyer_step" in x:
        return [(base+["count900","dev900"],15,40,100), (list(x),15,80,120)]
    return [(base,31,20,100), (base+["count900","dev900"],15,40,100)]


def local_models(x,y,train_end):
    return [model_predict(x,y,0,train_end,*spec) for spec in local_specs(x)]


def trade_experiment(df,out,runs=3,*,rich=False,micro=False,marginal=False,model=None):
    import json
    from pathlib import Path
    from time import perf_counter
    from .adaptive import BudgetRouter
    from .copilot_eval import configuration
    from .drift import learn
    from .online import serve
    from .reuse import quality
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    def request_config():
        cfg = configuration()
        return dict(cfg, CUE_MODEL=model) if model else cfg
    x=history_features(df) if rich else frame_features(df)
    if micro:
        x = micro_features(df, x)
    y=df.wash.to_numpy(dtype=int)
    edges=trade_cases(df)
    local=local_models(x,y,edges[1])
    ref=x.iloc[:edges[1]].median()
    scale=(x.iloc[:edges[1]].quantile(.75)-x.iloc[:edges[1]].quantile(.25)).clip(lower=.01)
    def diag(a,b):
        l,r=[m(a,b) for m in local]
        return [float(np.mean(abs(l-r))),float(((x.iloc[a:b].median()-ref).abs()/scale).mean())]
    history=[diag(a,b) for a,b in zip(edges[1:4],edges[2:5])]
    fitting=[];routers=[];caches={}
    for k in range(5,len(edges)-1):
        train_stop,gu,h,a,b=edges[k-3:k+2]
        phase='fit' if k<13 else 'cal'
        i=k-(5 if phase=='fit' else 13)
        inputs=diag(h,a)
        cuts=np.quantile(history[-8:],.75,axis=0)
        flags=inputs>cuts
        if phase=='cal' and not routers:
            ridge=learn(fitting, fp_cost=4 if marginal else 1)
            router_ref=ridge.predict([r['diag'] for r in fitting])
            routers=[BudgetRouter(ridge,router_ref,.5) for _ in range(runs)]
            if rich:
                for router in routers:router.seen=1  # first-window credit; hard phase cap below
            (out/'router.json').write_text(json.dumps(dict(mean=ridge[0].mean_.tolist(),scale=ridge[0].scale_.tolist(),
                coef=ridge[1].coef_.tolist(),intercept=ridge[1].intercept_,ref=router_ref.tolist(),diags=history)))
        prompt=('Return JSON for a LightGBM wash-trade classifier. Keys: trees integer 20..160, leaves 3..63, '
                'child 5..300, history_fraction number 0.1..1, ops list of 1 to 4 [operation,column,column] triples. '
                'Operations are gap, difference, product. Fields '+','.join(x.columns)+'. Count and amount deviation '
                'features use only previous seconds. Optimize AP and recall at one percent historical FPR. '
                'Previous model disagreement and drift: '+str(inputs)+'. Return only the object.')
        for run in range(1 if phase=='fit' else runs):
            for arm in (('always',) if phase=='fit' else ('local','rule','always','cue')):
                start=perf_counter()
                ref_scores=np.mean([m(gu,b) for m in local],axis=0)
                index=a-gu;split=h-gu
                frozen=(ref_scores[index:],threshold(y[h:a],ref_scores[split:index]))
                def decide():
                    if arm=='cue':return routers[run].sent < (3 if marginal else 4) and routers[run].predict([context])[0]>0
                    return arm=='always' or (arm=='rule' and flags.any())
                cache=caches.get((phase,run,arm))
                def assess(spec):
                    pred=specscores(spec,x,y,train_stop,gu,b)
                    weights=(.25,.5,.75,1.) if rich else (.5,)
                    weight=max(weights,key=lambda w:quality(y[gu:h],(1-w)*ref_scores[:split]+w*pred[:split]))
                    vals=(1-weight)*ref_scores+weight*pred
                    return (vals[index:],threshold(y[h:a],vals[split:index])),quality(y[gu:h],vals[:split])
                best,utility=frozen,quality(y[gu:h],ref_scores[:split])
                if cache:
                    trial,q=assess(cache)
                    if q>utility:best,utility=trial,q
                context = inputs
                if marginal:
                    local_utility = quality(y[gu:h], ref_scores[:split])
                    context = [*inputs, utility - local_utility, local_utility]
                def adapt(spec,_):
                    trial,q=assess(spec)
                    if q<=utility:return best,False
                    caches[phase,run,arm]=spec
                    return trial,True
                (scores,cut),log=serve(decide,lambda:frozen,adapt,request_config,prompt,15)
                if log['status']=='local' and best is not frozen:scores,cut=best;log['status']='reuse'
                log['elapsed_ms']=(perf_counter()-start)*1000
                row=dict(phase=phase,window=i,run=run,arm=arm,diag=inputs,high=bool(flags.any()),
                         high_disagreement=bool(flags[0]),high_drift=bool(flags[1]),threshold=cut,labels=y[a:b].tolist(),
                         scores=scores.tolist(),local_scores=frozen[0].tolist(),local_threshold=frozen[1],**log)
                (out/f'{phase}-{i}-{run}-{arm}.json').write_text(json.dumps(row))
                if model and log["status"] in ("http_400_local", "http_401_local", "http_403_local", "http_404_local"):
                    raise ValueError(f"Model request failed: {model} {log['status']}")
                if phase=='fit':
                    if marginal:
                        row = dict(row, diag=context, local_scores=best[0].tolist(), local_threshold=best[1])
                        (out/f'marginal-{i}.json').write_text(json.dumps(dict(context=context,
                            skip_scores=best[0].tolist(), skip_threshold=best[1])))
                    fitting.append(row)
        history.append(inputs)
        print(phase,i,flush=True)


def history_features(df):
    """Add only aggregates from seconds that have closed before this trade."""
    x=frame_features(df)
    t=df.time.to_numpy();right=t.searchsorted(t)
    for c in ('buyer_all_btc_sum','seller_all_btc_sum','price_deviation'):
        values=np.log1p(np.abs(df[c].to_numpy()))
        total=np.r_[0.,np.cumsum(values)]
        for interval in (10,300):
            left=t.searchsorted(t-interval)
            x[c+str(interval)]=(total[right]-total[left])/np.maximum(1,right-left)
    amounts=df.groupby(['bitcoins','time'],sort=True).size().rename('n').reset_index()
    groups=amounts.groupby('bitcoins')
    amounts['prior']=groups.n.cumsum()-amounts.n
    amounts['gap']=amounts.time-groups.time.shift()
    prior=amounts.set_index(['bitcoins','time']).reindex(pd.MultiIndex.from_frame(df[['bitcoins','time']]))
    x['repeat_count']=np.log1p(prior.prior.to_numpy())
    x['repeat_gap']=np.log1p(prior.gap.to_numpy())
    return x


def micro_features(df, base):
    """Describe earlier completed trading seconds, including across equal timestamps."""
    columns = ["bitcoins", "buyer_all_btc_sum", "seller_all_btc_sum", "price_deviation"]
    groups = df.groupby("time", sort=True)[columns].agg(["mean", "max"])
    seconds = groups.index.to_numpy()
    before = seconds.searchsorted(df.time.to_numpy(), side="left")
    features = {}
    for lag in (1, 2, 5):
        idx = before - lag
        for field, stat in groups:
            values = groups[field, stat].to_numpy()
            features[f"prior{lag}_{field}_{stat}"] = np.where(idx >= 0, values[idx], np.nan)
    for side in ("buyer", "seller"):
        name = side + "_all_btc_sum_mean"
        features[side + "_step"] = np.log1p(abs(features["prior1_" + name] - features["prior2_" + name]))
    return pd.concat([base, pd.DataFrame(features, index=base.index)], axis=1)


def main():
    from argparse import ArgumentParser
    from pathlib import Path
    from .drift_report import summarize
    parser = ArgumentParser(description="Run the four online policies on the Mt. Gox development partition.")
    parser.add_argument("--development", type=Path, default=Path("data/gox_v5_history_dev.csv"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--micro", action="store_true", help="use stronger local models for all four arms")
    parser.add_argument("--marginal", action="store_true", help="estimate the incremental utility of refreshing the cached adapter")
    parser.add_argument("--model", help="override only the model ID for this experiment")
    args = parser.parse_args()
    trade_experiment(pd.read_csv(args.development), args.output_dir, args.runs, rich=True, micro=args.micro, marginal=args.marginal, model=args.model)
    runs, summary = summarize(args.output_dir)
    runs.to_csv(args.output_dir / "runs.csv", index=False)
    summary.to_csv(args.output_dir / "summary.csv")


if __name__ == "__main__":
    main()
