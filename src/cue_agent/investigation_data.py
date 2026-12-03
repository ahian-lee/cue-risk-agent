"""Development-only data for the investigator; named sources have no holdout argument."""
import argparse
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from scipy.special import logit,expit
from sklearn.ensemble import RandomForestClassifier

from .investigation import RECIPES,Evidence,compact,rounded,demonstrate
from .ledger import design
from .market import history_features,micro_features,trade_cases
from .online import threshold

FILES={"ethereum":"ptx_development.csv","gox_prior":"gox_earlier_dev.csv","gox":"gox_v5_history_dev.csv"}


def split(t,a,b,n):
    cuts=[t.searchsorted(t[a+int((b-a)*i/n)]) for i in range(1,n)]
    return [a,*cuts,b]


def prepare(domain,version="original"):
    df=pd.read_csv(Path("data")/FILES[domain])
    eth=domain=="ethereum"
    clock=df.block.to_numpy() if eth else df.time.to_numpy()
    def at(f):
        return int(clock.searchsorted(clock[int(len(df)*f)]))
    end,cal= (at(.55),at(.59)) if eth else (at(.40),at(.45))
    if eth:
        methods=df.method.iloc[:end].value_counts().head(16).index.to_numpy()
        mat=design(df,methods,True)
        names=["value","gas","price","nonce","size","kind",*["method_"+str(j) for j in range(len(methods))],
               "fee_ratio","gas_size","gas_round","size_round"]
        x=pd.DataFrame(mat,columns=names)
        core=names[:6]
        y=df.label.to_numpy(int)
    else:
        x=micro_features(df,history_features(df))
        core=["size","rounded","sin","cos","count900","dev900"]
        y=df.wash.to_numpy(int)
    scores={}
    for name in RECIPES:
        cols=core if name=="compact" else list(x)
        xx=x[cols].fillna(x[cols].iloc[:end].median()).fillna(0)
        if name=="forest":
            m=RandomForestClassifier(n_estimators=100,max_depth=5,class_weight="balanced",n_jobs=4,random_state=42)
        else:
            leaves,child=(7,80) if name=="regularized" else (31,20)
            m=LGBMClassifier(n_estimators=100,num_leaves=leaves,min_child_samples=child,n_jobs=4,
                             deterministic=True,force_col_wise=True,verbosity=-1,random_state=71)
        m.fit(xx.iloc[:end],y[:end])
        # Fix tree-accumulation order: rounding differences on tied scores can move a 99th percentile alert.
        if name=="forest":
            m.n_jobs=1
        raw=logit(np.clip(m.predict_proba(xx)[:,1],1e-7,1-1e-7))
        platt=LogisticRegression().fit(raw[end:cal,None],y[end:cal])
        scores[name]=expit(platt.intercept_[0]+max(.01,platt.coef_[0,0])*raw)
    features=x[core].copy()
    ref=features.iloc[:end].median()
    scale=(features.iloc[:end].quantile(.75)-features.iloc[:end].quantile(.25)).clip(lower=.01)
    sets=[]
    if domain in ("ethereum","gox_prior"):
        stop,valid=(at(.77),at(.84)) if eth else (at(.82),len(df))
        for role,l,r,n in (("train",cal,stop,18 if eth else 32),("val",stop,valid,5 if eth else 8)):
            for i,(a,b) in enumerate(zip((es:=split(clock,l,r,n)),es[1:])):
                s=split(clock,a,b,4)
                sets.append((role,i,*s))
    if domain!="gox_prior":
        if eth:
            s=split(clock,at(.84),at(.87),3)[:-1]+split(clock,at(.87),len(df),8)
        else:
            s=trade_cases(df)[10:]
        for i in range(8):
            sets.append(("eval",i,*s[i:i+5]))
    cases=[]
    for role,i,e,v,c,a,b in sets:
        # The runtime receives only evidence [e,v) and sandbox [v,c); labels [a,b) are evaluator-only.
        assert cal<=e<v<c<a<b
        ey=y[e:v]; es={k:p[e:v] for k,p in scores.items()}
        candidates={}
        mid=e+(v-e)//2
        for k,p in scores.items():
            if mid==e or mid==v or (y[e:mid]==0).sum()==0 or not y[mid:v].any():
                candidates[k]=dict(ap=None,utility=None)
            else:
                candidates[k]=rounded(compact(y[mid:v],p[mid:v],threshold(y[e:mid],p[e:mid])))
        drift=((features.iloc[e:v].median()-ref)/scale).abs().nlargest(3)
        for inc in ("compact","rich","regularized"):
            cutoff=threshold(y[end:cal],scores[inc][end:cal])
            yy,pp=y[e:v],scores[inc][e:v]
            fp=(yy==0)&(pp>cutoff);fn=(yy==1)&(pp<=cutoff)
            gap=(features.iloc[e:v][fn].median()-features.iloc[e:v][fp].median())/scale
            gap=gap.dropna().sort_values(key=abs,ascending=False).head(3).to_dict()
            profile=rounded(dict(domain="Ethereum phishing" if eth else "Mt. Gox wash trading",incumbent=inc,
                peak_drift=float(drift.iloc[0]),model_disagreement=float(np.std(np.stack(list(es.values())),axis=0).mean()),
                previous_false_alerts=int(fp.sum()),previous_misses=int(fn.sum())))
            def portrait(mask):
                dif=((features.iloc[e:v][mask].median()-ref)/scale).dropna()
                return dif.sort_values(key=abs,ascending=False).head(3).to_dict()
            evidence={"errors":rounded(dict(fp_count=int(fp.sum()),fn_count=int(fn.sum()),
                       false_profile=portrait(fp),missed_profile=portrait(fn),
                       missed_minus_false_medians=gap,recipes=candidates)),
                      "history":rounded(dict(closed_rows=len(ey),positive_rate=float(ey.mean()),
                       feature_drift=drift.to_dict(),recipes=candidates))}
            if version=="stable":
                profile.update(version=version,prior_support="adequate" if min(int(yy.sum()),int((yy==0).sum()))>=4 else "insufficient")
                changes={}
                for k in RECIPES:
                    halves=[]
                    for part in (slice(e,v),slice(mid,v)):
                        yy_part=y[part]
                        if len(np.unique(yy_part))<2:
                            break
                        u=[compact(yy_part,scores[j][part],threshold(y[end:cal],scores[j][end:cal]))
                           for j in (inc,k)]
                        halves.append(u[1]["utility"]-u[0]["utility"])
                    if len(halves)==2:
                        changes[k]=min(halves)
                shortlist=sorted((k for k in changes if k!=inc and changes[k]>0),key=changes.get,reverse=True)
                for view in evidence.values():
                    view["shortlist"]=shortlist
                    view["worst_prior_net_gain"]=rounded(changes)
                    view["recipes"]={k:{"utility":v["utility"]} for k,v in candidates.items()}
            env=Evidence(domain,inc,profile,evidence,ey,es,y[v:c],{k:p[v:c] for k,p in scores.items()},
                         tuple(map(int,(clock[cal-1],clock[e],clock[v-1],clock[v],clock[c-1],clock[a]))))
            key=f"{domain}-{role}-{i}-{inc}"
            target=None
            if role in ("val","eval"):
                cut_slice=slice(c,a) if (y[c:a]==0).any() else slice(end,cal)
                target=dict(y=y[a:b],scores={k:p[a:b] for k,p in scores.items()},
                            cuts={k:threshold(y[cut_slice],p[cut_slice]) for k,p in scores.items()},
                            bounds=(a,b))
            cases.append((role,key,i,env,target))
    return cases


def build(out,version="original"):
    out.mkdir(parents=True,exist_ok=False)
    data={"train":[],"val":[]}
    seen=set()
    audit=[];held=[];validation=[];excluded=[]
    for domain in FILES:
        for role,key,i,env,target in prepare(domain,version):
            if role=="eval":
                held.append((key,i,env,target))
                continue
            if role=="val":
                validation.append((key,i,env,target))
            s=demonstrate(env)
            msgs=s.dialogue()[:-1]
            blob=json.dumps(msgs,sort_keys=True)
            trials=[t["observation"] for t in s.trace if "supported" in t["observation"]]
            reason=("duplicate" if blob in seen else "insufficient sandbox support"
                    if trials and not trials[0]["supported"] else None)
            if reason:
                excluded.append(dict(id=key,role=role,reason=reason))
                continue
            seen.add(blob)
            data[role].append(dict(id=key,messages=msgs))
            audit.append(dict(id=key,role=role,domain=domain,steps=len(s.trace),adopt=s.selected!=env.inc,
                              supported=any(t["observation"].get("supported") for t in s.trace),
                              clean=True,spans=env.spans,trace=s.trace))
    for role,rows in data.items():
        (out/(role+".jsonl")).write_text("".join(json.dumps(r)+"\n" for r in rows))
    (out/"audit.jsonl").write_text("".join(json.dumps(r)+"\n" for r in audit))
    (out/"excluded.json").write_text(json.dumps(excluded,indent=2))
    joblib.dump(validation,out/"validation.joblib")
    joblib.dump(held,out/"evaluation.joblib")
    print({k:len(v) for k,v in data.items()}, "evaluation cases",len(held))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out",type=Path)
    ap.add_argument("--version",choices=("original","stable"),default="original")
    args=ap.parse_args()
    build(args.out,args.version)
