"""Rebuild the V6 business and timing tables from the two live runs and three CPU replays."""
from pathlib import Path
import json
from collections import Counter
import numpy as np
import pandas as pd
from cue_agent.drift_report import verify,verdict
from cue_agent.market import trade_cases


def main():
    out=Path('results/v6_development')
    out.mkdir(parents=True, exist_ok=True)
    dev=pd.read_csv('data/gox_v5_history_dev.csv')
    edges=trade_cases(dev)
    v=dev.iloc[edges[13]:]
    provider=[];paired=[]; signatures={};gates={}
    for model,id in [('glm','glm-5.3-flash'),('deepseek','deepseek-v4.1-flash')]:
        d=Path('outputs/v6_market_'+model)
        verify(d,expected_windows=8)
        runs=pd.read_csv(d/'runs.csv')
        gates[model]=verdict(runs)
        src=[json.loads(f.read_text()) for f in sorted(d.glob('cal-*.json'))]
        sent=[r for r in src if r['requests']]
        assert all(r['requested_model']==id for r in sent)
        assert all(r['response_model'].replace('-','.')==id.replace('-','.') for r in sent if r['response_id'])
        for r in src:
            a,b=edges[13+r['window']:15+r['window']]
            assert np.array_equal(dev.wash.iloc[a:b].to_numpy(),r['labels'])
            key=r['window'],r['run'],r['arm']
            if model=='glm':signatures[key]=r['local_scores']
            else: assert signatures[key]==r['local_scores']
        for (scope,arm),frame in runs.groupby(['scope','arm']):
            if scope not in ('all','high'):continue
            relevant=[r for r in src if r['arm']==arm and (scope=='all' or r['high'])]
            calls=[r for r in relevant if r['requests']]
            assert len(frame)==3
            def metric(m): return frame[m].mean()
            detected=[];false_btc=[]
            for run in range(3):
                caught=total=legit=0.
                for r in relevant:
                    if r['run']!=run:continue
                    a,b=edges[13+r['window']:15+r['window']]
                    qty=dev.bitcoins.iloc[a:b].to_numpy()
                    alert=np.array(r['scores'])>r['threshold']
                    y=np.asarray(r['labels'],bool)
                    caught+=qty[y&alert].sum();total+=qty[y].sum();legit+=qty[~y&alert].sum()
                detected.append(caught/total);false_btc.append(legit)
            provider.append(dict(model=model,scope=scope,arm=arm,ap=metric('ap'),ap_std=frame.ap.std(),tp=metric('tp'),
                fp=metric('fp'),recall=metric('recall'),fpr=metric('fpr'),requests=len(calls),known_tokens=sum(r['tokens'] for r in relevant if r['tokens'] is not None),
                missing_usage=sum(r['tokens'] is None for r in relevant),timeouts=sum(r['status']=='timeout_local' for r in relevant),
                invalid=sum(r['status']=='invalid_response_local' for r in relevant),failures=dict(Counter(r['status'] for r in relevant if r['status'].endswith('_local') and r['status']!='validation_local')),
                latency_ms=metric('latency_ms'),p95_ms=np.quantile([r['elapsed_ms'] for r in relevant],.95),
                wash_volume_recall=np.mean(detected),legit_review_btc=np.mean(false_btc)))
        paired.append(runs.assign(model=model))
    pd.concat(paired).to_csv(out/'paired_runs.csv',index=False)
    pd.DataFrame(provider).to_csv(out/'providers.csv',index=False)
    (out/'development_checks.json').write_text(json.dumps(gates,indent=2))
    bench=[];fast=[];budgets=[]
    for run in range(1,4):
        d=Path(f'outputs/v6_fast_bench_{run}')
        l=pd.read_csv(d/'latency.csv').drop(columns='window');cascade=pd.read_csv(d/'screening.csv')
        for mode,a in {**dict(l.items()),'cascade_core_us':cascade.latency_us}.items():
            bench.append(dict(run=run,mode=mode,n=len(a),mean=a.mean(),p50=a.quantile(.5),p95=a.quantile(.95),p99=a.quantile(.99)))
        if run==1:
            f=pd.read_csv(d/'summary.csv'); fast.append(f)
            y=cascade.label.astype(bool)
            assert (y.to_numpy()==v.wash.to_numpy()).all()
            alert=cascade.alert
            tp=(y&alert).sum();fp=(~y&alert).sum()
            fast.append(pd.DataFrame([dict(mode='cascade',tp=tp,fp=fp,recall=tp/y.sum(),fpr=fp/(~y).sum(),precision=tp/(tp+fp),reviews_per_10k=alert.mean()*10000,expert_fraction=cascade.expert_called.mean())]))
            budgets.append(pd.read_csv(d/'budgets.csv').groupby(['mode','budget'],as_index=False)[['reviews','detected','cases']].sum())
        else:
            pd.testing.assert_frame_equal(pd.read_csv(d/'summary.csv'),fast[0])
            assert (Path('outputs/v6_fast_bench_1/budgets.csv').read_bytes()==(d/'budgets.csv').read_bytes())
    pd.concat(fast).to_csv(out/'fast_quality.csv',index=False)
    pd.concat(budgets).to_csv(out/'fixed_budget.csv',index=False)
    pd.DataFrame(bench).to_csv(out/'single_trade_latency.csv',index=False)
    print(pd.DataFrame(provider).query("scope=='all'")[['model','arm','ap','tp','fp','requests','timeouts','latency_ms','missing_usage']].to_string(index=False))


if __name__ == "__main__":
    main()
