"""Development diagnostic: replay valid measured proposals without issuing requests."""
from functools import lru_cache
from itertools import combinations
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from .market import trade_cases, local_models, frame_features, history_features, micro_features, specscores
from .reuse import quality
from .online import threshold


def enumerate_routes(df, directory, rich, *, micro=False):
    """Exhaust shared masks up to half the windows, replaying a separate cache per draw."""
    directory=Path(directory)
    def row(i,r,arm):
        return json.loads((directory/f'cal-{i}-{r}-{arm}.json').read_text())
    x=history_features(df) if rich else frame_features(df)
    if micro:
        x = micro_features(df, x)
    y=df.wash.to_numpy(dtype=int);edges=trade_cases(df)
    models=local_models(x,y,edges[1])
    periods={};values={};plans={}
    for i in range(8):
        tr,g,h,a,b=edges[10+i:15+i]
        pred=np.mean([m(g,b) for m in models],axis=0)
        periods[i]=(tr,g,h,a,b,pred)
        for r in range(3):
            result=row(i,r,'always')
            if result['status'] not in ('invalid_response_local','timeout_local','transport_local') and result['plan']:
                plans[i,r]=json.dumps(result['plan'],sort_keys=True)
    @lru_cache(None)
    def branch(i,key):
        tr,g,h,a,b,pred=periods[i]
        ranked=pred
        if key is not None:
            proposal=specscores(json.loads(key),x,y,tr,g,b)
            weights=(.25,.5,.75,1.) if rich else (.5,)
            w=max(weights,key=lambda v:quality(y[g:h],(1-v)*pred[:h-g]+v*proposal[:h-g]))
            ranked=(1-w)*pred+w*proposal
        q=quality(y[g:h],ranked[:h-g])
        t=threshold(y[h:a],ranked[h-g:a-g])
        s=ranked[a-g:]
        alert=s>t;labels=y[a:b]
        return q,s,int(labels[alert].sum()),int((1-labels[alert]).sum())
    active=[i for i in range(8) if row(i,0,'local')['high']]
    masks=[list(ids) for n in range(5) for ids in combinations(range(8),n)]
    records=[]
    high_counts=[set() for _ in range(3)]
    for ids in masks:
        outcomes=[]
        for r in range(3):
            key=None;trajectory=[]
            for i in range(8):
                best=branch(i,None)
                if key:
                    prior=branch(i,key)
                    if prior[0]>best[0]:best=prior
                if i in ids:
                    if (i,r) not in plans:best=branch(i,None)
                    else:
                        new=branch(i,plans[i,r])
                        if new[0]>best[0]:
                            key=plans[i,r];best=new
                trajectory.append(best)
            outcomes.append(trajectory)
        for group,selection in [('all',list(range(8))),('high',active)]:
            if not selection:continue
            labels=np.concatenate([y[periods[i][3]:periods[i][4]] for i in selection])
            tp=np.mean([sum(t[i][2] for i in selection) for t in outcomes])
            fp=np.mean([sum(t[i][3] for i in selection) for t in outcomes])
            if group == "high":
                for counts, trajectory in zip(high_counts, outcomes):
                    counts.add((sum(trajectory[i][3] for i in selection),
                                sum(trajectory[i][2] for i in selection)))
            records.append(dict(mask=','.join(map(str,ids)),scope=group,tp=tp,fp=fp,
                                ap=np.mean([average_precision_score(labels,np.concatenate([t[i][1] for i in selection])) for t in outcomes])))
    # Permit a different oracle route for every draw and discard the AP constraint.
    # A TP upper bound below the required count rules out a joint alert win.
    peer = pd.read_csv(directory / "runs.csv").query("scope == 'high' and arm in ['local','rule']")
    means = peer.groupby("arm")[["fp","tp"]].mean()
    cap = int(np.ceil(3 * means.fp.min()) - 1)
    frontier = {0: 0}
    for counts in high_counts:
        next_frontier = {}
        for f0, t0 in frontier.items():
            for f1, t1 in counts:
                if f0 + f1 <= cap:
                    next_frontier[f0+f1] = max(next_frontier.get(f0+f1, 0), t0+t1)
        frontier = next_frontier
    bound = dict(max_total_fp=cap, max_total_tp=max(frontier.values(), default=None),
                 must_exceed_total_tp=round(3*means.tp.max()))
    (directory / "high_alert_bound.json").write_text(json.dumps(bound, indent=2))
    return pd.DataFrame(records)


if __name__ == "__main__":
    from argparse import ArgumentParser
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--directory", required=True, type=Path)
    parser.add_argument("--development", default=Path("data/gox_v5_history_dev.csv"), type=Path)
    parser.add_argument("--micro", action="store_true")
    parser.add_argument("--rich", action="store_true")
    args = parser.parse_args()
    data = pd.read_csv(args.development)
    diagnostic = enumerate_routes(data, args.directory, args.rich or args.micro, micro=args.micro)
    diagnostic.to_csv(args.directory / "mask_diagnostic.csv", index=False)
