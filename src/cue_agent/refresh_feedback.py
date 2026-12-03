"""Give the proposer diagnostic information available before a refresh decision."""
import json
import numpy as np
from .online import threshold


def feedback(frame, labels, score):
    mid=len(labels)//2
    cut=threshold(labels[:mid],score[:mid])
    y,p=np.asarray(labels[mid:],dtype=bool),score[mid:]
    missed=y & (p<=cut)
    false=(~y) & (p>cut)
    obs=frame.iloc[mid:]
    obj=dict(missed=int(missed.sum()),false_alerts=int(false.sum()))
    if missed.any() and false.any():
        scale=(obs.quantile(.75)-obs.quantile(.25)).clip(lower=.01)
        gaps=((obs[missed].median()-obs[false].median())/scale).dropna()
        cols=gaps.abs().nlargest(4).index
        obj["median_gap_missed_minus_false_over_IQR"]={k:round(float(gaps[k]),3) for k in cols}
    return (" Completed historical guard window error analysis: "+json.dumps(obj)+
            ". Prefer robust interactions informed by this evidence; preserve rare-event recall "
            "without new false alerts at the historical operating point.")


def guard_quality(y,p):
    """Score both chronological transitions, so a single anomalous half gets less weight."""
    from .online import outcomes
    from sklearn.metrics import average_precision_score
    n=len(y)
    rates=[]
    for a,b in ((n//3,2*n//3),(2*n//3,n)):
        if not (y[:a]==0).any():
            continue
        cut=threshold(y[:a],p[:a])
        r=outcomes(y[a:b],p[a:b],p[a:b]>cut)
        rates.append((r["tp"]-4*r["fp"])/(b-a))
    return average_precision_score(y,p)+(min(rates) if rates else 0.)
