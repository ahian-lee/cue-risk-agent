"""Development-only forward comparison of paid refinement and executable memory."""
from functools import cache
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scipy.special import expit
from .risk_sandbox import BASELINE, boundaries, features, fit_validation, load_transactions, task_windows
from .verifier import measured_plan


def metrics(labels, scores):
    if not np.any(labels):
        # sklearn AP's empty-positive convention. Recall has a zero denominator.
        import warnings
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="No positive class found")
            return average_precision_score(labels,scores), np.nan
    fpr, tpr, _ = roc_curve(labels, scores)
    return average_precision_score(labels, scores), tpr[fpr <= .01].max()


def window_samples(block, rows, library, width):
    """Fit score calibration only to temporally prior validation predictions."""
    val, oot = block.sections[1:]
    labels = block.frame.Class.to_numpy()
    @cache
    def calibrated(plan):
        fit = fit_validation(plan, block)
        raw = fit.model.booster_.predict(features(block.frame, plan), raw_score=True, num_threads=4)
        # Symmetric shrinkage of raw margins prevents extreme trees dominating a mixture.
        raw = np.arcsinh(raw).reshape(-1, 1)
        scale = LogisticRegression(C=1.).fit(raw[val], labels[val])
        slope = max(.1, float(scale.coef_[0, 0]))
        return expit(scale.intercept_[0] + slope * raw[:, 0])

    for p in rows:
        draft, revision = (measured_plan(p[k+"_plan"]) for k in ("base","revised"))
        def combine(plans):
            predictions = np.stack([calibrated(plan) for plan in dict.fromkeys(plans)])
            quality = np.array([average_precision_score(labels[val], v[val]) for v in predictions])
            return np.average(predictions, axis=0, weights=np.exp(4 * (quality - quality.max())))

        outputs = {}
        for side in ("chosen","rejected","unfiltered"):
            candidates = library[side][:width]
            outputs[side] = combine([BASELINE, draft, *candidates])
        anchor = outputs["chosen"]
        outputs.update(base=calibrated(draft), baseline=calibrated(BASELINE),
                       paid=(anchor+calibrated(revision))/2, rewrite=calibrated(revision))
        val_ap = average_precision_score(labels[val], anchor[val])
        context = [val_ap, p["features"]["draft_val"], p["features"]["prevalence"],
                   np.std(anchor[val]-calibrated(draft)[val])]
        yield dict(task=p["task"], run=p["run"], x=context, tokens=p["base_tokens"],
                   extra=p["extra_tokens"], y=labels[oot],
                   scores={k:v[oot] for k,v in outputs.items()})


def bank(history):
    """Rank both ends by mean signed utility on prior tasks, equalize candidate budgets."""
    effects = {}
    for p in history:
        for role, sign in (("revised", 1),("base",-1)):
            plan = measured_plan(p[role+"_plan"])
            effects.setdefault(plan, []).append(sign*(p["delta"]-.00001*p["extra_tokens"]))
    ordered = sorted(effects, key=lambda k:np.sum(effects[k])/(4+len(effects[k])), reverse=True)
    neutral = list(effects)
    np.random.default_rng(71).shuffle(neutral)
    return dict(chosen=ordered, rejected=list(reversed(ordered)), unfiltered=neutral)


def development(out, width):
    frame = load_transactions()
    a,b,c = boundaries(frame,(.12,.40,.72))
    source=Path("outputs/round2_run")
    history, dev, cal = [], [], []
    for phase, part in (("dev",frame.iloc[a:b]),("cal",frame.iloc[b:c])):
        for i, block in enumerate(task_windows(part)):
            rows=json.loads((source/f"{phase}-{i:02}.json").read_text())["pairs"]
            if history:
                samples=window_samples(block,rows,bank(history),width)
                (dev if phase=="dev" else cal).extend(samples)
            if phase=="dev":
                history.extend(rows)
    gain=[(average_precision_score(p["y"],p["scores"]["paid"])-
           average_precision_score(p["y"],p["scores"]["chosen"]))/p["extra"] for p in dev]
    model=make_pipeline(StandardScaler(),Ridge(alpha=8)).fit([p["x"] for p in dev],gain)
    result=[]
    for price in (0.,1e-6,1e-5,5e-5,1e-4,5e-4,.001,.01):
        for policy in ("cascade","chosen","rejected","unfiltered","baseline","base","rewrite"):
            for run in sorted({p["run"] for p in cal}):
                ys, predictions, aps, recalls, tokens = [],[],[],[],[]
                for p in (p for p in cal if p["run"]==run):
                    branch=policy
                    if policy=="cascade":
                        branch="paid" if model.predict([p["x"]])[0]>price else "chosen"
                    score=p["scores"][branch]
                    ap,recall=metrics(p["y"],score)
                    ys.append(p["y"])
                    predictions.append(score)
                    aps.append(ap)
                    recalls.append(recall)
                    tokens.append(0 if branch=="baseline" else p["tokens"]+p["extra"]*(branch in ("paid","rewrite")))
                pooled,_=metrics(np.concatenate(ys),np.concatenate(predictions))
                result.append(dict(price=price,policy=policy,run=run,macro=np.mean(aps),pooled=pooled,
                                   recall=np.mean(recalls),tokens=np.mean(tokens)))
    pd.DataFrame(result).to_csv(out,index=False,mode="x")
