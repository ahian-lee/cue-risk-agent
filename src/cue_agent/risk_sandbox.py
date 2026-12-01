"""Chronological credit-card fraud backtests. All window endpoints exclude ties."""
from dataclasses import dataclass
from gzip import GzipFile
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from urllib.request import Request, urlopen
from shutil import copyfileobj

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import average_precision_score, roc_curve

from .verifier import Operator, Plan, validate_plan

URL = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
COLUMNS = ["Time", *(f"V{i}" for i in range(1, 29)), "Amount", "Class"]
OPS = {f"vel_{w}s": Operator("volume", w) for w in (60, 300, 3600)}
OPS.update(amt_ratio_900s=Operator("amt_ratio", 900), hour_cyc=Operator("hour_cyc"),
           v14_amt=Operator("interaction"), top_v_norm=Operator("top_v_norm"))
BASELINE = Plan(())


def task_windows(frame, target=14):
    """Close each segment at a timestamp boundary after row and case minima.

    During historical replay an observed label may close its own segment. The
    next segment uses only later arrivals. Incomplete phase tails are unused.
    """
    times = frame.Time.to_numpy()
    positives = np.flatnonzero(frame.Class.to_numpy() == 1)
    start = 0
    while start < len(frame):
        cuts = [start]
        for fraction, cases in ((.6, 2), (.2, 1), (.2, 1)):
            first = positives.searchsorted(cuts[-1])
            if first + cases > len(positives):
                return
            last = max(cuts[-1] + int(len(frame) * fraction / target) - 1, positives[first + cases - 1])
            if last >= len(frame):
                return
            cuts.append(int(times.searchsorted(times[last], side="right")))
        _, a, b, end = cuts
        yield SplitBundle(frame.iloc[start:end], a - start, b - start)
        start = end


def load_transactions(path=Path("data/creditcard.csv")):
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        request = Request(URL, headers={"Accept-Encoding": "gzip"})
        with urlopen(request, timeout=180) as src, NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            if src.headers.get("Content-Encoding") == "gzip":
                with GzipFile(fileobj=src) as decoded:
                    copyfileobj(decoded, tmp)
            else:
                copyfileobj(src, tmp)
        incoming = Path(tmp.name)
    else:
        incoming = path
    df = pd.read_csv(incoming, usecols=COLUMNS)
    if len(df) != 284807 or df.Time.isna().any() or not df.Class.isin([0, 1]).all() or df.Class.sum() != 492:
        raise ValueError("incomplete or unexpected creditcard.csv")
    if incoming != path:
        incoming.replace(path)
    return df.sort_values("Time", kind="stable").reset_index(drop=True)


@dataclass(frozen=True)
class SplitBundle:
    frame: pd.DataFrame
    train_end: int
    val_end: int

    @property
    def sections(self):
        return (slice(0, self.train_end), slice(self.train_end, self.val_end), slice(self.val_end, None))


def boundaries(frame, fractions):
    time = frame.Time.to_numpy()
    if not len(time) or not np.isfinite(time).all() or np.any(time[1:] < time[:-1]):
        raise ValueError("finite ordered times required")
    return [int(time.searchsorted(time[int(len(time) * f)])) for f in fractions]


def split_bundle(frame):
    a, b = boundaries(frame, (.6, .8))
    if not 0 < a < b < len(frame):
        raise ValueError("empty time segment")
    return SplitBundle(frame, a, b)


def features(frame, plan):
    validate_plan(plan)
    x = frame[COLUMNS[1:-1]].copy()
    time, amount = frame.Time.to_numpy(), x.Amount.to_numpy()
    if not np.isfinite(time).all() or np.any(time[1:] < time[:-1]):
        raise ValueError("ordered finite timestamps required for history")
    for i, op in enumerate(plan.operators):
        if op.kind in ("volume", "deviation", "amt_ratio"):
            end = time + op.offset
            left, right = time.searchsorted(end - op.window), time.searchsorted(end)
            values = right - left
            if op.kind != "volume":
                sums = np.r_[0., np.nancumsum(amount)]
                counts = np.r_[0, np.cumsum(np.isfinite(amount))]
                n = counts[right] - counts[left]
                mean = np.divide(sums[right] - sums[left], n, out=np.full(len(n), np.nan), where=n > 0)
                values = (amount - mean if op.kind == "deviation" else
                          np.divide(amount, mean, out=np.full(len(n), np.nan), where=mean > 0))
        elif op.kind == "interaction":
            values = x.V14 * np.log1p(amount)
        elif op.kind == "hour_cyc":
            angle = 2 * np.pi * (time % 86400) / 86400
            x[f"hour_sin_{i}"] = np.sin(angle)
            values = np.cos(angle)
        elif op.kind == "top_v_norm":
            values = np.linalg.norm(x[["V10", "V12", "V14", "V17"]], axis=1)
        else:
            values = frame[COLUMNS[1:-1]].isna().sum(axis=1)
        x[f"{op.kind}_{i}"] = values
    return x


@dataclass(frozen=True)
class BacktestRecord:
    plan: Plan
    engine: str
    iterations: int
    periods: tuple
    val_pr_auc: float
    oot_pr_auc: float
    oot_recall_at_1pct_fpr: float
    elapsed_ms: float


@dataclass(frozen=True)
class ValidationFit:
    plan: Plan
    bundle: SplitBundle
    model: LGBMClassifier
    val_ap: float
    elapsed_ms: float


def fit_validation(plan, bundle):
    validate_plan(plan)
    start = perf_counter()
    frame = bundle.frame.iloc[:bundle.val_end]
    x = features(frame, plan)
    a = bundle.train_end
    if any(y.nunique() != 2 for y in (frame.Class.iloc[:a], frame.Class.iloc[a:])):
        raise ValueError("single-class train or validation period")
    labels = frame.Class.iloc[:a]
    weight = np.sqrt((labels == 0).sum() / (labels == 1).sum())
    model = LGBMClassifier(scale_pos_weight=weight if plan.balanced else 1.0, n_jobs=4, random_state=17, num_leaves=plan.leaves,
                           min_child_samples=plan.min_child_samples, n_estimators=plan.trees, verbosity=-1,
                           deterministic=True, force_col_wise=True)
    model.fit(x.iloc[:a], frame.Class.iloc[:a])
    val = average_precision_score(frame.Class.iloc[a:], model.predict_proba(x.iloc[a:])[:, 1])
    return ValidationFit(plan, bundle, model, float(val), (perf_counter() - start) * 1000)


def score_oot(fitted):
    bundle, model, plan = fitted.bundle, fitted.model, fitted.plan
    start = perf_counter()
    frame = bundle.frame
    test = bundle.sections[-1]
    y = frame.Class.iloc[test]
    if y.nunique() != 2:
        raise ValueError("single-class OOT period")
    pred = model.predict_proba(features(frame, plan).iloc[test])[:, 1]
    fpr, tpr, _ = roc_curve(y, pred, drop_intermediate=False)
    periods = tuple((int(frame.Time.iloc[s].min()), int(frame.Time.iloc[s].max())) for s in bundle.sections)
    return BacktestRecord(plan, f"lightgbm.{type(model).__name__}", model.booster_.current_iteration(),
                          periods, fitted.val_ap, float(average_precision_score(y, pred)),
                          float(max(tpr[fpr <= .01])), fitted.elapsed_ms + (perf_counter() - start) * 1000)


def evaluate_feature_plan(plan, split_bundle):
    return score_oot(fit_validation(plan, split_bundle))


def pooled_scores(fit):
    """Put independent windows on a common validation-negative percentile scale."""
    frame = fit.bundle.frame
    pred = fit.model.predict_proba(features(frame, fit.plan))[:, 1]
    _, val, oot = fit.bundle.sections
    ref = np.sort(pred[val][frame.Class.iloc[val].to_numpy() == 0])
    if not len(ref):
        raise ValueError("validation needs negatives for rank calibration")
    left, right = ref.searchsorted(pred[oot]), ref.searchsorted(pred[oot], side="right")
    return frame.Class.iloc[oot].to_numpy(), (left + right + 1) / (2 * (len(ref) + 1))


def anchor_candidates(positives, query, width):
    """Nearest distinct preference-winning plans in standardized pre-decision context."""
    if not positives:
        return []
    def coords(f):
        return [f["val_ap"]-f["draft_val"], f["draft_val"], np.log(f["rows"]),
                np.log(f["prevalence"]), np.log(f["leaves"]), np.log(f["min_child"])]
    matrix = np.array([coords(f) for _, f, _ in positives])
    scale = matrix.std(axis=0)
    distances = np.linalg.norm((matrix - coords(query)) / np.where(scale > 1e-8, scale, 1.), axis=1)
    plans = list(dict.fromkeys(positives[i][2] for i in np.argsort(distances, kind="stable")))
    return plans[:width]


def select_anchor_plan(library, width, query, draft, fit):
    """Choose a plan using only already visible context and local validation fits.

    fit(plan) may cache Training/Val results. A server can pass a ValidationFit
    provider without providing an API client, test labels, or OOT predictions.
    """
    candidates = anchor_candidates(library, query, width)
    control = max((draft, BASELINE), key=lambda plan: fit(plan).val_ap)
    selected = max([control, *candidates], key=lambda plan: fit(plan).val_ap)
    return control, selected, set(candidates) - {draft, BASELINE}


def calibration_scores(pairs, blocks):
    """Reconstruct paired OOT score vectors only for the calibration stage."""
    from .verifier import measured_plan
    result = {}
    for task, block in blocks.items():
        cache = {}
        for row in pairs[task]:
            scores = []
            for role in ("base", "revised"):
                plan = measured_plan(row[role+"_plan"])
                if plan not in cache:
                    fit = fit_validation(plan, block)
                    cache[plan] = score_oot(fit).oot_pr_auc, pooled_scores(fit)
                observed, (y, rank) = cache[plan]
                if not np.isclose(observed, row[role+"_ap"]):
                    raise ValueError("calibration record mismatch")
                scores.append(rank)
            result[row["id"]] = y, *scores
    return result
