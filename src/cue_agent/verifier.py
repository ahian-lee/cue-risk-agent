"""Closed feature language and checks on fitted LightGBM backtest receipts."""
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Operator:
    kind: str
    window: int = 0
    offset: int = 0


@dataclass(frozen=True)
class Plan:
    operators: tuple[Operator, ...]
    leaves: int = 31
    trees: int = 100
    min_child_samples: int = 20
    balanced: bool = False


def validate_plan(plan):
    if type(plan.leaves) is not int or not 2 <= plan.leaves <= 63:
        raise ValueError("invalid leaves")
    if type(plan.trees) is not int or not 10 <= plan.trees <= 150:
        raise ValueError("invalid trees")
    if type(plan.min_child_samples) is not int or not 5 <= plan.min_child_samples <= 300:
        raise ValueError("invalid min_child_samples")
    if type(plan.balanced) is not bool:
        raise ValueError("balanced must be boolean")
    for op in plan.operators:
        if type(op.offset) is not int or op.offset > 0:
            raise ValueError("LEAKED: future or invalid offset")
        if type(op.window) is not int:
            raise ValueError("invalid window")
        if op.kind in ("volume", "deviation", "amt_ratio"):
            if not 1 <= op.window <= 86400:
                raise ValueError("invalid historical window")
        elif op.kind not in ("interaction", "missing", "hour_cyc", "top_v_norm") or op.offset or op.window:
            raise ValueError("unsupported operator")


def audit_plan_and_outcome(plan, record):
    try:
        validate_plan(plan)
    except ValueError as exc:
        return "LEAKED" if "LEAKED" in str(exc) else "INVALID"
    if record is None:
        return "UNKNOWN"
    if record.plan != plan or record.engine != "lightgbm.LGBMClassifier" or record.iterations < 1:
        return "INVALID"
    tr, va, oot = record.periods
    if not (tr[0] <= tr[1] < va[0] <= va[1] < oot[0] <= oot[1]):
        return "LEAKED"
    metrics = (record.val_pr_auc, record.oot_pr_auc, record.oot_recall_at_1pct_fpr)
    if any(m is None or not isfinite(m) for m in metrics):
        return "UNKNOWN"
    return "VERIFIED" if all(0 <= m <= 1 for m in metrics) else "INVALID"


def paired_ap_draws(samples, draws=2000, seed=71):
    """Bootstrap pooled AP and mean incremental tokens with one weight per time task.

    Each sample is (task, labels, draft scores, revised scores, extra tokens).
    Predictions within a task and repeat always move together on both branches.
    """
    import numpy as np

    tasks, group = np.unique([s[0] for s in samples], return_inverse=True)
    counts = np.random.default_rng(seed).multinomial(len(tasks), np.full(len(tasks), 1 / len(tasks)), size=draws)
    y = np.concatenate([s[1] for s in samples])
    blocks = np.repeat(group, [len(s[1]) for s in samples])
    if not np.isin(y, [0, 1]).all() or any(np.sum(s[1]) == 0 for s in samples):
        raise ValueError("pooled AP requires measured binary outcomes with positives in each window")
    ap = []
    for col in (2, 3):
        if any(len(s[col]) != len(s[1]) for s in samples):
            raise ValueError("predictions must match each window")
        scores = np.concatenate([s[col] for s in samples])
        if not np.isfinite(scores).all():
            raise ValueError("invalid scores")
        levels, rank = np.unique(-scores, return_inverse=True)
        n = np.zeros((len(tasks), len(levels)))
        pos = np.zeros_like(n)
        np.add.at(n, (blocks, rank), 1)
        np.add.at(pos, (blocks, rank), y)
        estimates = []
        for w in np.array_split(counts, max(1, (draws + 63) // 64)):
            hits = w @ pos
            precision = hits.cumsum(axis=1) / np.maximum(1, (w @ n).cumsum(axis=1))
            estimates.extend((precision * hits).sum(axis=1) / hits.sum(axis=1))
        ap.append(np.array(estimates))
    cost = np.array([s[4] for s in samples])
    if not np.isfinite(cost).all() or (cost <= 0).any():
        raise ValueError("expected measured positive incremental token costs")
    cost_mean = (counts @ np.bincount(group, weights=cost)) / (counts @ np.bincount(group))
    return ap[1] - ap[0], cost_mean


def measured_plan(spec):
    plan = Plan(**{**spec, "operators": tuple(Operator(**op) for op in spec["operators"])})
    validate_plan(plan)
    return plan


def checked(record):
    if audit_plan_and_outcome(record.plan, record) != "VERIFIED":
        raise ValueError("unverified OOT measurement")
    return record
