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
