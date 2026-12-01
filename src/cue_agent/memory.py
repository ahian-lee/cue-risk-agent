"""A calibrated two-bin regression on the expected return of one refinement."""
from dataclasses import asdict, dataclass
import json
from statistics import mean

import numpy as np
import pandas as pd
from scipy.stats import t
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .metrics import Decision, PairedOutcome, evaluate_policy, interval_decision
from .selector import continuous_features, net_bounds
from .verifier import Operator, Plan, audit_plan_and_outcome, paired_ap_draws
from .risk_sandbox import BASELINE, OPS, SplitBundle, evaluate_feature_plan, split_bundle, task_windows

NAMES = ("rows", "prevalence", "missing", "val_ap", "overlap", "history_gain", "memory_chars",
         "leaves", "trees", "min_child", "draft_val", "balanced")


@dataclass(frozen=True)
class Experience:
    description: str
    plan: Plan
    record: object
    validation_gain: float | None
    oot_gain: float | None
    prevalence: float
    rows: int

    @property
    def status(self):
        return audit_plan_and_outcome(self.plan, self.record)

    @property
    def text(self):
        names = {v: k for k, v in OPS.items()}
        spec = asdict(self.plan)
        spec["ops"] = [names.get(op, f"{op.kind} with offset {op.offset}") for op in self.plan.operators]
        del spec["operators"]
        return json.dumps({"history": self.description, "plan": spec, "audit": self.status,
                           "validation_gain": self.validation_gain, "oot_gain": self.oot_gain})


def history_tasks(frame):
    broad = split_bundle(frame)
    yield "all", broad
    median = frame.Amount.iloc[:broad.train_end].median()
    cut_times = frame.Time.iloc[[broad.train_end, broad.val_end]].to_numpy()
    for name, sub in (("low", frame[frame.Amount <= median]), ("high", frame[frame.Amount > median])):
        a, b = sub.Time.to_numpy().searchsorted(cut_times)
        yield name, SplitBundle(sub, int(a), int(b))
    # Match the scale of downstream tasks using completed historical windows.
    for i, block in enumerate(task_windows(frame, target=6)):
        yield f"early{i}", block


def seed_bank(frame, out):
    """Benchmark a fixed library on early broad and amount-specific populations."""
    catalog = [
        ("compact", ("vel_60s",), 5, 35, 100, True),
        ("long_velocity", ("vel_3600s", "hour_cyc"), 9, 60, 60, True),
        ("amount", ("amt_ratio_900s", "v14_amt"), 15, 80, 40, True),
        ("anomaly", ("top_v_norm",), 7, 40, 120, True),
        ("full", tuple(OPS), 63, 140, 10, False),
        ("raw_regularized", (), 5, 30, 80, True),
    ]
    bank, refs = [], {}
    for cohort, block in history_tasks(frame):
        reference = evaluate_feature_plan(BASELINE, block)
        refs[cohort] = asdict(reference)
        train = block.frame.iloc[:block.train_end]
        for label, ops, leaves, trees, child, balanced in catalog:
            plan = Plan(tuple(OPS[name] for name in ops), leaves, trees, child, balanced)
            rec = evaluate_feature_plan(plan, block)
            bank.append(Experience(f"{cohort}/{label}", plan, rec, rec.val_pr_auc-reference.val_pr_auc,
                                   rec.oot_pr_auc-reference.oot_pr_auc, train.Class.mean(), len(train)))
        future = Plan((Operator("volume", 300, 60),), 31, 100, 20)
        bank.append(Experience(f"{cohort}/centered_velocity", future, None, None, None, train.Class.mean(), len(train)))
    with (out / "history.json").open("x") as stream:
        json.dump({"references": refs, "memories": [dict(asdict(m), status=m.status) for m in bank]}, stream)
    return bank


def retrieve(context, draft, memories, verified=False):
    def similarity(card):
        # Surface matching ignores the temporal offset; audit checks it for CUE.
        a = {(op.kind, op.window) for op in draft.operators}
        b = {(op.kind, op.window) for op in card.plan.operators}
        overlap = len(a & b) / max(1, len(a | b))
        distance = abs(np.log(context["prevalence"] / card.prevalence))
        distance += abs(np.log(context["rows"] / card.rows))
        return overlap + 1/(1+distance) + 1/(1+abs(np.log(draft.leaves / card.plan.leaves)))
    pool = memories
    if verified:
        audited = [m for m in memories if m.status == "VERIFIED"]
        pool = [m for m in audited if min(m.validation_gain, m.oot_gain) > 0] or audited
    return max(pool, key=similarity)


def gate_inputs(context, draft, memory):
    a, b = set(draft.operators), set(memory.plan.operators)
    return {**context, "overlap": len(a & b) / max(1, len(a | b)), "leaves": draft.leaves,
            "trees": draft.trees, "min_child": draft.min_child_samples, "balanced": draft.balanced,
            "history_gain": memory.validation_gain, "memory_chars": len(memory.text)}


class UtilityGate:
    """Fit ridge on development deltas, then calibrate supported score bins by time block.

    Each time block gets one vote. Student-t bounds assume comparable block means.
    They describe score bins, not pointwise coverage under temporal drift.
    """
    def __init__(self, development, calibration, alpha=.1, *, split="ridge", predictions=None):
        self.split, self.alpha, self.draws = split, alpha, {}
        if predictions is not None and not 0 < alpha < .5:
            raise ValueError("directional bootstrap requires alpha between zero and one half")
        if split not in ("ridge", "gap"):
            raise ValueError("unknown partition")
        if not development or not calibration or not 0 < alpha < 1:
            raise ValueError("need development, independent calibration and 0 < alpha < 1")
        if {p["task"] for p in development} & {p["task"] for p in calibration}:
            raise ValueError("overlapping calibration tasks")
        x = np.stack([continuous_features(p["features"], NAMES) for p in development])
        self.masks = {tuple(row[len(NAMES):]) for row in x}
        self.model = make_pipeline(StandardScaler(), Ridge()).fit(x, [p["delta"] for p in development])
        self.cut = float(np.median(self.model.predict(x)))
        # Calibrate the partition with covariates and task IDs only. Pick the
        # nearest supported cut to the development median, or pool sparse bins.
        scores = [(float(self.model.predict([continuous_features(p["features"], NAMES)])[0]), p["task"])
                  for p in calibration if self.group(p["features"]) is not None]
        candidates = [c for c in {v for v, _ in scores} | {self.cut}
                      if min(len({task for v, task in scores if (v > c) == side}) for side in (0, 1)) >= 4]
        self.cut = min(candidates, key=lambda c: (abs(c-self.cut), c)) if candidates else None
        self.support = {}
        rows = []
        for p in calibration:
            group = self.group(p["features"])
            if group is not None:
                rows.append((group, p["task"], p["delta"], p["extra_tokens"]))
        self.bounds = {}
        if predictions is not None:
            for key in (0, 1):
                members = [p for p in calibration if self.group(p["features"]) == key]
                self.support[key] = len({p["task"] for p in members})
                if self.support[key] >= 4:
                    samples = [(p["task"], *predictions[p["id"]], p["extra_tokens"]) for p in members]
                    self.draws[key] = paired_ap_draws(samples)
            return
        frame = pd.DataFrame(rows, columns=["bin", "task", "gain", "cost"])
        for key, sub in frame.groupby("bin"):
            blocks = sub.groupby("task")[["gain", "cost"]].mean()
            self.support[int(key)] = len(blocks)
            if len(blocks) < 4:
                continue
            if not np.isfinite(blocks).all().all() or (blocks.cost <= 0).any():
                raise ValueError("missing calibration outcomes or invalid measured usage")
            center = blocks.mean()
            radius = blocks.sem() * t.ppf(1 - alpha / 4, len(blocks) - 1)
            self.bounds[key] = ((center.gain - radius.gain, center.gain + radius.gain),
                                (max(0., center.cost - radius.cost), center.cost + radius.cost))

    def group(self, features):
        row = continuous_features(features, NAMES)
        if tuple(row[len(NAMES):]) not in self.masks:
            return None
        if self.split == "gap":
            if any(pd.isna(features.get(k)) for k in ("val_ap", "draft_val")):
                return None
            return int(features["val_ap"] - features["draft_val"] > 0)
        return int(self.cut is not None and self.model.predict([row])[0] > self.cut)

    def interval(self, features, penalty):
        if penalty < 0 or not np.isfinite(penalty):
            raise ValueError("invalid token price")
        key = self.group(features)
        if key in self.draws:
            gain, cost = self.draws[key]
            return tuple(np.quantile(gain - penalty * cost, [self.alpha, 1-self.alpha]))
        bounds = self.bounds.get(key)
        return net_bounds(*bounds, penalty) if bounds is not None else None

    def decide(self, features, penalty):
        interval = self.interval(features, penalty)
        return interval_decision(*interval) if interval is not None else Decision.ABSTAIN


def sweep_lambda_curve(gate, eval_pairs, lambdas):
    curve = []
    for penalty in sorted(lambdas):
        outcomes, actions, tokens, scores = [], {}, [], []
        for p in eval_pairs:
            decision = gate.decide(p["features"], penalty)
            applied = decision == Decision.APPLY
            base, revised = p["base_ap"], p["revised_ap"]
            row = PairedOutcome(p["id"], p["task"], p["memory"], p["id"], p["run"],
                                base, revised - penalty * p["extra_tokens"] if revised is not None else None, None, None)
            outcomes.append(row)
            actions[p["id"]] = decision
            if applied and revised is None:
                raise ValueError("missing measured CUE counterfactual")
            scores.append(revised if applied else base)
            tokens.append(p["base_tokens"] + (p["extra_tokens"] if applied else 0))
        summary = evaluate_policy(outcomes, actions, decision_costs={key: 0. for key in actions})
        curve.append({"lambda": penalty, "apply_coverage": summary["apply_coverage"],
                      "abstain_coverage": sum(d == Decision.ABSTAIN for d in actions.values())/len(actions),
                      "reject_coverage": sum(d == Decision.REJECT for d in actions.values())/len(actions),
                      "mean_tokens": mean(tokens), "oot_pr_auc": mean(scores),
                      "net_gain_vs_base": summary["task_macro_reward_gain"]})
    return pd.DataFrame(curve)


def plot_curve(curve, path, naive_tokens, naive_ap):
    """Draw the observed cost/AP points in ordinary SVG coordinates."""
    x = list(curve.mean_tokens) + [naive_tokens]
    y = list(curve.oot_pr_auc) + [naive_ap]
    def scale(values, start, stop):
        lo, hi = min(values), max(values)
        return [start + (stop-start) * ((v-lo)/(hi-lo) if hi > lo else .5) for v in values]
    px, py = scale(x, 100, 505), scale(y, 200, 45)
    points = " ".join(f"{a:.1f},{b:.1f}" for a, b in zip(px[:-1], py[:-1]))
    circles = "".join(f'<circle cx="{a}" cy="{b}" r="4"><title>λ={l}, AP={ap:.5f}, tokens={c:.1f}</title></circle>'
                      for a, b, l, ap, c in zip(px, py, curve["lambda"], y, x))
    # The right panel shows measured grid values. Segments connect sampled
    # prices and do not estimate an exact transition price between them.
    positions = np.linspace(645, 990, len(curve))
    coverage = []
    for name, color in (("apply", "teal"), ("abstain", "slategray"), ("reject", "tomato")):
        xy = list(zip(positions, 215 - 165 * curve[f"{name}_coverage"]))
        line = " ".join(f"{a:.1f},{b:.1f}" for a,b in xy)
        marks = "".join(f'<circle cx="{a}" cy="{b}" r="3"/>' for a,b in xy)
        coverage.append(f'<g fill="{color}"><polyline points="{line}" stroke="{color}" fill="none"/>{marks}</g>')
    ticks = "".join(f'<text x="{positions[i]}" y="237" text-anchor="middle">{curve["lambda"].iloc[i]:g}</text>'
                    for i in (0, len(curve)//2, len(curve)-1))
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1040 275">
    <rect width="600" height="270" fill="white"/><text x="22" y="24">OOT average precision</text>
    <path d="M84 38V215H520" stroke="black" fill="none"/>
    <text x="18" y="50">{max(y):.4f}</text><text x="18" y="202">{min(y):.4f}</text>
    <text x="83" y="238">{min(x):.1f}</text><text x="475" y="238">{max(x):.1f}</text>
    <text x="220" y="257">Mean billed tokens / task</text>
    <polyline points="{points}" fill="none" stroke="teal"/><g fill="teal">{circles}</g>
    <circle cx="{px[-1]}" cy="{py[-1]}" r="7" fill="none" stroke="tomato"/>
    <text x="300" y="24" fill="teal">CUE</text><text x="365" y="24" fill="tomato">Naive RAG</text>
    <text x="612" y="24">Fraction of tasks</text><text x="768" y="24" fill="teal">Apply</text>
    <text x="835" y="24" fill="slategray">Abstain</text><text x="920" y="24" fill="tomato">Reject</text>
    <path d="M638 40V215H1000" fill="none" stroke="black"/>
    <text x="600" y="55">100%</text><text x="613" y="215">0%</text>
    {''.join(coverage)}{ticks}<text x="718" y="258">λ grid (AP per extra token)</text></svg>'''
    path.write_text(svg)
