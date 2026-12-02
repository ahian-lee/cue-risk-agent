"""CLI for independent GLM draws or same-prefix algorithm comparisons."""
from argparse import ArgumentParser
from dataclasses import asdict
from pathlib import Path
import json
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_curve

from .copilot_eval import GRID, PENALTY, experiment, paired_rewrites, parse_reply, preference
from .memory import UtilityGate, seed_bank, sweep_lambda_curve, plot_curve
from .metrics import Decision
from .risk_sandbox import (BASELINE, anchor_candidates, boundaries, calibration_scores, fit_validation, load_transactions,
                           pooled_scores, score_oot, select_anchor_plan, task_windows)
from .verifier import checked, measured_plan


def preference_library(path, pairs, *, side="chosen"):
    if side not in ("chosen", "rejected"):
        raise ValueError("unknown preference side")
    verified = {p["id"]: p for p in pairs}
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if len({r["task_id"] for r in rows}) != len(rows):
        raise ValueError("duplicate preference IDs")
    library = []
    for row in rows:
        p = verified[row["task_id"]]
        if row != preference(p):
            raise ValueError("preference does not match measured prefix and utility")
        if row["chosen_oot_pr_auc"] > row["rejected_oot_pr_auc"]:
            role = "base" if row[side] == p["base_text"] else "revised"
            library.append((p["task"], p["features"], measured_plan(p[role + "_plan"])))
    return library


class WindowFits:
    """Fit distinct plans once per task; validation selects plans before OOT scoring."""
    def __init__(self, block):
        self.block, self.fits, self.outcomes, self.ranks = block, {}, {}, {}

    def fit(self, plan):
        if plan not in self.fits:
            self.fits[plan] = fit_validation(plan, self.block)
        return self.fits[plan]

    def result(self, plan):
        if plan not in self.outcomes:
            self.outcomes[plan] = checked(score_oot(self.fit(plan)))
            self.ranks[plan] = pooled_scores(self.fit(plan))
        return self.outcomes[plan]

    def select(self, plans):
        return max(plans, key=lambda plan: self.fit(plan).val_ap)


def choose_width(dev, blocks, library):
    totals = {k: [] for k in (1, 3, 5)}
    for task, block in blocks.items():
        train = [x for x in library if x[0].startswith("dev-") and x[0] < task]
        if not train:
            continue
        cache = WindowFits(block)
        for p in dev[task]:
            draft = measured_plan(p["base_plan"])
            candidates = anchor_candidates(train, p["features"], 5)
            selected = {k: cache.select([draft, BASELINE, *candidates[:k]]) for k in totals}
            for k, plan in selected.items():
                totals[k].append(cache.result(plan).oot_pr_auc)
    if not all(totals.values()):
        raise ValueError("insufficient forward development folds for anchor selection")
    scores = {k: float(np.mean(v)) for k, v in totals.items()}
    return max(scores, key=scores.get), scores


def paired_effects(frame):
    """Exploratory paired contrasts. Draw tasks, retaining all runs in each draw."""
    task_means = frame.groupby(["task", "policy"])[["ap", "recall", "tokens"]].mean()
    rows = []
    for policy, reference in (("anchors","naive"), ("anchors","val_only"), ("anchors","rejected_anchors"), ("CUE","naive")):
        diff = task_means.xs(policy,level="policy") - task_means.xs(reference,level="policy")
        n = len(diff)
        weights = np.random.default_rng(71).multinomial(n, np.full(n,1/n), size=10000)
        lo, hi = np.quantile((weights @ diff)/n, [.025,.975], axis=0)
        for col, lower, upper in zip(diff, lo, hi):
            rows.append(dict(policy=policy, reference=reference, metric=col, tasks=n,
                             mean=diff[col].mean(), lower=lower, upper=upper))
    return pd.DataFrame(rows)


def compare(source, out, *, offline=False):
    out.mkdir(parents=True, exist_ok=True)
    if any((out / f).exists() for f in ("summary.csv", "decisions.jsonl", "lambda_pareto.csv")):
        raise FileExistsError("use a fresh comparison output directory")
    df = load_transactions()
    edges = [0, *boundaries(df, (.12, .40, .72)), len(df)]
    with TemporaryDirectory() as temp:
        bank = seed_bank(df.iloc[:edges[1]], Path(temp))
    pairs, blocks = {}, {}
    for phase, a, b in zip(("dev", "cal", "eval"), edges[1:], edges[2:]):
        blocks[phase] = {f"{phase}-{i:02}": v for i, v in enumerate(task_windows(df.iloc[a:b]))}
        pairs[phase] = {task: json.loads((source / f"{task}.json").read_text())["pairs"] for task in blocks[phase]}
    for phase, tasks in pairs.items():
        for task, rows in tasks.items():
            if len(rows) < 3 or len({p["run"] for p in rows}) != len(rows) or any(p["task"] != task for p in rows):
                raise ValueError(f"invalid paired replicates for {phase}/{task}")
    dev = sum(pairs["dev"].values(), [])
    cal = sum(pairs["cal"].values(), [])
    library = preference_library(source / "dpo_trajectories.jsonl", dev + cal)
    rejected = preference_library(source / "dpo_trajectories.jsonl", dev + cal, side="rejected")
    width, forward = choose_width(pairs["dev"], blocks["dev"], library)
    artifact = {"width": width, "library": [(task, facts, asdict(plan)) for task, facts, plan in library]}
    (out/"anchor_policy.json").write_text(json.dumps(artifact))
    predictions = calibration_scores(pairs["cal"], blocks["cal"])
    gates = {name: UtilityGate(dev, cal, split=split, predictions=pred)
             for name, split, pred in (("old_t", "ridge", None), ("gap_t", "gap", None),
                                       ("pooled_ridge", "ridge", predictions), ("CUE", "gap", predictions))}
    widths = {name: {str(k): {"tasks": int(n), "bounds": g.interval(
        next(p["features"] for p in cal if g.group(p["features"]) == k), PENALTY) if n else None}
        for k,n in g.support.items()} for name,g in gates.items()}
    (out/"calibration.json").write_text(json.dumps(dict(width=width, forward_ap=forward,
        anchors=len(library), bins=widths), indent=2))
    records, curves, ranked = [], [], {}
    for task, block in blocks["eval"].items():
        cache = WindowFits(block)
        rows = pairs["eval"][task]
        for p, (revised, extra, _) in zip(rows, paired_rewrites(source, out, bank, rows, offline=offline)):
            f = p["features"]
            draft, naive = measured_plan(p["base_plan"]), measured_plan(p["naive_plan"])
            if not np.allclose([cache.fit(BASELINE).val_ap, cache.fit(draft).val_ap], [f["val_ap"], f["draft_val"]]):
                raise ValueError("held-out validation context mismatch")
            choices = {"baseline": (BASELINE,0), "base": (draft,p["base_tokens"]),
                       "naive": (naive,p["base_tokens"]+p["naive_extra"]),
                       "always_verified": (revised,p["base_tokens"]+extra)}
            actions = {name: g.decide(f, PENALTY).value for name,g in gates.items()}
            actions["gap_sign"] = "apply" if f["val_ap"] > f["draft_val"] else "reject"
            for name, decision in actions.items():
                choices[name] = choices["always_verified" if decision == "apply" else "base"]
            control, selected, extra_fits = select_anchor_plan(library, width, f, draft, cache.fit)
            choices["val_only"] = (control, p["base_tokens"])
            choices["anchors"] = (selected, p["base_tokens"])
            _, reversed_choice, _ = select_anchor_plan(rejected, width, f, draft, cache.fit)
            choices["rejected_anchors"] = (reversed_choice, p["base_tokens"])
            for name, (plan, cost) in choices.items():
                r = cache.result(plan)
                records.append(dict(task=task, run=p["run"], prefix=p["id"], policy=name, tokens=cost,
                    gap=f["val_ap"]-f["draft_val"], decision=actions.get(name), plan=asdict(plan),
                    ap=r.oot_pr_auc, recall=r.oot_recall_at_1pct_fpr, utility=r.oot_pr_auc-cache.result(BASELINE).oot_pr_auc-PENALTY*cost,
                    extra_anchor_fits=len(extra_fits) if name=="anchors" else 0,
                    anchor_fit_ms=sum(cache.fit(c).elapsed_ms for c in extra_fits) if name=="anchors" else 0.))
                ranked.setdefault(name, []).append(cache.ranks[plan])
            curves.append(dict(p, revised_ap=cache.result(revised).oot_pr_auc, extra_tokens=extra))
    curve = sweep_lambda_curve(gates["CUE"], curves, GRID)
    frame = pd.DataFrame(records)
    stats = frame.groupby(["policy","run"])[["ap","recall","tokens","utility"]].mean()
    naive = stats.loc["naive"].mean()
    curve["dominates_naive"] = (curve.mean_tokens < naive.tokens) & (curve.oot_pr_auc >= naive.ap)
    curve.to_csv(out/"lambda_pareto.csv",index=False)
    plot_curve(curve,out/"lambda_pareto.svg",naive.tokens,naive.ap)
    paired_effects(frame).to_csv(out/"paired_effects.csv",index=False)
    stats.to_csv(out/"runs.csv")
    stats.groupby("policy").agg(["mean","std"]).to_csv(out/"summary.csv")
    frame.to_json(out/"decisions.jsonl",orient="records",lines=True,double_precision=15)
    pooled = []
    for name, samples in ranked.items():
        y, rank = (np.concatenate(v) for v in zip(*samples))
        fpr, tpr, _ = roc_curve(y,rank)
        pooled.append(dict(policy=name,pooled_ap=average_precision_score(y,rank),pooled_recall=max(tpr[fpr<=.01])))
    pd.DataFrame(pooled).to_csv(out/"pooled.csv",index=False)
    print(stats.groupby("policy").mean().to_string())


def replay_anchors(source, artifact, out):
    """Run local selection on saved drafts without loading credentials or revision plans."""
    policy = json.loads(artifact.read_text())
    library = [(task, f, measured_plan(spec)) for task, f, spec in policy["library"]]
    out.mkdir(parents=True, exist_ok=True)
    frame = load_transactions()
    start = boundaries(frame, [.72])[0]
    with (out/"local_anchors.jsonl").open("x") as stream:
        for i, block in enumerate(task_windows(frame.iloc[start:])):
            task = f"eval-{i:02}"
            cache = WindowFits(block)
            receipts = sorted(source.glob(f"{task}-*-draft.json"))
            if not receipts:
                raise ValueError(f"missing drafts for {task}")
            for path in receipts:
                receipt = json.loads(path.read_text())
                draft, _ = parse_reply(receipt["text"])
                train = block.frame.iloc[:block.train_end]
                facts = dict(rows=len(train), prevalence=train.Class.mean(), val_ap=cache.fit(BASELINE).val_ap,
                             draft_val=cache.fit(draft).val_ap, leaves=draft.leaves, min_child=draft.min_child_samples)
                _, selected, _ = select_anchor_plan(library, policy["width"], facts, draft, cache.fit)
                r = cache.result(selected)
                row = dict(prefix=path.stem.removesuffix("-draft"), plan=asdict(selected), ap=r.oot_pr_auc,
                           recall=r.oot_recall_at_1pct_fpr, tokens=receipt["usage"]["total_tokens"], revision_tokens=0)
                stream.write(json.dumps(row)+"\n")


def verify_repro():
    """Rebuild historical paired inputs and policy tables from provider receipts."""
    from shutil import copyfile
    if not Path("data/creditcard.csv").is_file():
        raise FileNotFoundError("offline replay requires cached data/creditcard.csv")
    source = Path("outputs/round2_run")
    archive = Path("outputs/round3_control")
    with TemporaryDirectory() as temp:
        base, comparison = Path(temp)/"base", Path(temp)/"comparison"
        base.mkdir()
        comparison.mkdir()
        for pattern in ("*-draft.json", "*-development.json", "*-naive.json", "*-cue.json", "*-counterfactual.json"):
            for receipt in source.glob(pattern):
                copyfile(receipt, base/receipt.name)
        for receipt in archive.glob("*-verified.json"):
            copyfile(receipt, comparison/receipt.name)
        experiment(3, base/"dpo_trajectories.jsonl", base/"lambda_pareto.csv", legacy_gate=True, offline=True)
        compare(base, comparison, offline=True)
        checks = [(base/"dpo_trajectories.jsonl", Path("outputs/dpo_trajectories.jsonl"))]
        checks.extend((comparison/name, archive/name) for name in
                      ("summary.csv", "runs.csv", "pooled.csv", "lambda_pareto.csv", "paired_effects.csv"))
        live = Path(temp)/"live"
        live.mkdir()
        for pattern in ("*-draft.json","*-development.json","*-naive.json","*-cue.json","*-counterfactual.json"):
            for receipt in Path("outputs/round3_live").glob(pattern):
                copyfile(receipt, live/receipt.name)
        experiment(3, live/"dpo_trajectories.jsonl", live/"lambda_pareto.csv", offline=True)
        checks.extend((live/name, Path("outputs")/name) for name in
                      ("runs.csv", "summary.csv", "lambda_pareto.csv", "dpo_trajectories.jsonl"))
        for rebuilt, saved in checks:
            if rebuilt.read_bytes() != saved.read_bytes():
                raise ValueError(f"offline mismatch: {saved}")
            print(f"byte-identical {saved}")
    print("Verified historical exploratory outputs. Final holdout not evaluated.")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--export-dpo", type=Path, default=Path("outputs/dpo_trajectories.jsonl"))
    parser.add_argument("--curve-out", type=Path, default=Path("outputs/lambda_pareto.csv"))
    parser.add_argument("--legacy-gate", action="store_true", help="use the round-two ridge/t gate in a fresh run")
    parser.add_argument("--paired-source", type=Path, help="compare pooled gates and DPO anchors on an existing paired run")
    parser.add_argument("--output-dir", type=Path, help="fresh comparison directory, may contain matching GLM receipts")
    parser.add_argument("--anchor-policy", type=Path, help="local-only replay of an exported preference policy")
    parser.add_argument("--verify-repro", action="store_true", help="offline byte comparison of the archived exploration")
    args = parser.parse_args()
    if args.verify_repro:
        from .release import DEFAULT_OUT, verify_final
        if (DEFAULT_OUT/"blind_opened.json").exists():
            verify_final(Path("outputs/ledger_dev1"), DEFAULT_OUT)
            from .drift_report import verify_publication
            verify_publication()
            return
        return verify_repro()
    if args.anchor_policy and not args.paired_source:
        parser.error("--anchor-policy needs a source of existing drafts")
    if args.paired_source:
        if not args.output_dir:
            parser.error("--paired-source requires --output-dir")
        if args.anchor_policy:
            replay_anchors(args.paired_source, args.anchor_policy, args.output_dir)
        else:
            compare(args.paired_source, args.output_dir)
    else:
        experiment(args.runs, args.export_dpo, args.curve_out, legacy_gate=args.legacy_gate)


if __name__ == "__main__":
    main()
