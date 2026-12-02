"""Shared GLM drafts, audited refinements and causal policy cost accounting."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import json
import os
from pathlib import Path
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pandas as pd

from .memory import seed_bank, UtilityGate, gate_inputs, plot_curve, retrieve, sweep_lambda_curve
from .metrics import Decision
from .risk_sandbox import (BASELINE, OPS, Plan, boundaries, calibration_scores, evaluate_feature_plan, fit_validation,
                           load_transactions, score_oot, task_windows)
from .verifier import checked, validate_plan

PENALTY = .00001
GRID = (0., .000001, .000005, PENALTY, .000025, .00005, .0001, .00025, .0005, .001, .005)
ARMS = ("1_Deterministic_Baseline", "2_Base_Agent", "3_Naive_RAG_Agent", "4_CUE_Agent")
SCHEMA = (f"Design a LightGBM fraud classifier to maximize future average precision. Raw inputs: V1..V28, Amount. "
          f"Return only JSON: ops (distinct subset of {json.dumps(list(OPS))}), leaves (integer 2..63), "
          "min_child_samples (integer 5..300), trees (integer 10..150), balanced (boolean; true uses "
          "sqrt(negative/positive) training weight). vel counts earlier arrivals; amt_ratio divides amount by "
          "past mean; hour_cyc encodes time of day; v14_amt multiplies V14 by log1p(amount); "
          "top_v_norm measures anomaly magnitude. No markdown.")


def configuration():
    local = {}
    if Path(".env").exists():
        for line in Path(".env").read_text().splitlines():
            if line.strip() and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                local[k.strip()] = v.strip().strip('"').strip("'")
    return {k: local[k] if k in local else os.environ[k]
            for k in ("OPENAI_BASE_URL", "OPENAI_API_KEY", "CUE_MODEL")}


def propose(cfg, prompt, receipt, *, parser=None):
    if receipt.exists():
        result = json.loads(receipt.read_text())
        if result["prompt"] != prompt or result["requested_model"] != cfg["CUE_MODEL"]:
            raise ValueError("cached request differs from this experiment")
    else:
        if cfg.get("offline"):
            raise FileNotFoundError(f"offline receipt missing: {receipt.name}")
        body = {"model": cfg["CUE_MODEL"], "temperature": .7, "max_tokens": 16384, "reasoning_effort": "low",
                "messages": [{"role": "user", "content": prompt}]}
        req = Request(cfg["OPENAI_BASE_URL"].rstrip("/") + "/chat/completions", json.dumps(body).encode(),
                      {"Content-Type": "application/json", "Authorization": "Bearer " + cfg["OPENAI_API_KEY"]})
        for attempt in range(3):
            try:
                with urlopen(req, timeout=600) as response:
                    data = json.load(response)
                break
            except HTTPError as exc:
                if exc.code not in (429, 502, 503, 504) or attempt == 2:
                    raise
                print(f"HTTP {exc.code} for {receipt.stem}; retry {attempt + 1}", flush=True)
            except (TimeoutError, ConnectionError, URLError) as exc:
                if attempt == 2:
                    raise
                print(f"{type(exc).__name__} for {receipt.stem}; retry {attempt + 1}, usage unknown", flush=True)
            sleep(5 * (attempt + 1))
        choice = data["choices"][0]
        result = {"request_id": data["id"], "requested_model": body["model"], "model": data["model"],
                  "usage": data["usage"], "text": choice["message"]["content"], "prompt": prompt,
                  "finish_reason": choice["finish_reason"], "max_tokens": body["max_tokens"], "reasoning_effort": body["reasoning_effort"]}
        tmp = receipt.with_suffix(".part")
        tmp.write_text(json.dumps(result))
        tmp.replace(receipt)
    if result["finish_reason"] != "stop":
        raise ValueError(f'incomplete model response: {result["finish_reason"]}')
    plan, text = (parser or parse_reply)(result["text"])
    tokens = result["usage"]["total_tokens"]
    if type(tokens) is not int or tokens <= 0:
        raise ValueError("missing real provider usage")
    return plan, tokens, text


def parse_reply(text):
    text = text.strip()
    if text.startswith("```") and text.endswith("```"):
        text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    obj = json.loads(text)
    if set(obj) != {"ops", "trees", "leaves", "min_child_samples", "balanced"} or len(set(obj["ops"])) != len(obj["ops"]):
        raise ValueError("invalid GLM plan schema")
    plan = Plan(tuple(OPS[name] for name in obj["ops"]), obj["leaves"], obj["trees"], obj["min_child_samples"], obj["balanced"])
    validate_plan(plan)
    return plan, text


def preference(pair, eta=.001):
    delta = pair["delta"] - PENALTY * pair["extra_tokens"]
    if abs(delta) < eta or pair["base_plan"] == pair["revised_plan"]:
        return None
    better, worse = ("revised", "base") if delta > 0 else ("base", "revised")
    return {"task_id": pair["id"], "prompt": pair["prompt"], "chosen": pair[better + "_text"],
            "rejected": pair[worse + "_text"], "chosen_oot_pr_auc": pair[better + "_ap"],
            "rejected_oot_pr_auc": pair[worse + "_ap"], "net_utility_margin": abs(delta),
            "token_cost_diff": pair["extra_tokens"] * (1 if delta > 0 else -1)}


def run_block(task, bundle, runs, cfg, out, bank, gate):
    initial = fit_validation(BASELINE, bundle)
    train = bundle.frame.iloc[:bundle.train_end]
    context = {"rows": len(train), "prevalence": train.Class.mean(), "val_ap": initial.val_ap,
               "missing": train.drop(columns="Class").isna().to_numpy().mean()}
    prompt = SCHEMA + "\nTraining facts and default model validation AP: " + json.dumps(context)
    def draft_call(run):
        return propose(cfg, prompt, out / f"{task}-{run}-draft.json")
    fits = {BASELINE: initial}
    with ThreadPoolExecutor(max_workers=3) as pool:
        drafts = list(pool.map(draft_call, range(runs)))
        for plan, _, _ in drafts:
            if plan not in fits:
                fits[plan] = fit_validation(plan, bundle)

        def branch(run):
            plan, _, raw = drafts[run]
            visible = dict(context, draft_val=fits[plan].val_ap)
            common = prompt + f"\nDraft {raw}\nObserved draft validation AP {visible['draft_val']}. Return final plan."
            card = retrieve(visible, plan, bank, verified=True)
            inputs = gate_inputs(visible, plan, card)
            decision = gate.decide(inputs, PENALTY) if gate else None
            def rewrite(memory, role):
                request = common + "\nHistorical experiment: " + memory.text + "\nAdapt the evidence to this task."
                return propose(cfg, request, out / f"{task}-{run}-{role}.json")
            naive_card = retrieve(visible, plan, bank) if gate else None
            naive = rewrite(naive_card, "naive") if gate else None
            if not gate:
                role = "development"
            elif decision == Decision.APPLY:
                role = "cue"
            elif any(gate.decide(inputs, price) == Decision.APPLY for price in GRID):
                role = "counterfactual"
            else:
                role = None
            revised = rewrite(card, role) if role else None
            return common, card, inputs, decision, naive_card, naive, role, revised

        branches = list(pool.map(branch, range(runs)))
    records = {plan: checked(score_oot(fit)) for plan, fit in fits.items()}
    def measure(plan):
        if plan not in records:
            records[plan] = checked(evaluate_feature_plan(plan, bundle))
        return records[plan]

    baseline = records[BASELINE]
    pairs, arms = [], []
    for run, (draft, tokens, raw) in enumerate(drafts):
        common, card, inputs, decision, naive_card, naive, role, revised = branches[run]
        first = records[draft]
        pair = dict(id=f"{task}-{run}", task=task, run=run, memory=card.description, features=inputs,
                    prompt=common, base_text=raw, base_plan=asdict(draft), base_tokens=tokens,
                    base_ap=first.oot_pr_auc, revised_ap=None, extra_tokens=None, revision_role=role)
        if revised:
            plan, extra, text = revised
            second = measure(plan)
            pair.update(revised_text=text, revised_plan=asdict(plan), extra_tokens=extra,
                        revised_ap=second.oot_pr_auc, delta=second.oot_pr_auc-first.oot_pr_auc)
        pairs.append(pair)
        if gate:
            naive_rec = measure(naive[0])
            pair.update(naive_memory=naive_card.description, naive_audit=naive_card.status,
                        naive_plan=asdict(naive[0]), naive_extra=naive[1], decision=decision.value,
                        utility_bounds=gate.interval(inputs, PENALTY))
            applied = decision == Decision.APPLY
            scores = [(baseline, 0), (first, tokens), (naive_rec, tokens+naive[1]),
                      (second, tokens+extra) if applied else (first, tokens)]
            for arm, (record, cost) in zip(ARMS, scores):
                arms.append(dict(task=task, run=run, arm=arm, draft_id=pair["id"], plan=asdict(record.plan),
                                 oot_pr_auc=record.oot_pr_auc, recall=record.oot_recall_at_1pct_fpr,
                                 tokens=cost, utility=record.oot_pr_auc-baseline.oot_pr_auc-PENALTY*cost))
    evidence = {"counts": [len(bundle.frame.iloc[s]) for s in bundle.sections],
                "cases": [int(bundle.frame.Class.iloc[s].sum()) for s in bundle.sections],
                "records": [asdict(v) for v in records.values()], "pairs": pairs, "arms": arms}
    with (out / f"{task}.json").open("x") as stream:
        json.dump(evidence, stream)
    print(task, "drafts", len(pairs), "backtests", len(records), flush=True)
    return pairs, arms


def experiment(runs, export_dpo, curve_out, *, legacy_gate=False, offline=False):
    if runs < 3:
        raise ValueError("at least three independent draws required")
    out = curve_out.parent
    out.mkdir(parents=True, exist_ok=True)
    export_dpo.parent.mkdir(parents=True, exist_ok=True)
    files = (curve_out, curve_out.with_suffix(".svg"), export_dpo, out / "runs.csv", out / "summary.csv", out / "history.json")
    if len(set(files)) != len(files) or any(p.exists() for p in files):
        raise FileExistsError("use a new output directory for a new evaluation")
    df = load_transactions()
    edges = [0, *boundaries(df, (.12, .40, .72)), len(df)]
    print("transactions", len(df), "phase boundaries", edges, flush=True)
    bank = seed_bank(df.iloc[:edges[1]], out)
    cfg = {"CUE_MODEL": "glm-5.3-flash", "offline": True} if offline else configuration()
    stages = {"dev": [], "cal": [], "eval": []}
    live, gate = [], None
    for phase, a, b in zip(stages, edges[1:], edges[2:]):
        if phase == "eval":
            cal_blocks = {f"cal-{i:02}": block for i, block in enumerate(task_windows(df.iloc[edges[2]:edges[3]]))}
            by_task = {key: [p for p in stages["cal"] if p["task"] == key] for key in cal_blocks}
            pred = None if legacy_gate else calibration_scores(by_task, cal_blocks)
            gate = UtilityGate(stages["dev"], stages["cal"], split="ridge" if legacy_gate else "gap", predictions=pred)
            print("calibration split", gate.split, "task support", gate.support, flush=True)
        for i, block in enumerate(task_windows(df.iloc[a:b])):
            pairs, arms = run_block(f"{phase}-{i:02}", block, runs, cfg, out, bank, gate)
            stages[phase].extend(pairs)
            live.extend(arms)
    dev, cal, heldout = stages.values()
    curve = sweep_lambda_curve(gate, heldout, GRID)
    frame = pd.DataFrame(live)
    naive = frame[frame.arm == ARMS[2]].mean(numeric_only=True)
    curve["dominates_naive"] = (curve.mean_tokens < naive.tokens) & (curve.oot_pr_auc >= naive.oot_pr_auc)
    preferences = [p for pair in dev + cal if (p := preference(pair)) is not None]
    with export_dpo.open("x") as stream:
        for row in preferences:
            stream.write(json.dumps(row) + "\n")
    curve.to_csv(curve_out, index=False)
    plot_curve(curve, curve_out.with_suffix(".svg"), naive.tokens, naive.oot_pr_auc)
    by_run = frame.groupby(["arm", "run"])[["oot_pr_auc", "recall", "tokens", "utility"]].mean()
    by_run.to_csv(out / "runs.csv")
    summary = by_run.groupby("arm").agg(["mean", "std"])
    summary.to_csv(out / "summary.csv")
    print(summary.to_string(), curve.to_string(index=False), f"DPO {len(preferences)}", sep="\n")


def paired_rewrites(source, out, bank, pairs, *, offline=False):
    """Complete the measured verified-card branch even if only an ablation uses it."""
    import shutil
    by_name = {m.description: m for m in bank if m.status == "VERIFIED"}
    cfg = {"CUE_MODEL": "glm-5.3-flash", "offline": True} if offline else configuration()

    def rewrite(p):
        text = by_name[p["memory"]].text
        prompt = p["prompt"] + "\nHistorical experiment: " + text + "\nAdapt the evidence to this task."
        dest = out / (p["id"] + "-verified.json")
        naive = source / (p["id"] + "-naive.json")
        if not dest.exists() and json.loads(naive.read_text())["prompt"] == prompt:
            shutil.copyfile(naive, dest)
        return propose(cfg, prompt, dest)

    with ThreadPoolExecutor(max_workers=3) as pool:
        return list(pool.map(rewrite, pairs))
