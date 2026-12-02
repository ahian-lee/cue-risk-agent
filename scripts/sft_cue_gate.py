"""Fit and replay an agent-level SFT router on measured same-draft verified rewrites."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.stats import t
from sklearn.metrics import average_precision_score

from cue_agent.copilot_eval import PENALTY

INSTRUCTION = (
    "You route a fraud-modeling agent after it has proposed a LightGBM plan. "
    "A = ask the remote copilot to revise the draft using this verified experience. "
    "B = keep the draft. Choose A only if the expected increase in future average precision "
    f"outweighs the extra revision cost of {PENALTY} AP per remote token. "
    "History gains describe an earlier task. Current validation AP is available before routing. "
    "Answer with one token A or B."
)


def read_pairs(source, phase):
    return [r for p in sorted(source.glob(f"{phase}-??.json")) for r in json.loads(p.read_text())["pairs"]]


def prompt(pair, bank):
    card = bank[pair["memory"]]
    if card["status"] != "VERIFIED":
        raise ValueError("expected a verified experience")
    visible = ("rows", "prevalence", "val_ap", "missing", "draft_val", "overlap", "leaves",
               "trees", "min_child", "balanced", "history_gain", "memory_chars")
    facts = {name: pair["features"][name] for name in visible}
    observation = dict(draft=json.loads(pair["base_text"]), validation=facts,
                       baseline_minus_draft=facts["val_ap"] - facts["draft_val"],
                       experience={k: card[k] for k in ("description", "plan", "validation_gain", "oot_gain")})
    return [{"role": "system", "content": INSTRUCTION},
            {"role": "user", "content": json.dumps(observation, separators=(",", ":"))}]


def gain(pair):
    return pair["revised_ap"] - pair["base_ap"] - PENALTY * pair["extra_tokens"]


def export(args, bank):
    args.output.mkdir(parents=True, exist_ok=False)
    for phase, split in (("dev", "train"), ("cal", "val")):
        with (args.output / f"{split}.jsonl").open("x") as f:
            for pair in read_pairs(args.source, phase):
                item = dict(prompt=prompt(pair, bank), completion=[
                    {"role": "assistant", "content": "A" if gain(pair) > 0 else "B"}])
                f.write(json.dumps(item) + "\n")


def bounds(scores, calibration, gains, tasks):
    cut = float(np.median(scores))
    frame = pd.DataFrame(dict(high=np.asarray(calibration) > cut, gain=gains, task=tasks))
    intervals = {}
    for high in (False, True):
        group = frame.loc[frame.high == high].groupby("task").gain.mean()
        # The three draws from a window share its downstream transaction labels.
        if len(group) < 4:
            intervals[high] = None
        else:
            margin = t.ppf(.95, len(group) - 1) * group.sem()
            intervals[high] = (float(group.mean() - margin), float(group.mean() + margin))
    return cut, intervals


def action(score, cut, intervals):
    interval = intervals[score > cut]
    if interval is None:
        return "abstain"
    if interval[0] > 0:
        return "apply"
    return "reject" if interval[1] < 0 else "abstain"


def evaluate(args, bank):
    import torch
    from peft import PeftModel, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from evaluate_trade_sft import score_messages
    args.output.mkdir(parents=True, exist_ok=False)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    labels = [tokenizer.encode(c, add_special_tokens=False) for c in "AB"]
    if any(len(v) != 1 for v in labels):
        raise ValueError("expected single-token choices")
    label_ids = [v[0] for v in labels]
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
    base = AutoModelForCausalLM.from_pretrained(args.model, quantization_config=quant, device_map={"": 0})
    base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=False)
    model = PeftModel.from_pretrained(base, args.adapter).eval()
    estimates, calibration = {}, {}
    rows = []
    for phase in ("dev", "cal", "eval"):
        pairs = read_pairs(args.source, phase)
        for i, p in enumerate(pairs):
            row = dict(phase=phase, task=p["task"], prefix=p["id"], run=p["run"])
            messages = prompt(p, bank)
            for k in (("base", "sft") if i % 2 == 0 else ("sft", "base")):
                with model.disable_adapter() if k == "base" else nullcontext():
                    start = perf_counter()
                    row[k] = score_messages(model, tokenizer, label_ids, messages, "fp32-ab")
                    row[k + "_ms"] = (perf_counter() - start) * 1000
            rows.append(row)
        frame = pd.DataFrame(rows)
        if phase == "cal":
            for k in ("base", "sft"):
                calibration[k] = bounds(frame[frame.phase == "dev"][k], frame[frame.phase == "cal"][k],
                                        [gain(p) for p in pairs], [p["task"] for p in pairs])
        if phase == "eval":
            for r in rows[-len(pairs):]:
                estimates[r["prefix"]] = {k: action(r[k], *calibration[k]) for k in calibration}
    frame.to_json(args.output / "scores.jsonl", orient="records", lines=True, double_precision=15)
    (args.output / "calibration.json").write_text(json.dumps(calibration, indent=2))
    # Join action outcomes only after all decisions have been made.
    records = pd.read_json(args.archived / "decisions.jsonl", lines=True, precise_float=True)
    details = []
    for prefix, arms in records.groupby("prefix"):
        arms = arms.set_index("policy")
        skip, call = arms.loc["base"], arms.loc["always_verified"]
        effect = call.ap - skip.ap - PENALTY * (call.tokens - skip.tokens)
        choices = dict(keep="reject", always="apply", cue=arms.loc["CUE", "decision"], **estimates[prefix])
        scores = frame.loc[frame.prefix == prefix].iloc[0]
        for k in ("base", "sft"):
            choices[k + "_raw"] = "apply" if scores[k] > .5 else "reject"
        for k, choice in choices.items():
            chosen = call if choice == "apply" else skip
            if k == "cue" and not np.isclose(arms.loc["CUE", "utility"], chosen.utility):
                raise ValueError("original CUE replay disagrees with the archived utility")
            details.append(dict(policy=k, prefix=prefix, task=skip.task, run=int(skip.run), decision=choice,
                                ap=chosen.ap, recall=chosen.recall, extra_tokens=chosen.tokens - skip.tokens,
                                net_gain=effect if choice == "apply" else 0., worthwhile=effect > 0))
    table = pd.DataFrame(details)
    table.to_csv(args.output / "decisions.csv", index=False)
    summary = table.groupby("policy")[["ap", "recall", "net_gain", "extra_tokens"]].mean()
    for decision in ("apply", "reject", "abstain"):
        summary[decision] = table.decision.eq(decision).groupby(table.policy).sum()
    summary.to_csv(args.output / "summary.csv")
    held = frame[frame.phase == "eval"].set_index("prefix")
    worth = table[table.policy == "keep"].set_index("prefix").worthwhile.reindex(held.index)
    diag = {k: {"route_average_precision": average_precision_score(worth, held[k]),
                "p50_ms": held[k + "_ms"].median()} for k in ("base", "sft")}
    (args.output / "diagnostics.json").write_text(json.dumps(diag, indent=2))
    print(summary.to_string(), diag, sep="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["data", "evaluate"])
    parser.add_argument("--source", type=Path, default=Path("outputs/round3_live"))
    parser.add_argument("--archived", type=Path, default=Path("outputs/round3"))
    parser.add_argument("--model", default="data/qwen3-4b-hf")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    bank = {c["description"]: c for c in json.loads((args.source / "history.json").read_text())["memories"]}
    (export if args.mode == "data" else evaluate)(args, bank)
