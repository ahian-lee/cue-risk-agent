"""Compare saved zero-shot trade scores on identical rows against two V6 models."""
import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss

from cue_agent.fast import FIELDS, FastHead, TradeHistory
from cue_agent.market import fit_booster, history_features, local_specs, micro_features, trade_cases
from cue_agent.online import outcomes, threshold


def summary(frame, score):
    cal = frame.split.eq("cal").to_numpy()
    y = frame.label.to_numpy()
    cut = threshold(y[cal], score[cal])
    held = ~cal
    result = outcomes(y[held], score[held], score[held] > cut)
    return dict(n=int(held.sum()), positives=int(y[held].sum()), mean_score=float(score[held].mean()), **result,
                brier=brier_score_loss(y[held], score[held]), threshold=cut)


def measure_local(reference, rows, scorer):
    predictions, timings = [], []
    for row in rows:
        start = perf_counter_ns()
        value = scorer(row)
        timings.append((perf_counter_ns() - start) / 1e6)
        predictions.append(value)
    times = np.array(timings)[reference.split.eq("eval")]
    return dict(**summary(reference, np.array(predictions)),
                p50_ms=np.median(times), p99_ms=np.quantile(times, .99))


def compare(development, policy, runs):
    reference = None
    result = {}
    for directory in runs:
        df = pd.read_json(directory / "predictions.jsonl", lines=True, precise_float=True)
        ids = df[["row", "split", "label"]]
        if reference is None:
            reference = ids
        elif not ids.equals(reference):
            raise ValueError(f"mismatched rows: {directory}")
        recorded = json.loads((directory / "metrics.json").read_text())
        report = summary(df, df.score.to_numpy())
        if not np.isclose(report["ap"], recorded["ap"]) or report["tp"] != recorded["tp"]:
            raise ValueError(f"inconsistent scores: {directory}")
        result[df.model.unique().item()] = dict(
            **report, p50_ms=recorded["p50_ms"], p99_ms=recorded["p99_ms"])

    df = pd.read_csv(development)
    ids = reference.row.to_numpy()
    if not np.array_equal(df.wash.iloc[ids], reference.label):
        raise ValueError("development rows disagree with receipts")
    head, _ = FastHead.load(policy)
    history = TradeHistory()
    trades = df[list(FIELDS)].itertuples(index=False, name=None)
    nine = np.stack([history.observe(*row) for row in trades])
    result["V6 MLP"] = measure_local(reference, nine[ids], head.score)
    rich = micro_features(df, history_features(df))
    train_end = trade_cases(df)[1]
    ensemble = [(rich.columns.get_indexer(cols), fit_booster(rich[cols].iloc[:train_end],
                 df.wash.iloc[:train_end], *spec)) for cols, *spec in local_specs(rich)]

    def score(row):
        return np.mean([booster.predict(row[None, cols], num_threads=1)[0] for cols, booster in ensemble])

    result["V6 LightGBM"] = measure_local(reference, rich.to_numpy()[ids], score)
    return pd.DataFrame.from_dict(result, orient="index").rename_axis("model")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--development", type=Path, default=Path("data/gox_v5_history_dev.csv"))
    parser.add_argument("--policy", type=Path, default=Path("outputs/v6_fast_bench_1/fast_policy.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    metrics = compare(args.development, args.policy, args.runs)
    metrics.to_csv(args.output)
    print(metrics.to_string())
