"""Causal mechanics use fixtures. Opt-in cached-data check exercises the real estimator."""
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cue_agent.copilot_eval import preference
from cue_agent.memory import UtilityGate, sweep_lambda_curve
from cue_agent.metrics import Decision
from cue_agent.risk_sandbox import BASELINE, COLUMNS, OPS, evaluate_feature_plan, features, load_transactions, split_bundle
from cue_agent.verifier import Operator, Plan, audit_plan_and_outcome


@pytest.mark.parametrize("kind", OPS)
@pytest.mark.parametrize("future", [1, 300, .5])
def test_future_endpoint_rejected_before_training(kind, future):
    plan = Plan((Operator(kind, 100, future),))
    assert audit_plan_and_outcome(plan, None) == "LEAKED"
    with pytest.raises(ValueError, match="LEAKED"):
        features(pd.DataFrame(), plan)


def test_history_excludes_future_and_same_second():
    frame = pd.DataFrame(1., index=range(6), columns=COLUMNS)
    frame["Time"] = [0, 1, 1, 2, 3, 5]
    frame["Amount"] = [2., 5., 10., 8., 2., 10.]
    plan = Plan((Operator("deviation", 2), Operator("volume", 2), Operator("volume", 2, -1)))
    result = features(frame, plan)
    assert result["volume_1"].tolist() == [0, 1, 1, 3, 3, 1]
    assert result["volume_2"].tolist() == [0, 0, 0, 1, 3, 2]
    assert result["deviation_0"].iloc[2] == 8
    assert np.isnan(result["deviation_0"].iloc[0])
    changed = frame.copy()
    changed.loc[4:, "Amount"] = 10000.
    pd.testing.assert_frame_equal(result.iloc[:4], features(changed, plan).iloc[:4])
    assert "Class" not in result


def test_real_cached_backtest():
    if not Path("data/creditcard.csv").exists():
        pytest.skip("requires cached public dataset")
    frame = load_transactions().iloc[:32000]
    b = split_bundle(frame)
    assert frame.Time.iloc[b.train_end-1] < frame.Time.iloc[b.train_end]
    assert frame.Time.iloc[b.val_end-1] < frame.Time.iloc[b.val_end]
    r = evaluate_feature_plan(BASELINE, b)
    assert r.engine == "lightgbm.LGBMClassifier" and r.iterations > 0 and r.elapsed_ms > 0
    assert audit_plan_and_outcome(BASELINE, r) == "VERIFIED"
    assert audit_plan_and_outcome(BASELINE, replace(r, periods=(r.periods[0],)*3)) == "LEAKED"
    assert audit_plan_and_outcome(BASELINE, replace(r, oot_pr_auc=None)) == "UNKNOWN"


def gate_rows(stage):
    return [dict(task=f"{stage}-{i}", features={"val_ap": x}, delta=.2 if x else -.1,
                 extra_tokens=100) for i in range(6) for x in (0., 1.)]


def test_calibration_decisions_and_cost_curve():
    dev, cal = gate_rows("fit"), gate_rows("cal")
    with pytest.raises(ValueError, match="overlap"):
        UtilityGate(dev, dev)
    gate = UtilityGate(dev, cal)
    assert gate.decide({"val_ap": 1.}, 0) == Decision.APPLY
    assert gate.decide({"val_ap": 0.}, 0) == Decision.REJECT
    assert gate.decide({"val_ap": float("nan")}, 0) == Decision.ABSTAIN
    samples = [dict(p, id=str(i), memory="m", run=0, base_ap=.5, revised_ap=.5+p["delta"],
                    base_tokens=80) for i, p in enumerate(gate_rows("eval"))]
    curve = sweep_lambda_curve(gate, samples, [0., .001, .0021, .01])
    assert curve.apply_coverage.is_monotonic_decreasing and curve.mean_tokens.is_monotonic_decreasing
    assert curve.mean_tokens.tolist() == [130, 130, 80, 80]


def test_preference_schema_and_cost_reversal(tmp_path):
    p = dict(delta=.002, extra_tokens=500, id="dev-1-0", prompt="one prefix",
             base_plan={"trees":20}, revised_plan={"trees":30}, base_text='{"trees":20}',
             revised_text='{"trees":30}', base_ap=.5, revised_ap=.502)
    path = tmp_path / "pairs.jsonl"
    path.write_text(json.dumps(preference(p)) + "\n")
    row = json.loads(path.read_text())
    assert row["chosen"] == p["base_text"] and row["rejected"] == p["revised_text"]
    assert row["net_utility_margin"] == pytest.approx(.003)
    assert row["chosen_oot_pr_auc"] < row["rejected_oot_pr_auc"]
    assert row["token_cost_diff"] == -500 and row["prompt"] == p["prompt"]
    assert preference(dict(p, revised_plan=p["base_plan"])) is None


def test_unsorted_timestamps_fail_closed():
    frame = pd.DataFrame(1., index=range(4), columns=COLUMNS)
    frame["Time"] = [0, 2, 1, 3]
    with pytest.raises(ValueError, match="ordered"):
        features(frame, BASELINE)
    with pytest.raises(ValueError, match="ordered"):
        split_bundle(frame)


def test_default_matrix_and_new_operators():
    frame = pd.DataFrame(1., index=range(6), columns=COLUMNS)
    frame["Time"] = [0, 1, 1, 2, 3, 5]
    frame["Amount"] = [2., 4., 6., 8., 10., 12.]
    assert list(features(frame, BASELINE)) == COLUMNS[1:-1]
    x = features(frame, Plan(tuple(OPS.values())))
    assert "Time" not in x and "Class" not in x
    assert x["amt_ratio_3"].iloc[2] == 3.
    assert len(x.columns) == 29 + 8
    pd.testing.assert_frame_equal(x.iloc[:3], features(frame.iloc[:3], Plan(tuple(OPS.values()))))


def test_sparse_calibration_pools_or_abstains():
    dev = gate_rows("fit")
    cal = [r for r in gate_rows("cal") if r["features"]["val_ap"] == 1.]
    gate = UtilityGate(dev, cal)
    assert gate.support == {0: 6}
    assert UtilityGate(dev, cal[:3]).decide({"val_ap": 1.}, 0) == Decision.ABSTAIN


def test_all_stages_disjoint_at_timestamp_ties():
    from cue_agent.risk_sandbox import boundaries, task_windows
    if not Path("data/creditcard.csv").exists():
        pytest.skip("requires cached public dataset")
    df = load_transactions()
    edges = [0, *boundaries(df, (.12, .40, .72)), len(df)]
    previous = df.Time.iloc[edges[1]-1]
    for a, b in zip(edges[1:], edges[2:]):
        windows = list(task_windows(df.iloc[a:b]))
        assert len(windows) >= 8
        for block in windows:
            for section in block.sections:
                segment = block.frame.iloc[section]
                assert segment.Time.min() > previous and segment.Class.nunique() == 2
                previous = segment.Time.max()


def test_shared_draft_billing_and_routing(monkeypatch, tmp_path):
    from cue_agent import copilot_eval as ev
    from cue_agent.memory import Experience
    if not Path("data/creditcard.csv").exists():
        pytest.skip("requires cached public dataset")
    block = split_bundle(load_transactions().iloc[:32000])
    record = evaluate_feature_plan(BASELINE, block)
    train = block.frame.iloc[:block.train_end]
    card = Experience("raw", BASELINE, record, 0., 0., train.Class.mean(), len(train))
    ids = []

    def observed(cfg, prompt, path):
        ids.append(path.stem)
        return BASELINE, 20 if path.stem.endswith("draft") else 30, "{}"

    class Decisions:
        def decide(self, features, price):
            return Decision.APPLY if price == 0 else Decision.REJECT

        def interval(self, features, price):
            return (-1., -.1)

    monkeypatch.setattr(ev, "propose", observed)
    pairs, arms = ev.run_block("test", block, 3, {}, tmp_path, [card], Decisions())
    assert not any(name.endswith("-cue") for name in ids)
    for r, pair in enumerate(pairs):
        assert set(name for name in ids if name.startswith(f"test-{r}-")) == {
            f"test-{r}-{role}" for role in ("draft", "naive", "counterfactual")}
        selected = [a for a in arms if a["run"] == r]
        assert len({a["draft_id"] for a in selected}) == 1
        assert [a["tokens"] for a in selected] == [0, 20, 50, 20]
        assert selected[1]["oot_pr_auc"] == selected[-1]["oot_pr_auc"]
        assert pair["revision_role"] == "counterfactual"

    class AlwaysApply(Decisions):
        def decide(self, features, price):
            return Decision.APPLY

    ids.clear()
    _, applied = ev.run_block("apply", block, 3, {}, tmp_path, [card], AlwaysApply())
    assert sum(name.endswith("-cue") for name in ids) == 3
    assert all(a["tokens"] == 50 for a in applied if a["arm"] == ev.ARMS[-1])


def test_bank_amount_cutoff_precedes_both_cohort_validation_periods():
    from cue_agent.memory import history_tasks
    from cue_agent.risk_sandbox import boundaries
    if not Path("data/creditcard.csv").exists():
        pytest.skip("requires cached public dataset")
    df = load_transactions()
    bank = df.iloc[:boundaries(df, [.12])[0]]
    tasks = dict(history_tasks(bank))
    broad = tasks["all"]
    val_start = bank.Time.iloc[broad.train_end]
    oot_start = bank.Time.iloc[broad.val_end]
    for name in ("low", "high"):
        b = tasks[name]
        tr, va, test = (b.frame.iloc[s] for s in b.sections)
        assert tr.Time.max() < val_start <= va.Time.min()
        assert va.Time.max() < oot_start <= test.Time.min()


def test_pooled_ap_draws_recompute_tied_scores_and_keep_pairs():
    from cue_agent.verifier import paired_ap_draws
    from sklearn.metrics import average_precision_score
    y = np.array([0, 1, 1, 0])
    base, revised = np.array([.5, .5, .3, .4]), np.array([.1, .4, .3, .2])
    rows = [(s, y, base, revised, 19) for s in ("a", "b", "c", "d") for _ in range(3)]
    gain, costs = paired_ap_draws(rows, draws=113)
    assert np.allclose(gain, average_precision_score(y,revised)-average_precision_score(y,base))
    assert np.all(costs == 19)


def test_gap_bucket_needs_evidence_for_rescue():
    dev, cal = gate_rows("fit"), gate_rows("cal")
    predictions = {}
    for p in dev + cal:
        p["features"]["draft_val"] = .25
        p["id"] = p["task"]+str(p["features"]["val_ap"])
        predictions[p["id"]] = (np.array([0,1]), np.array([0,1]), np.array([1,0]))
    gate = UtilityGate(dev, cal, split="gap", predictions=predictions)
    assert gate.decide({"val_ap":1., "draft_val":.25}, 0) == Decision.REJECT
    assert gate.decide({"val_ap":1., "draft_val":None}, 0) == Decision.ABSTAIN
    assert gate.support == {0:6, 1:6}


def test_anchor_selection_favors_current_validation_and_deduplicates():
    from types import SimpleNamespace
    from cue_agent.risk_sandbox import select_anchor_plan
    draft, preferred = Plan((), 4, 40), Plan((), 6, 70)
    f = dict(val_ap=.5, draft_val=.2, rows=100, prevalence=.01, leaves=4, min_child=20)
    bank = [("dev-01", f, preferred), ("dev-02", f, preferred)]
    def fit(p):
        return SimpleNamespace(val_ap={draft:.2, BASELINE:.5, preferred:.4}[p])
    fallback, choice, extra = select_anchor_plan(bank, 3, f, draft, fit)
    assert fallback == choice == BASELINE and extra == {preferred}


def test_missing_offline_receipt_never_requests_network(tmp_path):
    from cue_agent.copilot_eval import propose
    with pytest.raises(FileNotFoundError, match="offline receipt"):
        propose({"offline": True, "CUE_MODEL": "glm-5.3-flash"}, "test", tmp_path/"absent.json")


def test_ledger_features_ignore_outcome_and_account_identity():
    from cue_agent.ledger import design
    frame = pd.DataFrame({"value":[.1], "gas":[21000], "price":[4], "nonce":[2],
                          "size":[0], "kind":[2], "method":["0x"], "label":[0], "sender":["a"]})
    old = design(frame, np.array(["0x"]), True)
    new = design(frame.assign(label=1, sender="b"), np.array(["0x"]), True)
    np.testing.assert_array_equal(old, new)


def test_unfiltered_control_counterbalances_all_recipes_without_outcomes():
    from collections import Counter
    from cue_agent.ledger import RECIPES
    from cue_agent.ledger_eval import control_ids
    banks = {"chosen": [0, 3], "rejected": [2, 8]}
    used = Counter()
    for task in range(8):
        for run in range(3):
            ids = control_ids({"task": f"blind-{task:02}", "run": run}, "unfiltered", banks)
            assert len(set(ids)) == 2
            used.update(ids)
    assert set(used) == set(range(len(RECIPES)))
    assert set(used.values()) == {4}


def test_empty_positive_window_kept_in_macro_and_recall_undefined():
    from cue_agent.ledger_eval import prior_table
    from cue_agent.ledger import DEFAULT, RECIPES
    class NoCall:
        def predict(self, inputs):
            return np.zeros(len(inputs))
    rows = [dict(task=f"test-{i:02}", run=0, x=[0]*5, y=np.array(y),
                 scores=np.tile([.1,.9], (len(RECIPES), 1)), draft=DEFAULT, paid=DEFAULT,
                 cost=2, extra=1) for i,y in enumerate(([0,1],[0,0]))]
    stats = prior_table(rows, NoCall(), {"chosen":[DEFAULT]}, [1.])
    assert stats.recall.isna().all()
    assert stats.recall_supported.eq(1.).all()
    assert stats.macro.eq(.5).all()
