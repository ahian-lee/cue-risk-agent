"""Account for the frozen e149b51 investigations without retraining a model."""
from pathlib import Path
import json

import joblib
import pandas as pd

from .investigation import RECIPES
from .online import outcomes


def audit():
    root = Path("outputs/v11_investigation")
    cases = {k: (env, target) for k, _, env, target in
             joblib.load(root / "deterministic/evaluation.joblib")}
    receipts = [json.loads(line) for line in (root / "reproduced/traces.jsonl").read_text().splitlines()]
    rows = []
    for r in receipts:
        env, t = cases[r["key"]]
        y = t["y"]
        metrics = {}
        for k in RECIPES:
            score = t["scores"][k]
            metrics[k] = outcomes(y, score, score > t["cuts"][k])
        old = metrics[r["inc"]]
        def diff(k):
            m = metrics[k]
            return m["ap"] - old["ap"] + (m["tp"]-old["tp"]-4*(m["fp"]-old["fp"]))/len(y)
        safe = [k for k in RECIPES if k != r["inc"] and env.verify(k)["safe"]]
        m = metrics[r["selected"]]
        assert (m["tp"], m["fp"]) == (r["tp"], r["fp"])
        adopted = not r["rollback"]
        rows.append(dict(domain=r["domain"], arm=r["arm"], key=r["key"], actions=r["steps"],
            json_errors=r["steps"]-r["fmt"], illegal=r["steps"]-r["legal"], over_budget=r["steps"]>3,
            verified=r["verified"], unsupported=r["verified"] and not r["supported"],
            forced_unsafe=r["guard"], unsafe=r["unsafe"], adopted=adopted,
            ap_not_up=adopted and m["ap"]<=old["ap"], negative_net=adopted and diff(r["selected"])<0,
            fp_increase=adopted and m["fp"]>old["fp"], fp_count_change=m["fp"]-old["fp"],
            harmful_alerts=adopted and m["tp"]-old["tp"]<4*(m["fp"]-old["fp"]),
            missed_safe=r["rollback"] and bool(safe),
            missed_profitable=r["rollback"] and any(diff(k)>0 for k in safe),
            net_delta=diff(r["selected"])))
    df = pd.DataFrame(rows)
    assert not df.duplicated(["key","arm"]).any() and len(df)==2*len(cases)
    out=Path("results/failure_ledger")
    out.mkdir(parents=True,exist_ok=True)
    df.to_csv(out/"cases.csv",index=False)
    total=df.drop(columns="key").groupby(["domain","arm"]).sum()
    total.to_csv(out/"counts.csv")
    print(total.T.to_string())


if __name__=="__main__":
    audit()
