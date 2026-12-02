"""Single-pass CPU decisions for chronologically ordered Mt. Gox trades."""
from collections import deque
from dataclasses import dataclass
import json
from math import cos, isfinite, log1p, pi, sin
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import brier_score_loss

from .market import fit_booster, history_features, local_specs, micro_features, trade_cases
from .online import outcomes, threshold

FIELDS = ("time", "bitcoins", "round_level", "hours", "price_deviation")
FEATURES = ("size", "round", "sin", "cos", "log_count_60", "size_gap_60",
            "prior_price_dev_60", "last_count", "last_size_mean")


class TradeHistory:
    """Current-second trades can affect features only once that second closes."""
    def __init__(self):
        self.second = None
        self.current = np.zeros(3)
        self.total = np.zeros(3)
        self.closed = deque()

    def observe(self, time, amount, rounded, hour, price_dev):
        if not all(map(isfinite,(time,amount,rounded,hour,price_dev))) or min(amount,rounded)<0:
            raise ValueError("invalid trade")
        if self.second is not None and time < self.second:
            raise ValueError("out-of-order trade")
        if self.second != time:
            if self.second is not None:
                self.closed.append((self.second, self.current))
                self.total += self.current
            while self.closed and self.closed[0][0] < time-60:
                self.total -= self.closed.popleft()[1]
            if not self.closed:
                self.total.fill(0.)
            self.second, self.current = time, np.zeros(3)
        n, volume, dev = self.total
        prev_n, prev_amount = self.closed[-1][1][:2] if self.closed else (0.,0.)
        self.current[0] += 1
        self.current[1] += amount
        self.current[2] += log1p(abs(price_dev))
        size = log1p(amount)
        angle = hour*pi/12
        return np.array([size, log1p(rounded), sin(angle), cos(angle), log1p(n),
                         size-log1p(max(0.,volume)/max(n,1)), dev/max(n,1),
                         log1p(prev_n), log1p(prev_amount/max(prev_n,1))])


@dataclass
class FastHead:
    mean: np.ndarray
    scale: np.ndarray
    hidden: np.ndarray
    bias: np.ndarray
    weight: np.ndarray
    offset: float

    def score(self, x):
        return expit(np.maximum((x-self.mean)/self.scale @ self.hidden+self.bias, 0) @ self.weight+self.offset)

    def decide(self, features, cut):
        score = float(self.score(features))
        return score, "review" if score > cut else "pass"

    @classmethod
    def train(cls, x, y, train_end, cal_end):
        train = x[:train_end]
        mean, scale = train.mean(axis=0), np.maximum(train.std(axis=0), 1e-6)
        net = MLPClassifier(hidden_layer_sizes=(24,), max_iter=60, batch_size=256, random_state=71)
        net.fit((train-mean)/scale, y[:train_end])
        w, v = net.coefs_
        bias, offset = net.intercepts_
        logits = np.maximum((x[train_end:cal_end]-mean)/scale @ w+bias,0) @ v+offset
        platt = LogisticRegression().fit(logits,y[train_end:cal_end])
        slope = platt.coef_[0,0]
        return cls(mean,scale,w,bias,v[:,0]*slope,float(offset[0]*slope+platt.intercept_[0]))

    @classmethod
    def load(cls,path):
        saved=json.loads(Path(path).read_text())
        if saved["features"] != list(FEATURES):
            raise ValueError("incompatible features")
        return cls(**{k:np.asarray(v) for k,v in saved["head"].items()}), saved["cut"]


@dataclass
class TableJudge:
    """One bounded-depth path over the same feature-service row as the V5 ensemble."""
    feature: list
    splits: list
    left: list
    right: list
    missing_left: list
    probability: list

    def score(self, row):
        node = 0
        while self.left[node] != -1:
            value = row[self.feature[node]]
            go_left = self.missing_left[node] if np.isnan(value) else value <= self.splits[node]
            node = self.left[node] if go_left else self.right[node]
        return self.probability[node]

    @classmethod
    def train(cls, x, y, train_end, cal_end):
        clf = DecisionTreeClassifier(max_depth=8, min_samples_leaf=80, random_state=71)
        clf.fit(x[:train_end], y[:train_end])
        tree = clf.tree_
        # Estimate leaf probabilities with subsequent historical outcomes and
        # shrink towards the fitted leaf rate with twenty pseudo-observations.
        ids = clf.apply(x[train_end:cal_end])
        n = np.bincount(ids, minlength=tree.node_count)
        hits = np.bincount(ids, weights=y[train_end:cal_end], minlength=tree.node_count)
        prior = tree.value[:,0,1] / tree.value[:,0,:].sum(axis=1)
        prob = (hits + 20*prior) / (n + 20)
        return cls(tree.feature.tolist(), tree.threshold.tolist(), tree.children_left.tolist(),
                   tree.children_right.tolist(), tree.missing_go_to_left.tolist(), prob.tolist())


def screened_decision(row, judge, floor, expert, cut):
    """Return the operational action and whether the local expert actually ran."""
    if judge.score(row) < floor:
        return "pass", False
    return ("review" if expert() > cut else "pass"), True


def calibration_error(y, probability):
    bins = np.minimum(9, (probability*10).astype(int))
    return abs(np.bincount(bins, weights=probability-y, minlength=10)).sum()/len(y)


def evaluate(development, output):
    frame = pd.read_csv(development)
    output.mkdir(parents=True,exist_ok=False)
    edges = trade_cases(frame)
    y = frame.wash.to_numpy(int)
    trades = list(frame[list(FIELDS)].itertuples(index=False,name=None))
    history = TradeHistory()
    x = np.stack([history.observe(*trade) for trade in trades])
    head = FastHead.train(x,y,edges[1],edges[5])
    rich = micro_features(frame,history_features(frame))
    heads = [(rich.columns.get_indexer(cols),fit_booster(rich[cols].iloc[:edges[1]],y[:edges[1]],*spec))
             for cols,*spec in local_specs(rich)]
    rx = rich.to_numpy()
    def ensemble(matrix):
        return np.mean([b.predict(matrix[:,idx],num_threads=1) for idx,b in heads],axis=0)

    tree_rows = rx.astype("float32")
    tree = TableJudge.train(tree_rows,y,edges[1],edges[5])
    scores = {"fast":head.score(x), "local":ensemble(rx),
              "table":np.fromiter((tree.score(row) for row in tree_rows),float,count=len(rx))}
    results, latencies, cuts, budgets = [], [], [], []
    for a,b in zip(edges[13:-1],edges[14:]):
        h = edges[edges.index(a)-1]
        for name,score in scores.items():
            cut = threshold(y[h:a],score[h:a])
            preds = score[a:b]
            alert = preds>cut
            results.append(dict(window=a,mode=name,threshold=cut,**outcomes(y[a:b],preds,alert)))
            cuts.append(dict(window=a,mode=name,cut=cut))
            for fraction in (.005,.01):
                # Offline capacity comparison; break equal-score ties by arrival order.
                k=max(1,int(len(preds)*fraction))
                ids=np.argsort(-preds,kind="stable")[:k]
                budgets.append(dict(window=a,mode=name,budget=fraction,reviews=k,
                                    detected=int(y[a:b][ids].sum()),cases=int(y[a:b].sum())))
    cuts_by_key={(r["window"],r["mode"]):r["cut"] for r in cuts}
    # Paired warm, one-trade inference. Local ensemble timing is feature-ready only.
    cascade = []
    history=TradeHistory()
    for trade in trades[:edges[13]]: history.observe(*trade)
    ensemble(rx[edges[13]:edges[13]+1]);head.score(x[edges[13]])
    for a,b in zip(edges[13:-1],edges[14:]):
        h = edges[edges.index(a)-1]
        local_cut = cuts_by_key[a,"local"]
        past_alerts = scores["local"][h:a] > local_cut
        support = scores["table"][h:a][past_alerts]
        floor = np.quantile(support,.01,method="lower") if len(support) else -np.inf
        for i in range(a,b):
            start=perf_counter_ns()
            features=history.observe(*trades[i])
            computed=head.decide(features,cuts_by_key[a,"fast"])
            end=perf_counter_ns()
            if computed[1] != ("review" if scores["fast"][i]>cuts_by_key[a,"fast"] else "pass"):
                raise ValueError("batch and streaming decisions differ")
            t0 = perf_counter_ns()
            action, escalated = screened_decision(tree_rows[i], tree, floor, lambda:ensemble(rx[i:i+1])[0], local_cut)
            took_us = (perf_counter_ns()-t0)/1000
            cascade.append((a, int(y[i]), action=="review", escalated, took_us, floor))
            if (i-a)%16==0:
                core=perf_counter_ns()
                head.decide(features,cuts_by_key[a,"fast"])
                core_end=perf_counter_ns()
                value=ensemble(rx[i:i+1])[0]
                local_review=bool(value>cuts_by_key[a,"local"])
                stop=perf_counter_ns()
                assert local_review == (scores["local"][i]>cuts_by_key[a,"local"])
                tree_start=perf_counter_ns()
                tree_review=tree.score(tree_rows[i])>cuts_by_key[a,"table"]
                tree_end=perf_counter_ns()
                assert tree_review == (scores["table"][i]>cuts_by_key[a,"table"])
                latencies.append((a,(end-start)/1000,(core_end-core)/1000,(stop-core_end)/1000,
                                  (tree_end-tree_start)/1000))
    pd.DataFrame(cascade, columns=["window","label","alert","expert_called","latency_us","floor"]).to_csv(
        output/"screening.csv",index=False)
    end_cut=threshold(y[edges[-2]:],scores["fast"][edges[-2]:])
    artifact=dict(features=FEATURES,head={k:np.asarray(v).tolist() for k,v in vars(head).items()},cut=end_cut)
    (output/"fast_policy.json").write_text(json.dumps(artifact))
    tree_policy=dict(features=list(rich), tree=vars(tree), cut=threshold(y[edges[-2]:],scores["table"][edges[-2]:]))
    (output/"table_policy.json").write_text(json.dumps(tree_policy))
    pd.DataFrame(latencies,columns=["window","fast_with_state_us","fast_core_us","local_core_us","table_core_us"]).to_csv(output/"latency.csv",index=False)
    pd.DataFrame(results).to_csv(output/"windows.csv",index=False)
    pd.DataFrame(budgets).to_csv(output/"budgets.csv",index=False)
    summary=[]
    for name, score in scores.items():
        raw=np.concatenate([score[a:b]>cuts_by_key[a,name] for a,b in zip(edges[13:-1],edges[14:])])
        valid=y[edges[13]:]
        stats=outcomes(valid,score[edges[13]:],raw)
        summary.append(dict(mode=name,**stats,reviews_per_10k=raw.mean()*10000,
                            precision=stats["tp"]/max(1,raw.sum()),brier=brier_score_loss(valid,score[edges[13]:]),
                            ece10=calibration_error(valid,score[edges[13]:])))
    pd.DataFrame(summary).to_csv(output/"summary.csv",index=False)


if __name__=="__main__":
    from argparse import ArgumentParser
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--development",type=Path,default=Path("data/gox_v5_history_dev.csv"))
    parser.add_argument("--output-dir",type=Path,required=True)
    args=parser.parse_args()
    evaluate(args.development,args.output_dir)
