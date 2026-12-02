"""Score causal trade observations with local pretrained models or hosted Jev."""
import argparse
from http.client import HTTPSConnection
import json
import os
from pathlib import Path
from time import perf_counter
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss

from .anyjev_backend import AnyJevJudge
from .fast import FIELDS, TradeHistory
from .market import trade_cases
from .online import outcomes, threshold

QUESTION = ("Estimate whether this exchange trade is wash trading. Wash trading means artificial "
            "activity without a genuine change of economic ownership. Use only the supplied causal "
            "numeric observations. You cannot see counterparty identities. "
            "Features named log are log1p-transformed. The gap is log amount minus log historical mean.")
CHOICE = QUESTION + " Answer with one token: A = wash, B = ordinary."
NAMES = ("log_btc", "log_round_level", "hour_sin", "hour_cos", "log_count_prior_60s",
         "log_amount_gap_60s", "prior_mean_log_abs_price_deviation", "log_count_last_closed_second",
         "log_mean_btc_last_closed_second")


def state(features):
    if len(features) != len(NAMES) or not np.isfinite(features).all():
        raise ValueError("expected finite causal trade features")
    return {name: float(f"{v:.5g}") for name, v in zip(NAMES, features)}


def messages(observation):
    return [{"role": "system", "content": CHOICE},
            {"role": "user", "content": json.dumps(observation, separators=(",", ":"))}]


def local_post(server, path, payload):
    request = Request(server.rstrip("/")+path, json.dumps(payload).encode(),
                      {"Content-Type": "application/json"})
    with urlopen(request, timeout=60) as response:
        return json.load(response)


def qwen_score(observation, server, expected):
    prompt = local_post(server, "/apply-template", {"messages": messages(observation),
                        "chat_template_kwargs": {"enable_thinking": False}})["prompt"]
    payload = dict(prompt=prompt, n_predict=1, grammar='root ::= "A" | "B"', temperature=1.0,
                   n_probs=64, post_sampling_probs=True, samplers=["temperature"], cache_prompt=True, seed=71)
    reply = local_post(server, "/completion", payload)
    if reply["model"] != expected or reply["tokens_predicted"] != 1:
        raise ValueError("unexpected model or output length")
    options = {r["token"]: r["prob"] for r in reply["completion_probabilities"][0]["top_probs"]}
    if not {"A", "B"} <= options.keys() or not options["A"]+options["B"] > 0:
        raise ValueError("missing conditional label probabilities")
    return options["A"]/(options["A"]+options["B"]), {"model": reply["model"], "usage": reply["timings"]}


def noul_request(observation, model):
    return dict(model=model, state=observation, questions={"wash": {
        "type": "noul", "instructions": QUESTION + " Is this trade wash trading?"}})


def noul_result(reply):
    answer = reply["answers"]["wash"]
    prob = answer["noul"]
    if answer["type"] != "noul" or type(prob) not in (float, int) or not 0 <= prob <= 1:
        raise ValueError("invalid Noul response")
    return prob, {"model": reply["model"], "usage": reply.get("usage")}


def jev_score(observation, model="jev-latest"):
    key = os.environ.get("TYPESAFE_API_KEY")
    if not key:
        raise ValueError("set the TypeSafe-issued TYPESAFE_API_KEY in the environment")
    request = noul_request(observation, model)
    conn = HTTPSConnection("api.typesafe.ai", timeout=30)
    try:
        conn.request("POST", "/v1/systemone", json.dumps(request),
                     {"Content-Type": "application/json", "Authorization": "Bearer "+key})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"TypeSafe returned HTTP {response.status}")
        reply = json.load(response)
    finally:
        conn.close()
    return noul_result(reply)


class Laya:
    """Pinned multilingual checkpoint, served with its non-generative Noul head."""

    def __init__(self, directory):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        self.tok = Tokenizer.from_file(str(directory/"tokenizer.json"))
        cfg = json.loads((directory/"laya_config.json").read_text())
        self.maxlen, self.temperature = cfg["maxLen"], cfg["temperature"][2]
        special = json.loads((directory/"tokenizer_config.json").read_text())
        cls, sep, mask = [self.tok.token_to_id(special[k+"_token"]) for k in ("cls", "sep", "mask")]

        def encode(text):
            return self.tok.encode(text, add_special_tokens=False).ids
        self.sep = sep
        self.head = [cls, *encode("noul question: "+QUESTION+" Is this trade wash trading?"), sep]
        self.markers = []
        for option in ("false: ordinary trade", "true: wash trade"):
            self.markers.append(len(self.head))
            self.head.extend([mask, *encode(" "+option)[:48]])
        self.head.append(sep)
        if len(self.head) > cfg["headMaxLen"]:
            raise ValueError("Noul head too long")
        options = ort.SessionOptions()
        options.intra_op_num_threads, options.inter_op_num_threads = 4, 1
        self.session = ort.InferenceSession(str(directory/"laya-multilingual.int8.onnx"), options,
                                            providers=["CPUExecutionProvider"])

    def score(self, observation):
        tail = self.tok.encode(json.dumps(observation, ensure_ascii=False), add_special_tokens=False).ids
        ids = np.array([self.head + tail[:self.maxlen-len(self.head)-1] + [self.sep]], dtype=np.int64)
        feed = dict(input_ids=ids, attention_mask=np.ones_like(ids), marker_pos=np.array([self.markers], dtype=np.int64),
                    marker_mask=np.ones((1, 2), dtype=bool), qtype=np.array([2], dtype=np.int64))
        logits = self.session.run(["logits"], feed)[0][0] / self.temperature
        p = np.exp(logits-np.max(logits))
        return float(p[1]/p.sum()), {"model": "laya-multilingual-int8", "usage": {"input_tokens": ids.size}}


def sample_indices(edges, per_window, seed=71):
    rng = np.random.default_rng(seed)
    return [sorted(rng.choice(np.arange(a, b), size=min(b-a, per_window), replace=False).tolist())
            for a, b in zip(edges, edges[1:])]


def prepare(frame, per_window):
    edges = trade_cases(frame)
    indexes = sample_indices(edges[5:], per_window)
    selected = {i: ("cal" if w < 8 else "eval", w % 8) for w, subset in enumerate(indexes) for i in subset}
    rng = np.random.default_rng(17)
    for role, a, b, cap in (("train", 0, edges[1], 4096), ("val", edges[1], edges[5], 512)):
        for i in rng.choice(np.arange(a, b), size=min(cap, b-a), replace=False):
            selected[int(i)] = (role, -1)
    history = TradeHistory()
    for i, row in enumerate(frame[list(FIELDS)].itertuples(index=False, name=None)):
        x = history.observe(*row)
        if i in selected:
            role, w = selected[i]
            yield {"row": i, "split": role, "window": w, "state": state(x), "label": int(frame.wash.iloc[i])}


def run(args):
    rows = list(prepare(pd.read_csv(args.development), args.per_window))
    args.output.mkdir(parents=True, exist_ok=False)
    if args.provider == "sft-data":
        for split in ("train", "val"):
            with (args.output/f"{split}.jsonl").open("x") as f:
                for row in rows:
                    if row["split"] == split:
                        item = dict(prompt=messages(row["state"]), completion=[
                            {"role": "assistant", "content": "A" if row["label"] else "B"}])
                        f.write(json.dumps(item)+"\n")
        return
    laya = Laya(args.laya_dir) if args.provider == "laya" else None
    judge = (AnyJevJudge(args.server, args.model, QUESTION, local_post)
             if args.provider == "anyjev" else laya)
    subset = [r for r in rows if r["split"] in ("cal", "eval")]
    with (args.output/"predictions.jsonl").open("x") as f:
        for row in subset:
            begin = perf_counter()
            if args.provider == "qwen":
                prob, receipt = qwen_score(row["state"], args.server, args.model)
            elif args.provider == "kev":
                reply = local_post(args.server, "/v1/systemone", noul_request(row["state"], args.model))
                prob, receipt = noul_result(reply)
            elif judge is not None:
                prob, receipt = judge.score(row["state"])
            else:
                prob, receipt = jev_score(row["state"], args.model)
            row.update(score=prob, latency_ms=(perf_counter()-begin)*1000, **receipt)
            f.write(json.dumps(row)+"\n")
            f.flush()
    frame = pd.DataFrame(subset)
    cal, ev = frame[frame.split == "cal"], frame[frame.split == "eval"]
    cut = threshold(cal.label, cal.score)
    result = outcomes(ev.label, ev.score, ev.score > cut)
    result.update(n=len(ev), positives=int(ev.label.sum()), threshold=cut, brier=brier_score_loss(ev.label, ev.score),
                  p50_ms=ev.latency_ms.median(), p99_ms=ev.latency_ms.quantile(.99))
    (args.output/"metrics.json").write_text(json.dumps(result, indent=2))
    print(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=("qwen", "anyjev", "jev",
                        "kev", "laya", "sft-data"), required=True)
    parser.add_argument("--laya-dir", type=Path, default=Path("data/laya-multilingual-int8"))
    parser.add_argument("--server", help="local model server URL")
    parser.add_argument("--model", help="server alias for Qwen or official model ID for Jev")
    parser.add_argument("--development", type=Path, default=Path("data/gox_v5_history_dev.csv"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-window", type=int, default=64)
    args = parser.parse_args()
    if args.provider in ("qwen", "anyjev") and not args.model:
        parser.error("supply --model matching the loaded server")
    if args.per_window < 1:
        parser.error("--per-window must be positive")
    if args.provider == "jev" and not os.environ.get("TYPESAFE_API_KEY"):
        parser.error("set TYPESAFE_API_KEY for hosted Jev")
    args.model = args.model or ("kev-latest" if args.provider == "kev" else "jev-latest")
    args.server = args.server or ("http://127.0.0.1:8008" if args.provider == "kev"
                                  else "http://127.0.0.1:18293")
    run(args)


if __name__ == "__main__":
    main()
