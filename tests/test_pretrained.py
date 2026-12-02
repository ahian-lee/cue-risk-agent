import io
import json
from unittest.mock import Mock

import numpy as np
import pytest

from cue_agent import pretrained as module


def test_qwen_conditional_readout(monkeypatch):
    options = [{"token": "A", "prob": .18}, {"token": "B", "prob": .72}, {"token": "X", "prob": .10}]
    reply = dict(model="q4", tokens_predicted=1, timings={},
                 completion_probabilities=[{"top_probs": options}])
    post = Mock(side_effect=[{"prompt": "formatted"}, reply])
    monkeypatch.setattr(module, "local_post", post)
    probability, _ = module.qwen_score({"size": 1}, "http://localhost", "q4")
    assert probability == pytest.approx(.2)
    assert post.call_args_list[0].args[2]["chat_template_kwargs"] == {"enable_thinking": False}
    assert post.call_args_list[1].args[2]["n_predict"] == 1


def test_jev_endpoint_and_typed_result(monkeypatch):
    response = io.BytesIO(b'{"model":"jev-latest","answers":{"wash":{"type":"noul","noul":0.31}}}')
    response.status = 200
    conn = Mock()
    conn.getresponse.return_value = response
    connect = Mock(return_value=conn)
    monkeypatch.setattr(module, "HTTPSConnection", connect)
    monkeypatch.setenv("TYPESAFE_API_KEY", "test-only")
    assert module.jev_score({"size": 1})[0] == .31
    connect.assert_called_once_with("api.typesafe.ai", timeout=30)
    method, path, payload, _ = conn.request.call_args.args
    assert (method, path) == ("POST", "/v1/systemone")
    assert json.loads(payload)["questions"]["wash"]["type"] == "noul"
    conn.close.assert_called_once()


def test_observation_has_no_label_or_identifier():
    observation = module.state(np.arange(9))
    assert set(observation) == set(module.NAMES)
    assert not {"wash", "label", "row", "split"} & observation.keys()
    with pytest.raises(ValueError):
        module.state(np.array([np.nan] * 9))


def test_roles_are_chronological_and_state_is_label_blind():
    import pandas as pd
    from cue_agent.fast import FIELDS

    n = 300
    data = pd.DataFrame(np.ones((n, len(FIELDS))), columns=FIELDS)
    data["time"] = np.arange(n)
    data["wash"] = np.arange(n) % 2
    first = list(module.prepare(data, 2))
    data["wash"] ^= 1
    second = list(module.prepare(data, 2))
    roles = [[r["row"] for r in first if r["split"] == role] for role in ("train", "val", "cal", "eval")]
    assert all(a[-1] < b[0] for a, b in zip(roles, roles[1:]))
    assert [(r["row"], r["state"]) for r in first] == [(r["row"], r["state"]) for r in second]
    assert all(a["label"] != b["label"] for a, b in zip(first, second))


def test_anyjev_reads_token_ids_in_requested_order_before_sampling():
    from cue_agent.anyjev_backend import ServerBackend
    reply = {"model": "local", "tokens_predicted": 1, "completion_probabilities": [
        {"top_logprobs": [{"id": 91, "logprob": -.1}, {"id": 80, "logprob": -3.1}]}]}
    post = Mock(return_value=reply)
    backend = ServerBackend("http://localhost", "local", post)
    assert backend.next_token_logprobs(["prompt"], [[80, 91]])[0].tolist() == [-3.1, -.1]
    assert post.call_args.args[2]["post_sampling_probs"] is False


def test_sft_supervises_only_the_answer_token():
    from pathlib import Path
    import runpy
    encode = runpy.run_path(
        str(Path(__file__).parents[1] / "scripts" / "sft_trade_qwen.py"))["encode_example"]
    tok = Mock()
    tok.apply_chat_template.return_value = [10, 11, 12]
    tok.encode.return_value = [22]
    row = {"prompt": module.messages({"size": 1}), "completion": [{"role": "assistant", "content": "A"}]}
    example = encode(row, tok)
    assert example["input_ids"] == [10, 11, 12, 22]
    assert example["labels"] == [-100, -100, -100, 22]
    assert tok.apply_chat_template.call_args.kwargs["enable_thinking"] is False
