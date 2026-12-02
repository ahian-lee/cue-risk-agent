from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread,Event
from time import sleep
import pytest
from cue_agent.online import serve,threshold


def test_skip_never_opens_socket(monkeypatch):
    import socket
    def forbidden(*args,**kwargs):
        pytest.fail("unexpected socket or credential lookup")
    monkeypatch.setattr(socket,"socket",forbidden)
    scores=([.1,.8],.5)
    out,log=serve(lambda:False,lambda:scores,forbidden,forbidden,"")
    assert out is scores and log["requests"]==log["tokens"]==0


def test_validation_threshold_uses_only_negatives():
    assert threshold([0,0,1],[.1,.2,.99])==.2


def test_stalled_http_request_returns_exact_local_result():
    arrivals=[]
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            arrivals.append(self.path)
            sleep(.2)
        def log_message(self,*args): pass
    with ThreadingHTTPServer(("127.0.0.1",0),Handler) as server:
        t=Thread(target=server.serve_forever,daemon=True)
        t.start()
        try:
            cfg=dict(OPENAI_BASE_URL=f"http://127.0.0.1:{server.server_port}",OPENAI_API_KEY="unused",CUE_MODEL="fixture")
            scores=([.2,.9],.75)
            for _ in range(3):
                out,log=serve(lambda:True,lambda:scores,None,lambda:cfg,"test",timeout=.05)
                assert out is scores and log["status"]=="timeout_local"
                assert log["requests"]==1 and log["tokens"] is None
            assert arrivals==["/chat/completions"]*3
        finally:
            server.shutdown()
            t.join()


def test_same_block_wallet_features_exclude_all_contemporaries():
    import pandas as pd
    from cue_agent.adaptive import enrich
    d=pd.DataFrame(dict(block=[1,2,2,3],sender=["a"]*4,recipient=["b"]*4,
                        method=["m"]*4,value=[10.,4.,6.,1000.]))
    p,=enrich([d])
    assert p.sender_count.tolist()==[0,1,1,3]
    assert p.sender_gap.iloc[1:].tolist()==[1,1,1]
    assert p.sender_mean_value.iloc[1:].tolist()==[10,10,20/3]


def test_timeout_fallback_preserves_alert_at_preexisting_threshold(monkeypatch):
    from http.client import HTTPConnection
    def stalled(*_args,**_kwargs):
        raise TimeoutError
    monkeypatch.setattr(HTTPConnection,"connect",stalled)
    score=([.25,.75],.5)
    actual,receipt=serve(lambda:True,lambda:score,None,
                         lambda:dict(OPENAI_BASE_URL="http://localhost",OPENAI_API_KEY="unused",
                                     CUE_MODEL="fixture"),"")
    assert actual is score and receipt["status"]=="timeout_local"
    assert receipt["requests"]==0


def test_exchange_history_is_invariant_to_later_trades_and_same_second_peers():
    import pandas as pd
    from cue_agent.market import history_features
    d = pd.DataFrame(dict(time=[1, 2, 2, 3], bitcoins=[1., 1., 1., 1.], round_level=[1.]*4,
                          hours=[0]*4, buyer_all_btc_sum=[2., 4., 6., 9.],
                          seller_all_btc_sum=[3., 6., 8., 10.], price_deviation=[0., 1., 2., 3.]))
    initial = history_features(d)
    changed = d.copy()
    changed.loc[2:, ['bitcoins', 'buyer_all_btc_sum', 'price_deviation']] = 1000.
    pd.testing.assert_frame_equal(initial.iloc[:2], history_features(changed).iloc[:2])
    assert initial.repeat_count[1] == initial.repeat_count[2]
    assert initial.buyer_all_btc_sum10[1] == initial.buyer_all_btc_sum10[2]


def test_stream_retains_budget_and_never_passes_current_labels(tmp_path, monkeypatch, capsys):
    import json
    import sys
    import pandas as pd
    from cue_agent import drift

    calls = []
    class Recorder:
        def __init__(self, train, val, arm, policy):
            self.seen = 0

        def score(self, earlier, guard, historical, current, timeout):
            assert "label" not in current
            calls.append((self.seen, int(historical.block.max()), int(current.block.min())))
            self.seen += 1
            return {"window": self.seen}

    monkeypatch.setattr(drift, "OnlineRunner", Recorder)
    files = [tmp_path / name for name in ("history.csv", "first.csv", "last.csv", "policy.json")]
    history, first, last, policy = files
    pd.DataFrame({"block": range(1,6), "label": [0]*5}).to_csv(history,index=False)
    pd.DataFrame({"block":[6], "label":[1]}).to_csv(first,index=False)
    pd.DataFrame({"block":[7]}).to_csv(last,index=False)
    policy.write_text(json.dumps({"history_cuts":[2,3,4,5]}))
    monkeypatch.setattr(sys, "argv", ["drift","--history",str(history),"--window",str(first),str(last),
                                     "--policy",str(policy),"--arm","cue"])
    drift.cli()
    assert calls == [(0,5,6),(1,6,7)]
    assert len(capsys.readouterr().out.splitlines()) == 2
