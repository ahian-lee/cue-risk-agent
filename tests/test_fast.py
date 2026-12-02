import numpy as np
import pytest

from cue_agent.fast import TradeHistory, TableJudge, screened_decision


def test_history_excludes_same_second_and_expires_old_trades():
    h = TradeHistory()
    assert h.observe(0,2,1,0,0)[4] == 0
    assert h.observe(0,3,1,0,1)[4] == 0
    at_sixty = h.observe(60,4,1,0,0)
    assert np.expm1(at_sixty[4]) == pytest.approx(2)
    assert at_sixty[-1] == pytest.approx(np.log1p(2.5))
    assert np.expm1(h.observe(61,1,1,0,0)[4]) == pytest.approx(1)
    with pytest.raises(ValueError,match="out-of-order"):
        h.observe(60,3,1,0,0)
    with pytest.raises(ValueError,match="invalid"):
        h.observe(62,np.nan,1,0,0)


def test_screening_skips_before_expert_and_handles_missing_branch():
    model=TableJudge([0,-2,-2],[1.,-2,-2],[1,-1,-1],[2,-1,-1],[1,0,0],[.4,.1,.9])
    def forbidden():
        raise AssertionError("expert ran on easy transaction")
    assert screened_decision([np.nan],model,.3,forbidden,.5)==("pass",False)
    assert screened_decision([2.],model,.9,lambda:.5,.5)==("pass",True)
    assert screened_decision([2.],model,.9,lambda:.6,.5)==("review",True)


def test_saved_head_makes_the_same_fixed_choice_without_network(tmp_path, monkeypatch):
    import json
    import socket
    from cue_agent.fast import FastHead, FEATURES
    def forbidden(*args):
        raise AssertionError("network on local decision path")
    monkeypatch.setattr(socket.socket,"connect",forbidden)
    w=len(FEATURES)
    model=FastHead(np.zeros(w),np.ones(w),np.ones((w,1)),np.zeros(1),np.ones(1),0.)
    dest=tmp_path/"model.json"
    dest.write_text(json.dumps(dict(features=FEATURES,head={k:np.asarray(v).tolist() for k,v in vars(model).items()},cut=.5)))
    saved,cut=FastHead.load(dest)
    assert saved.decide(np.zeros(w),cut)==(.5,"pass")
    assert saved.decide(np.ones(w),cut)==model.decide(np.ones(w),cut)
