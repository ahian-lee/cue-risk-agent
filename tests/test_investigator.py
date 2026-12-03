import json
import numpy as np
import pytest

from cue_agent.investigation import Evidence, RECIPES, Session


def env():
    y=np.array([0,0,0,1,0,1])
    scores={k:np.linspace(.1,.9,len(y)) for k in RECIPES}
    return Evidence("gox","compact",{},{"errors":{"fp":0},"history":{"n":6}},y,scores,y,scores,(1,2,3,4,5,7))


def test_no_current_labels_or_target_lookup():
    e=env()
    assert not hasattr(e,"target")
    with pytest.raises(ValueError,match="non-causal"):
        Evidence(e.domain,e.inc,e.profile,e.evidence,e.ey,e.es,e.vy,e.vs,(1,2,3,3,5,7))
    s=Session(e)
    s.step('{"action":"read","view":"history","end":"next_window"}')
    assert s.selected==e.inc and not s.trace[-1]["legal"]


def test_matched_counterfactual_cannot_adopt_without_gain():
    s=Session(env())
    s.step('{"action":"read","view":"errors"}')
    assert s.step('{"action":"verify","recipe":"rich"}')["net_gain"]==0
    assert s.step('{"action":"adopt"}')["result"]=="guard_rollback"
    with pytest.raises(RuntimeError):
        s.step('{"action":"read","view":"errors"}')


@pytest.mark.parametrize("raw",['{"action":"read","action":"rollback"}', "text", "null", '{"action":"adopt"}', '{"action":"shell"}'])
def test_malformed_or_out_of_order_stops_before_side_effect(raw):
    s=Session(env()); s.step(raw)
    assert not s.trace[-1]["legal"] and s.selected==s.env.inc
