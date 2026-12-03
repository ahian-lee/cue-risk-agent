from itertools import product

from cue_agent.budget_controls import exact_budget


def test_exact_budget_without_future_observations():
    for proposed in product((False,True), repeat=8):
        used=0
        for i,take in enumerate(proposed):
            used+=int(exact_budget(i,used,take))
            assert used <= (i+2)//2
        assert used==3
