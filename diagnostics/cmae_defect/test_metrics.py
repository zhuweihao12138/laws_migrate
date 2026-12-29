from .metrics import probability_bin, summarize_groups, summarize_probabilities

def test_probability_boundaries():
    assert probability_bin(0.01) == "p<=0.01"
    assert probability_bin(0.05) == "0.01<p<=0.05"
    assert probability_bin(0.2) == "0.05<p<=0.2"
    assert probability_bin(0.5) == "0.2<p<=0.5"

def test_clip_zeroes_easy_gradient():
    rows = summarize_probabilities([0.01, 0.1, 0.2, 0.21])
    assert sum(r["token_count"] for r in rows) == 4
    assert rows[-1]["gradient_ratio"] == 0.0

def test_group_comparison():
    rows = summarize_groups({"key": [0.9, 0.9], "ordinary": [0.1, 0.1]})
    key = next(r for r in rows if r["group"] == "key")
    ordinary = next(r for r in rows if r["group"] == "ordinary")
    assert key["active_ratio"] == 0.0
    assert ordinary["gradient_to_token_ratio"] > key["gradient_to_token_ratio"]

