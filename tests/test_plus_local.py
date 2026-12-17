import pytest

from scripts import plus_local, plus_refined, plus_live


def reply():
    return dict(model=plus_local.MODEL,
                timings=dict(cache_n=0, prompt_n=92, predicted_n=1, prompt_ms=320., predicted_ms=0.5),
                completion_probabilities=[{"top_probs": [
                    dict(token=k, prob=p) for k, p in zip("ABCD", (.1, .2, .6, .1))]}])


def test_local_slot_has_separate_roster_and_fingerprint():
    cfg = plus_local.config()
    assert cfg["jobs"] == plus_live.config()["jobs"] == plus_refined.config("live")["jobs"]
    assert cfg["code"] not in {plus_live.fingerprint(), plus_refined.config("live")["code"]}
    assert cfg["device"] == "cpu" and cfg["paced"] and cfg["mesa"]
    assert plus_local.OUT != plus_live.OUT and plus_local.OUT != plus_refined.OUT


def test_local_decision_uses_score_maximum():
    result = plus_local.scores(reply())
    assert result["route"] == "fixtures" and result["scores"]["C"] == .6
    assert result["cached_tokens"] == 0 and result["model_ms"] == 320.5


@pytest.mark.parametrize("change", ["prob", "cached", "wrong_model", "partial"])
def test_bad_or_cached_replies_are_rejected(change):
    response = reply()
    options = response["completion_probabilities"][0]["top_probs"]
    if change == "prob":
        options[0]["prob"] = float("nan")
    if change == "cached":
        response["timings"]["cache_n"] = 32
    if change == "wrong_model":
        response["model"] = "unknown"
    if change == "partial":
        options.pop()
    with pytest.raises(ValueError):
        plus_local.scores(response)
