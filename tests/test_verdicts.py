from app.core.verdicts import clamp_score, score_to_verdict


def test_score_to_verdict_boundaries():
    assert score_to_verdict(100) == ("baik_dikonsumsi", "Baik Dikonsumsi")
    assert score_to_verdict(70) == ("baik_dikonsumsi", "Baik Dikonsumsi")
    assert score_to_verdict(69) == ("batasi_konsumsi", "Batasi Konsumsi")
    assert score_to_verdict(40) == ("batasi_konsumsi", "Batasi Konsumsi")
    assert score_to_verdict(39) == ("kurang_disarankan", "Kurang Disarankan")
    assert score_to_verdict(0) == ("kurang_disarankan", "Kurang Disarankan")


def test_clamp_score():
    assert clamp_score(-15) == 0
    assert clamp_score(150) == 100
    assert clamp_score(55) == 55
