"""Tests for ADMG scoring — symmetric credit for directed AND bidirected edges (F10)."""

import pytest

from causal_worlds.evaluation import AdmgReport, score, score_admg
from causal_worlds.schema import AnswerKey


def _key() -> AnswerKey:
    # lever -> outcome directed; {a, b} confounded by a hidden common cause (no direct edge).
    return AnswerKey(
        edges=frozenset({("lever", "outcome")}),
        confounded=frozenset({frozenset({"a", "b"})}),
    )


def test_latent_aware_method_is_credited_for_the_bidirected_edge() -> None:
    key = _key()
    report = score_admg(
        directed=frozenset({("lever", "outcome")}),
        bidirected=frozenset({frozenset({"a", "b"})}),
        key=key,
    )
    assert isinstance(report, AdmgReport)
    assert report.directed_f1 == pytest.approx(1.0)
    assert report.bidirected_f1 == pytest.approx(1.0)
    assert report.joint_f1 == pytest.approx(1.0)
    assert report.confounded_reported == 0


def test_calling_a_confounded_pair_causal_is_penalized_not_credited() -> None:
    key = _key()
    # method wrongly reports a -> b as causal and asserts no bidirected edge
    report = score_admg(
        directed=frozenset({("lever", "outcome"), ("a", "b")}),
        bidirected=frozenset(),
        key=key,
    )
    assert report.confounded_reported == 1
    assert report.bidirected_f1 == pytest.approx(0.0)
    assert report.joint_f1 < 1.0  # the spurious a->b lowers directed precision


def test_missing_the_bidirected_edge_costs_joint_f1_but_not_directed() -> None:
    key = _key()
    report = score_admg(
        directed=frozenset({("lever", "outcome")}),
        bidirected=frozenset(),  # sufficiency-assuming method: no bidirected output
        key=key,
    )
    assert report.directed_f1 == pytest.approx(1.0)  # directed substructure perfect
    assert report.bidirected_f1 == pytest.approx(0.0)  # but it missed the confounding
    assert report.joint_f1 == pytest.approx(2 / 3)  # 1 hit of 2 truth, 1 recovered


def test_admg_directed_scores_match_the_plain_report() -> None:
    key = _key()
    directed = frozenset({("lever", "outcome")})
    plain = score(directed, key)
    admg = score_admg(directed, frozenset({frozenset({"a", "b"})}), key)
    assert admg.directed_f1 == pytest.approx(plain.f1)
    assert admg.directed_shd == plain.directed_shd


def test_spurious_bidirected_edge_lowers_bidirected_f1() -> None:
    key = _key()
    report = score_admg(
        directed=frozenset({("lever", "outcome")}),
        bidirected=frozenset({frozenset({"a", "b"}), frozenset({"lever", "a"})}),
        key=key,
    )
    assert report.bidirected_f1 == pytest.approx(2 / 3)  # 1 hit, 2 recovered, 1 truth
