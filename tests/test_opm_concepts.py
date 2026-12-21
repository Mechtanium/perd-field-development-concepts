"""Tests of the OPM Flow concept mode in opm_concepts.py. The simulations take about 15 seconds each."""

import io
import json
import zipfile

import numpy as np
import pytest

import opm_concepts as oc

opm = pytest.importorskip("opm.simulators")


@pytest.fixture(scope="module")
def deck():
    return oc.spe9()


def test_the_spe9_deck_is_read(deck):
    assert (deck.nx, deck.ny, deck.nz, deck.max_wells) == (24, 25, 15, 26)
    assert deck.injectors == ["INJE1"] and deck.injector_cells == [(23, 24)]
    assert len(deck.producer_cells) == 25 and deck.completion_layers == (1, 3)
    assert not deck.metric


def test_the_concept_deck_replaces_the_producers(deck):
    cells = np.array([(2, 2), (10, 10), (5, 20), (15, 5), (20, 15), (8, 14)])
    text = oc.concept_text(deck, cells)
    assert "PRODU2" not in text.split("SCHEDULE")[1]
    assert "'CP06' 'P' 9 15 9110 'OIL' 60 /" in text
    assert "'CP01' 3 3 2 4 'OPEN' 1* 1* 1 /" in text
    assert text.count("'CP*' 'OPEN' 'ORAT' 1500") == 2 and text.count("'CP*' 'OPEN' 'ORAT' 100 ") == 1
    assert "'INJE1' 'WATER' 'OPEN' 'RATE' 5000" in text
    assert all(key in text.split("SCHEDULE")[0] for key in oc.SUMMARY_KEYS)
    assert "RPTRST" not in text and str(oc.SPE9_DIR / "PERMVALUES.DATA") in text


def test_the_producer_rules_are_checked(deck):
    rules = oc.Rules()
    with pytest.raises(ValueError, match="outside 6 to 25"):
        oc.check_producers(deck, np.array([(1, 1), (5, 5)]), rules)
    with pytest.raises(ValueError, match="spacing"):
        oc.check_producers(deck, np.array([(1, 1), (2, 1), (8, 8), (12, 12), (16, 16), (4, 20)]), rules)
    with pytest.raises(ValueError, match="WELLDIMS"):
        oc.Rules(max_producers=30).check(deck)
    sampler = oc.Sampler(deck, rules)
    rng = np.random.default_rng(0)
    for _ in range(10):
        cells = sampler.random(rng)
        oc.check_producers(deck, cells, rules)
        oc.check_producers(deck, sampler.mutate(rng, cells), rules)


def test_npv_of_field_totals():
    totals = {"TIME": np.array([365.0, 730.0]), "FOPT": np.array([10.0, 30.0]), "FGPT": np.array([100.0, 100.0]),
              "FWPT": np.array([0.0, 5.0]), "FWIT": np.array([20.0, 40.0])}
    e = oc.Economics(oil_price=60, gas_price=2, water_cost=3, injection_cost=1, well_cost=10, discount_rate=0.1)
    first, second = 600 + 200 - 20, 1200 - 15 - 20
    assert oc.npv(totals, e, 2) == pytest.approx(first / 1.1 + second / 1.21 - 20)


def test_bad_uploads_are_refused(tmp_path):
    with pytest.raises(ValueError, match="zip"):
        oc.unpack_upload(b"not a zip", tmp_path)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        z.writestr("../evil.DATA", "RUNSPEC")
    with pytest.raises(ValueError, match="outside"):
        oc.unpack_upload(buffer.getvalue(), tmp_path)


def test_spe9_reproduces_the_stored_eclipse_run():
    result = oc.reproduce_spe9()
    assert result["reports"] == 91
    assert result["FOPR"] < 0.014 and result["FGOR"] < 0.003


def test_a_batch_runs_the_published_layout_and_resumes(deck):
    settings = oc.SearchSettings(n_initial=6, n_screen=100, n_top=1, generations=0, children=1, seed=2)
    events = list(oc.search_batch(deck, oc.Economics(), oc.Rules(), settings, "", runs=2, workers=2))
    kinds = [e.kind for e in events]
    assert kinds == ["published", "sample", "best", "state"]
    assert events[0].npv == pytest.approx(1142.9e6, rel=2e-3) and events[0].value == 25
    state = json.loads(events[-1].text)
    assert state["published"] == events[0].npv and len(state["evaluated"]) == 1 and events[-1].value == 0
    with pytest.raises(ValueError, match="other economics"):
        list(oc.search_batch(deck, oc.Economics(oil_price=70), oc.Rules(), settings, events[-1].text, runs=1))
