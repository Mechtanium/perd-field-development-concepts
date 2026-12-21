"""Tests of the MiniRes concept method in field_concepts.py."""

import json

import numpy as np
import pytest

import field_concepts as fc


@pytest.fixture(scope="module")
def egg():
    return fc.load_egg()


def test_the_egg_grid_is_the_flattened_deck(egg):
    assert egg.shape == (60, 60)
    assert egg.active.sum() == 2715
    assert egg.thickness == 28.0 and egg.cell_size == 8.0
    assert 50 < egg.perm[egg.active].min() < egg.perm[egg.active].max() < 7000


def test_the_published_layout_keeps_the_default_rules(egg):
    layout = fc.published_layout()
    assert len(layout.injectors) == 8 and len(layout.producers) == 4
    fc.check_layout(egg, layout, fc.Rules())
    assert fc.Layout.from_json(layout.to_json()).key() == layout.key()


def test_the_published_layout_reproduces_examples_egg(egg):
    """The recovery after 3600 days is 0.572 in examples/egg.py, and the NPV over 10 years is recorded here."""
    production = fc.simulate(egg, fc.published_layout(), fc.Controls(years=3600 / 365))
    assert production.recovery == pytest.approx(0.5716, abs=5e-4)
    ten_years = fc.simulate(egg, fc.published_layout(), fc.Controls())
    assert fc.npv(ten_years, fc.Economics(), 12) == pytest.approx(23.04e6, rel=2e-3)


def test_npv_discounts_the_cash_at_the_end_of_the_steps():
    production = fc.Production(
        time=np.array([365.0, 730.0]), oil=np.array([[1.0], [1.0]]), water=np.array([[0.5], [0.5]]),
        injected=np.array([2.0, 2.0]), recovery=0.0,
    )
    economics = fc.Economics(oil_price=100, water_cost=10, injection_cost=1, discount_rate=0.1, well_cost=50)
    cash = 365 * (100 - 5 - 2)
    assert fc.npv(production, economics, 3) == pytest.approx(cash / 1.1 + cash / 1.21 - 150)


def test_random_and_mutated_layouts_keep_the_rules(egg):
    rules = fc.Rules(min_spacing=8, min_boundary=2)
    sampler = fc.Sampler(egg, rules, 5, 3)
    rng = np.random.default_rng(0)
    for _ in range(20):
        layout = sampler.random(rng)
        fc.check_layout(egg, layout, rules)
        child = sampler.mutate(rng, layout)
        fc.check_layout(egg, child, rules)
        assert child.key() != layout.key()


def test_too_many_wells_are_refused(egg):
    with pytest.raises(ValueError, match="do not fit"):
        fc.Sampler(egg, fc.Rules(min_spacing=40), 10, 10).random(np.random.default_rng(0), tries=3)


def test_the_features_have_names_and_respond_to_the_layout(egg):
    featurize = fc.Featurizer(egg)
    rng = np.random.default_rng(1)
    sampler = fc.Sampler(egg, fc.Rules(), 8, 4)
    X = featurize.many([sampler.random(rng) for _ in range(10)])
    assert X.shape == (10, len(fc.FEATURE_NAMES))
    assert np.isfinite(X).all() and (X.std(0) > 0).all()


def test_the_ridge_models_learn_a_smooth_function_and_the_mean_does_not():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(80, 4))
    y = 3 * X[:, 0] - 2 * X[:, 1] + 0.05 * rng.normal(size=80)
    scores = {s.model: s for s in fc.compare_surrogates(X, y, seed=0)}
    assert scores["ridge"].test_r2 > 0.98 and scores["kernel ridge"].test_r2 > 0.8
    assert scores["mean"].test_r2 < 0.1
    assert scores["ridge"].cv_rmse < scores["mean"].cv_rmse


def test_a_short_search_streams_its_stages(egg):
    settings = fc.SearchSettings(n_initial=10, n_screen=40, n_top=2, generations=1, children=2, seed=3)
    events = list(fc.search(egg, fc.Controls(years=1), fc.Economics(), fc.Rules(), settings, fc.published_layout()))
    kinds = [e.kind for e in events]
    assert kinds[0] == "published" and kinds[-1] == "best"
    assert kinds.count("sample") == 10 and kinds.count("screen") == 2 and kinds.count("refine 1") == 2
    assert kinds.count("surrogate") == 3
    simulated = [e for e in events if e.kind in ("sample", "screen", "refine 1")]
    assert events[-1].npv == max(e.npv for e in simulated)
    assert events[-1].step == settings.simulations - 1
    layout = fc.Layout.from_json(events[-1].text)
    fc.check_layout(egg, layout, fc.Rules())


@pytest.mark.parametrize(
    "text, message",
    [
        ("", "empty"),
        ("1,2\n3", "differ in length"),
        ("a,b\n1,2", "not a number"),
        ("1,2,3\n4,5,6", "at least 5"),
    ],
)
def test_bad_permeability_csv_is_refused(text, message):
    with pytest.raises(ValueError, match=message):
        fc.read_permeability_csv(text, 10, 10, 0.2)


def test_an_uploaded_grid_and_well_list_are_read():
    text = "\n".join(",".join(["100"] * 12) for _ in range(10))
    grid = fc.read_permeability_csv(text, 10, 5, 0.25)
    assert grid.shape == (12, 10) and grid.active.all()
    layout = fc.read_wells_csv("name,type,i,j\nI1,INJ,1,1\nP1,PROD,12,10\n", grid)
    assert layout.injectors.tolist() == [[0, 0]] and layout.producers.tolist() == [[11, 9]]
    with pytest.raises(ValueError, match="INJ or PROD"):
        fc.read_wells_csv("I1,WELL,1,1", grid)
    with pytest.raises(ValueError, match="outside"):
        fc.read_wells_csv("I1,INJ,1,1\nP1,PROD,13,1", grid)
