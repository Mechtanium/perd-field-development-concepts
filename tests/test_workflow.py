"""Tests of the PERD operations in workflow.py and of the page."""

import asyncio
import json

import pytest
from perd_worker.compiler import compile_contract

import workflow


def collect(stream):
    async def run():
        return [item async for item in stream]

    return asyncio.run(run())


def test_the_operations_compile():
    assert compile_contract("field_development_concept_screening", workflow.workflow) is not None
    assert sorted(workflow.workflow.ops) == [
        "egg_validation", "evaluate_layout", "opm_search", "opm_validation", "sample_inputs", "search_concepts",
    ]


def test_egg_validation_reproduces_the_published_misfits():
    result = json.loads(asyncio.run(workflow.egg_validation()))
    assert all(0.008 < v < 0.0125 for v in result["rms_water_cut"])
    assert all(0.03 < v < 0.06 for v in result["mean_relative_oil_rate"])
    assert result["recovery_2d"] == pytest.approx(0.572, abs=1e-3)
    assert result["recovery_3d"] == pytest.approx(0.590, abs=1e-3)


def test_sample_inputs_round_trip_through_evaluate_layout():
    files = json.loads(asyncio.run(workflow.sample_inputs()))
    rows = collect(workflow.evaluate_layout(
        wells_csv=files["wells_csv"], permeability_csv=files["permeability_csv"], thickness=28.0, years=1.0,
    ))
    egg = collect(workflow.evaluate_layout(years=1.0))
    types = workflow.workflow.ops["evaluate_layout"].output_item_types
    assert all(tuple(type(v) for v in row) == types for row in rows)
    assert [r[0] for r in rows] == ["rate"] * 12 + ["npv"]
    # The CSV grid has a uniform porosity of 0.2, the Egg grid a column average, so the two differ a little.
    assert rows[-1][1] == pytest.approx(egg[-1][1], rel=0.1)


def test_search_concepts_streams_typed_rows():
    rows = collect(workflow.search_concepts(
        years=1.0, n_initial=10, n_screen=30, n_top=1, generations=1, children=1, workers=1, seed=5,
    ))
    types = workflow.workflow.ops["search_concepts"].output_item_types
    assert all(tuple(type(v) for v in row) == types for row in rows)
    categories = [r[0] for r in rows]
    assert categories[0] == "published" and categories[-1] == "best"
    assert categories.count("simulation") == 12 and categories.count("surrogate") == 3
    assert {r[6] for r in rows if r[0] == "simulation"} == {"sample", "screen", "refine 1"}


@pytest.mark.parametrize(
    "call, message",
    [
        (lambda: workflow.evaluate_layout(discount_rate=2.0), "discount_rate"),
        (lambda: workflow.evaluate_layout(years=100.0), "years"),
        (lambda: workflow.evaluate_layout(producer_bhp=500.0), "producer_bhp"),
        (lambda: workflow.evaluate_layout(permeability_csv="1,2,3,4,5\n" * 5), "needs a well list"),
        (lambda: workflow.evaluate_layout(wells_csv="I1,INJ,1,1\nP1,PROD,30,30"), "inactive"),
        (lambda: workflow.search_concepts(n_injectors=0), "n_injectors"),
        (lambda: workflow.search_concepts(n_initial=2), "n_initial"),
        (lambda: workflow.search_concepts(min_spacing=-1.0), "min_spacing"),
        (lambda: workflow.opm_search(runs=0), "runs"),
        (lambda: workflow.opm_search(min_producers=9, max_producers=8), "min_producers"),
        (lambda: workflow.opm_search(deck_zip=b"nonsense"), "zip"),
        (lambda: workflow.opm_search(state='{"deck": "x"}'), "other deck"),
    ],
)
def test_bad_arguments_are_refused(call, message):
    with pytest.raises(ValueError, match=message):
        collect(call())


def test_an_error_in_the_thread_reaches_the_caller():
    with pytest.raises(ValueError, match="do not fit"):
        collect(workflow.search_concepts(n_injectors=30, n_producers=30, min_spacing=30.0, years=0.25))


@pytest.mark.parametrize("engine", ["MiniRes 2D (Egg model)", "OPM Flow 3D (SPE9 deck)"])
def test_the_page_renders_for_both_simulators(engine):
    from perdlit._runs import RunTable
    from perdlit._script import ScriptRunner, Session

    session = Session(id="test")
    session.values["k_engine"] = engine
    tree = ScriptRunner("page").run(session, RunTable()).tree()
    text = json.dumps(tree)
    assert '"type": "error"' not in text
    assert ("Start the search" in text) == engine.startswith("OPM")
