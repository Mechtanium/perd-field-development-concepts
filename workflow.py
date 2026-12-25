"""Field development concept screening as a PERD workflow.

The operations generate and rank waterflood concepts, the number and the
placement of injectors and producers, by their net present value (NPV). The
default engine is MiniRes, a 2D two-phase simulator, on the Egg benchmark model.
An optional mode runs OPM Flow on a 3D three-phase deck, with SPE9 as the sample.
The methods live in ``field_concepts.py`` and ``opm_concepts.py``.

Importing this module trains nothing, reads no data and imports no simulator.
"""

from __future__ import annotations

import asyncio
import json
import math
import tempfile
import threading
from pathlib import Path
from typing import Any, AsyncIterator, Iterator

from perd_worker import WorkflowData, WorkflowStreamOutput, workflow

from deck_files import deck_of, grid_of, wells_of


def _check(name: str, value: float, low: float, high: float) -> None:
    if not (isinstance(value, (int, float)) and math.isfinite(value) and low <= value <= high):
        raise ValueError(f"{name} must lie between {low} and {high}, not {value}.")


async def _from_thread(make: Any) -> AsyncIterator[Any]:
    """Run a blocking generator in a thread and pass on its items, so the worker stays responsive.

    ``make`` receives a function that answers ``True`` once the caller has cancelled the job.
    """
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[Any] = asyncio.Queue()
    cancelled = threading.Event()
    finished = object()

    def work() -> None:
        try:
            for item in make(cancelled.is_set):
                if cancelled.is_set():
                    return
                loop.call_soon_threadsafe(queue.put_nowait, item)
        finally:
            if not cancelled.is_set():
                loop.call_soon_threadsafe(queue.put_nowait, finished)

    task = asyncio.ensure_future(asyncio.to_thread(work))
    try:
        while (item := await queue.get()) is not finished:
            yield item
        await task  # raises the error of the thread, if any
    finally:
        cancelled.set()


def _row(e: Any) -> tuple:
    """A search event as a stream row, with the simulations grouped under one category."""
    simulated = e.kind in ("sample", "screen") or e.kind.startswith("refine")
    category = "simulation" if simulated else e.kind
    return category, int(e.step), float(e.npv), float(e.best), float(e.value), e.text, e.kind


def _grid(permeability_csv: str, cell_size: float, thickness: float, porosity: float) -> Any:
    import field_concepts as fc

    if not permeability_csv.strip():
        return fc.load_egg()
    return fc.read_permeability_csv(permeability_csv, cell_size, thickness, porosity)


def _economics(oil_price: float, water_cost: float, injection_cost: float, discount_rate: float, well_cost: float) -> Any:
    import field_concepts as fc

    economics = fc.Economics(oil_price, water_cost, injection_cost, discount_rate, well_cost)
    economics.check()
    return economics


def _controls(injection_rate: float, producer_bhp: float, years: float) -> Any:
    import field_concepts as fc

    controls = fc.Controls(injection_rate=injection_rate, producer_bhp=producer_bhp, years=years)
    controls.check()
    return controls


# ---------------------------------------------------------------------- MiniRes
@workflow.unary
async def egg_validation() -> str:
    """Run the published Egg layout in 2D and compare it with the 3D ECLIPSE 100 reference, as ``examples/egg.py`` does.

    The answer is JSON text with the RMS water-cut misfit and the mean relative
    oil-rate misfit per producer, the recovery after 3600 days in 2D and in 3D,
    and the run time. It takes about 3 seconds.
    """

    def work() -> str:
        import time

        import numpy as np

        import field_concepts as fc

        start = time.perf_counter()
        grid = fc.load_egg()
        controls = fc.Controls(years=3600 / 365)
        production = fc.simulate(grid, fc.published_layout(), controls)
        ref = fc.egg_reference()
        t, oil, water = production.time, production.oil, production.water
        cut = water / np.maximum(oil + water, 1e-12)
        ref_cut = ref["water"] / (ref["water"] + ref["oil"])
        keep = ref["time"] >= t[0]
        cut_at = np.column_stack([np.interp(ref["time"][keep], t, cut[:, j]) for j in range(4)])
        oil_at = np.column_stack([np.interp(ref["time"][keep], t, oil[:, j]) for j in range(4)])
        rms = np.sqrt(np.mean((cut_at - ref_cut[keep]) ** 2, axis=0))
        rel = np.abs(oil_at - ref["oil"][keep]).mean(0) / ref["oil"][keep].mean(0)
        ooip = grid.ooip(controls.initial_water)
        return json.dumps({
            "producers": ["PROD1", "PROD2", "PROD3", "PROD4"],
            "rms_water_cut": rms.round(4).tolist(),
            "mean_relative_oil_rate": rel.round(4).tolist(),
            "recovery_2d": round(float(oil.sum() * controls.step_days / ooip), 4),
            "recovery_3d": round(float(np.trapezoid(ref["oil"], ref["time"], axis=0).sum() / ooip), 4),
            "published": {"rms_water_cut": "within 0.01", "mean_relative_oil_rate": "4 to 6 %", "recovery_2d": 0.57, "recovery_3d": 0.59},
            "seconds": round(time.perf_counter() - start, 2),
        })

    return await asyncio.to_thread(work)


@workflow.unary
async def sample_inputs() -> str:
    """The Egg permeability grid and its published well list, as JSON text with two CSV texts.

    ``permeability_csv`` has one row per j and one column per i, in mD, with 0 for
    inactive cells. ``wells_csv`` has the columns name, type, i and j, with 1-based
    indices. Both are the formats that the other operations accept.
    """

    def work() -> str:
        import numpy as np

        import field_concepts as fc

        grid = fc.load_egg()
        perm = np.where(grid.active, grid.perm, 0.0).T
        rows = [",".join(f"{v:.1f}" for v in row) for row in perm]
        wells = ["name,type,i,j"]
        wells += [f"INJECT{n + 1},INJ,{i},{j}" for n, (i, j) in enumerate(fc.EGG_INJECTORS)]
        wells += [f"PROD{n + 1},PROD,{i},{j}" for n, (i, j) in enumerate(fc.EGG_PRODUCERS)]
        return json.dumps({"permeability_csv": "\n".join(rows), "wells_csv": "\n".join(wells)})

    return await asyncio.to_thread(work)


@workflow.output_stream
async def evaluate_layout(
    wells_csv: str = "",
    permeability_csv: str = "",
    cell_size: float = 8.0,
    thickness: float = 28.0,
    porosity: float = 0.2,
    oil_price: float = 126.0,
    water_cost: float = 19.0,
    injection_cost: float = 6.0,
    discount_rate: float = 0.10,
    well_cost: float = 0.0,
    injection_rate: float = 79.5,
    producer_bhp: float = 395.0,
    years: float = 10.0,
    permeability_data: WorkflowData = None,
    wells_data: WorkflowData = None,
) -> WorkflowStreamOutput[str, float, float, float, float]:
    """Simulate one layout with MiniRes and price it.

    ``wells_csv`` has the columns name, type (INJ or PROD), i and j, with 1-based
    cell indices. Empty, it stands for the published Egg layout. An empty
    ``permeability_csv`` stands for the Egg grid, and ``cell_size`` (m),
    ``thickness`` (m) and ``porosity`` apply to an uploaded grid only. Prices and
    costs are in USD per m³, and ``injection_rate`` is in m³/day per injector.

    The answers are ``("rate", day, oil, water produced, water injected)`` in
    m³/day per report step, then ``("npv", NPV in USD, recovery, 0, 0)``.

    ``permeability_data`` is a grid from PERD's file manager, a list of rows with one permeability per i, and takes the place of ``permeability_csv``.

    ``wells_data`` is a file with the same columns from PERD's file manager and takes the place of ``wells_csv``.
    """
    wells_csv = await asyncio.to_thread(wells_of, wells_csv, wells_data)
    permeability_csv = await asyncio.to_thread(grid_of, permeability_csv, permeability_data)
    economics = _economics(oil_price, water_cost, injection_cost, discount_rate, well_cost)
    controls = _controls(injection_rate, producer_bhp, years)

    def work(stop: Any) -> Iterator[tuple]:
        import field_concepts as fc

        grid = _grid(permeability_csv, cell_size, thickness, porosity)
        if permeability_csv.strip() and not wells_csv.strip():
            raise ValueError("An uploaded permeability grid needs a well list. Give wells_csv with name, type, i and j.")
        layout = fc.read_wells_csv(wells_csv, grid) if wells_csv.strip() else fc.published_layout()
        production = fc.simulate(grid, layout, controls)
        for k, day in enumerate(production.time):
            yield "rate", float(day), float(production.oil[k].sum()), float(production.water[k].sum()), float(production.injected[k])
        yield "npv", fc.npv(production, economics, len(layout.wells)), production.recovery, 0.0, 0.0

    async for row in _from_thread(work):
        yield row


@workflow.output_stream
async def search_concepts(
    permeability_csv: str = "",
    wells_csv: str = "",
    cell_size: float = 8.0,
    thickness: float = 28.0,
    porosity: float = 0.2,
    n_injectors: int = 8,
    n_producers: int = 4,
    min_spacing: float = 10.0,
    min_boundary: float = 1.0,
    oil_price: float = 126.0,
    water_cost: float = 19.0,
    injection_cost: float = 6.0,
    discount_rate: float = 0.10,
    well_cost: float = 0.0,
    injection_rate: float = 79.5,
    producer_bhp: float = 395.0,
    years: float = 10.0,
    n_initial: int = 60,
    n_screen: int = 3000,
    n_top: int = 8,
    generations: int = 3,
    children: int = 6,
    seed: int = 1,
    workers: int = 2,
    permeability_data: WorkflowData = None,
    wells_data: WorkflowData = None,
) -> WorkflowStreamOutput[str, int, float, float, float, str, str]:
    """Generate, screen and refine waterflood concepts with MiniRes, and rank them by NPV.

    The search simulates the reference layout (``wells_csv``, or the published
    Egg layout when both CSV texts are empty) and ``n_initial`` random layouts.
    It then compares a mean predictor, a ridge model and a kernel ridge model on
    layout features by cross-validation and on held-out layouts. The better of
    the two ridge models screens ``n_screen`` random layouts, the ``n_top`` best
    are simulated, and ``generations`` rounds of mutation refine the best.
    Layouts keep ``min_spacing`` cells between wells and ``min_boundary`` cells
    from the boundary. The defaults take about two minutes on two cores.

    The answers are ``(category, step, NPV, best NPV, value, text, stage)`` with NPVs in USD.

    - ``("published", 0, NPV, NPV, 0, layout, "published")`` for the reference layout
    - ``("simulation", simulations, NPV, best, predicted NPV, layout, stage)`` with the stage ``sample``, ``screen`` or ``refine N``
    - ``("surrogate", rank, CV RMSE, held-out RMSE, held-out R², scores as JSON, "surrogate")``
    - ``("best", simulations, NPV, NPV, 0, layout, "best")`` at the end

    Layouts are JSON text with 1-based ``injectors`` and ``producers`` cells.

    ``permeability_data`` is a grid from PERD's file manager, a list of rows with one permeability per i, and takes the place of ``permeability_csv``.

    ``wells_data`` is a file with the same columns from PERD's file manager and takes the place of ``wells_csv``.
    """
    wells_csv = await asyncio.to_thread(wells_of, wells_csv, wells_data)
    permeability_csv = await asyncio.to_thread(grid_of, permeability_csv, permeability_data)
    limits = dict(n_injectors=(n_injectors, 1, 30), n_producers=(n_producers, 1, 30), workers=(workers, 1, 8))
    for name, (value, low, high) in limits.items():
        _check(name, value, low, high)
    economics = _economics(oil_price, water_cost, injection_cost, discount_rate, well_cost)
    controls = _controls(injection_rate, producer_bhp, years)

    def work(stop: Any) -> Iterator[tuple]:
        import field_concepts as fc

        grid = _grid(permeability_csv, cell_size, thickness, porosity)
        rules = fc.Rules(min_spacing, min_boundary)
        settings = fc.SearchSettings(n_injectors, n_producers, n_initial, n_screen, n_top, generations, children, seed)
        settings.check()
        if wells_csv.strip():
            reference = fc.read_wells_csv(wells_csv, grid)
        else:
            reference = fc.published_layout() if not permeability_csv.strip() else None
        for e in fc.search(grid, controls, economics, rules, settings, reference, workers, stop):
            yield _row(e)

    async for row in _from_thread(work):
        yield row


# ---------------------------------------------------------------------- OPM Flow
@workflow.unary
async def opm_validation() -> str:
    """Run the bundled SPE9_REF.DATA with OPM Flow and compare FOPR and FGOR with the stored ECLIPSE run.

    The answer is JSON text with the mean relative difference of the two rates
    at the common report times. It takes about 15 seconds.
    """

    def work() -> str:
        import time

        import opm_concepts as oc

        start = time.perf_counter()
        result = oc.reproduce_spe9()
        result["seconds"] = round(time.perf_counter() - start, 1)
        result["published"] = {"FOPR": "within 1.4 %", "FGOR": "within 0.3 %"}
        return json.dumps(result)

    return await asyncio.to_thread(work)


@workflow.output_stream
async def opm_search(
    deck_zip: bytes = b"",
    state: str = "",
    runs: int = 12,
    min_producers: int = 6,
    max_producers: int = 25,
    min_spacing: float = 2.0,
    oil_price: float = 60.0,
    gas_price: float = 2.5,
    water_cost: float = 3.0,
    injection_cost: float = 1.0,
    well_cost: float = 4e6,
    discount_rate: float = 0.10,
    n_initial: int = 24,
    n_screen: int = 3000,
    n_top: int = 8,
    generations: int = 3,
    children: int = 6,
    seed: int = 1,
    workers: int = 2,
    deck_data: WorkflowData = None,
) -> WorkflowStreamOutput[str, int, float, float, float, str, str]:
    """Continue a concept search on a 3D three-phase deck with OPM Flow, by at most ``runs`` simulations.

    ``deck_zip`` is a zip file with one ECLIPSE deck (.DATA) and its include
    files. Empty, it stands for the bundled SPE9 deck. The injectors of the deck
    stay, and concepts place ``min_producers`` to ``max_producers`` producers
    freely, with the completion layers and the controls of the deck's first
    producer. Prices are in USD per bbl and per Mscf, and ``well_cost`` in USD
    per well, injectors included.

    ``state`` is the JSON text of the last ``("state", ...)`` answer. Empty, it
    starts a new search. One SPE9 run takes about 14 seconds, so 12 runs take
    about two minutes on two cores, and a whole search of 51 runs takes five calls.

    The answers are the rows of ``search_concepts``, with the producer count as
    the value of ``published`` and ``best`` and layouts as JSON lists of 1-based
    ``[i, j]`` cells, then ``("state", simulations, published NPV, best NPV,
    1 if finished else 0, state JSON, "state")``.

    ``deck_data`` is a deck from the file manager, an object whose ``files`` hold the texts by their paths, and takes the place of ``deck_zip``.
    """
    deck_zip = await asyncio.to_thread(deck_of, deck_zip, deck_data)
    _check("runs", runs, 1, 60)
    _check("workers", workers, 1, 8)
    if len(deck_zip) > 100 * 2**20:
        raise ValueError("deck_zip is larger than 100 MB. Leave the result files out of the zip.")

    def work(stop: Any) -> Iterator[tuple]:
        import opm_concepts as oc

        economics = oc.Economics(oil_price, gas_price, water_cost, injection_cost, well_cost, discount_rate)
        rules = oc.Rules(min_producers, max_producers, min_spacing)
        settings = oc.SearchSettings(n_initial, n_screen, n_top, generations, children, seed)
        with tempfile.TemporaryDirectory(prefix="deck_") as folder:
            if deck_zip:
                name = oc.unpack_upload(deck_zip, Path(folder))
                deck = oc.load_deck(Path(folder) / Path(name).parent, Path(name).name)
            else:
                deck = oc.spe9()
            for e in oc.search_batch(deck, economics, rules, settings, state, runs, workers, stop):
                yield _row(e)

    async for row in _from_thread(work):
        yield row
