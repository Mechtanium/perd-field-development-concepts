"""The page of the field development concept workflow.

The sidebar holds the reservoir, the economics and the search settings. The
Concept search tab runs ``search_concepts`` with MiniRes, or ``opm_search`` in
batches with OPM Flow, and shows the best concept beside the published layout
and the best random layout. The other tabs evaluate one layout and repeat the
validation runs.
"""

import json

import perdlit as pl

from deck_files import grid_rows
from user_files import json_text, records_of
from workflow import egg_validation, evaluate_layout, opm_search, opm_validation, sample_inputs, search_concepts

state = pl.session_state
MINIRES, OPM = "MiniRes 2D (Egg model)", "OPM Flow 3D (SPE9 deck)"


def run_line(run: pl.Run, idle: str) -> None:
    """The state of a run in words."""
    if run.state == "running":
        pl.caption("Running. The results fill in as the simulations finish.")
    elif run.state == "error":
        pl.markdown(f"**The run failed.** `{run.error}`")
    elif run.state == "done" and run.started_at and run.finished_at:
        pl.caption(f"Finished in {run.finished_at - run.started_at:.0f} s.")
    elif run.state == "detached":
        pl.caption("The page restarted during this run. Run it again for its results.")
    else:
        pl.caption(idle)


def rows_of(run: pl.Run, kind: str) -> list:
    return [row for row in run.outputs if isinstance(row, (list, tuple)) and row[0] == kind]


def egg_map(layouts: list) -> None:
    """The Egg permeability with the wells of the given layouts as markers."""
    import numpy as np

    import field_concepts as fc

    grid = fc.load_egg()
    values = np.where(grid.active, np.log10(grid.perm), np.nan).T
    markers = []
    for prefix, text in layouts:
        layout = json.loads(text)
        markers += [{"i": i, "j": j, "label": f"{prefix} I{n + 1}"} for n, (i, j) in enumerate(layout["injectors"])]
        markers += [{"i": i, "j": j, "label": f"{prefix} P{n + 1}"} for n, (i, j) in enumerate(layout["producers"])]
    pl.map2d(
        grid.shape[0], grid.shape[1], values=values.tolist(), markers=markers, legend="log10 K (mD)",
        label="Egg model, vertically averaged permeability", key="egg_map", height=380,
    )


# --------------------------------------------------------------------- sidebar
with pl.sidebar:
    pl.header("Reservoir")
    engine = pl.radio("Simulator", [MINIRES, OPM], key="engine")
    grid_file, well_file, deck_file = None, None, None
    cell_size, thickness, porosity = 8.0, 28.0, 0.2
    if engine == MINIRES:
        source = pl.radio("Grid", ["Egg model", "My file"], key="source")
        if source == "My file":
            grid_file = pl.get_data(
                "Permeability grid", type="json", key="grid_file",
                help="A list of rows, one per j, with one permeability in mD per i. Zero or null marks an inactive cell. tools/to_json.py in the workflow's repository makes one from a CSV file.",
            )
            cell_size = pl.number_input("Cell size (m)", 0.1, 10000.0, 8.0, 1.0, key="cell_size")
            thickness = pl.number_input("Thickness (m)", 0.1, 10000.0, 28.0, 1.0, key="thickness")
            porosity = pl.number_input("Porosity", 0.01, 0.99, 0.2, 0.01, key="porosity")
        well_file = pl.get_data(
            "Well list (optional)", type="json", key="well_file",
            help="A list of records with the fields name, type (INJ or PROD), i and j, 1-based. Without a file, the published Egg layout is used. tools/to_json.py in the workflow's repository makes one from a CSV file.",
        )
        pl.header("Economics")
        oil_price = pl.number_input("Oil price (USD/m³)", 0.0, 10000.0, 126.0, 1.0, key="oil_price")
        water_cost = pl.number_input("Produced water cost (USD/m³)", 0.0, 1000.0, 19.0, 1.0, key="water_cost")
        injection_cost = pl.number_input("Injected water cost (USD/m³)", 0.0, 1000.0, 6.0, 1.0, key="injection_cost")
        discount_rate = pl.number_input("Discount rate per year", 0.0, 1.0, 0.10, 0.01, key="discount_rate")
        well_cost = pl.number_input("Cost per well (USD)", 0.0, 1e9, 0.0, 1e5, key="well_cost")
        years = pl.number_input("Years", 0.25, 30.0, 10.0, 1.0, key="years")
        pl.header("Concepts")
        n_injectors = pl.number_input("Injectors", 1, 30, 8, 1, key="n_injectors")
        n_producers = pl.number_input("Producers", 1, 30, 4, 1, key="n_producers")
        min_spacing = pl.number_input("Minimum well spacing (cells)", 0.0, 100.0, 10.0, 1.0, key="min_spacing")
        min_boundary = pl.number_input("Minimum distance to the boundary (cells)", 0.0, 100.0, 1.0, 1.0, key="min_boundary")
        with pl.expander("Search"):
            n_initial = pl.number_input("Random layouts, simulated", 10, 400, 60, 5, key="n_initial")
            n_screen = pl.number_input("Random layouts, screened by the surrogate", 0, 50000, 3000, 500, key="n_screen")
            n_top = pl.number_input("Screened layouts, simulated", 0, 100, 8, 1, key="n_top")
            generations = pl.number_input("Refinement rounds", 0, 20, 3, 1, key="generations")
            children = pl.number_input("Simulations per round", 1, 50, 6, 1, key="children")
            seed = pl.number_input("Random seed", 0, 2**31 - 1, 1, 1, key="seed")
    else:
        deck_file = pl.get_data(
            "Deck (optional)", type="reservoir-data", key="deck_file",
            help="One three-phase ECLIPSE .DATA file and its include files. Without a file, the bundled SPE9 deck is used. tools/to_json.py in the workflow's repository makes one from a zip file.",
        )
        pl.header("Economics")
        o_oil = pl.number_input("Oil price (USD/bbl)", 0.0, 1000.0, 60.0, 1.0, key="o_oil")
        o_gas = pl.number_input("Gas price (USD/Mscf)", 0.0, 100.0, 2.5, 0.1, key="o_gas")
        o_water = pl.number_input("Produced water cost (USD/bbl)", 0.0, 100.0, 3.0, 0.5, key="o_water")
        o_inj = pl.number_input("Injected water cost (USD/bbl)", 0.0, 100.0, 1.0, 0.5, key="o_inj")
        o_well = pl.number_input("Cost per well (USD)", 0.0, 1e9, 4e6, 1e5, key="o_well")
        o_rate = pl.number_input("Discount rate per year", 0.0, 1.0, 0.10, 0.01, key="o_rate")
        pl.header("Concepts")
        o_min = pl.number_input("Fewest producers", 1, 100, 6, 1, key="o_min")
        o_max = pl.number_input("Most producers", 1, 100, 25, 1, key="o_max")
        o_spacing = pl.number_input("Minimum well spacing (cells)", 0.0, 50.0, 2.0, 1.0, key="o_spacing")
        o_runs = pl.number_input("Simulations per batch", 1, 60, 12, 1, key="o_runs")
        o_seed = pl.number_input("Random seed", 0, 2**31 - 1, 1, 1, key="o_seed")

# ------------------------------------------------------------------------ page
pl.title("Field development concept screening")
pl.markdown(
    "Waterflood concepts, the placement of injectors and producers, ranked by **net present value**. Random layouts "
    "are simulated, a surrogate model on layout features screens thousands more, and a short evolutionary search refines "
    "the best. The published layout of the model and the best random layout are the benchmarks."
)
# The files, for the operations that read them.
own = {**({} if grid_file is None else {"permeability_data": grid_file}), **({} if well_file is None else {"wells_data": well_file})}
search_tab, single_tab, check_tab = pl.tabs(["Concept search", "Evaluate a layout", "Validation"], key="tabs")

with search_tab:
    if engine == MINIRES:
        run = pl.button(
            "Search concepts",
            callable=search_concepts,
            kwargs={
                **own, "cell_size": cell_size,
                "thickness": thickness, "porosity": porosity, "n_injectors": n_injectors, "n_producers": n_producers,
                "min_spacing": min_spacing, "min_boundary": min_boundary, "oil_price": oil_price,
                "water_cost": water_cost, "injection_cost": injection_cost, "discount_rate": discount_rate,
                "well_cost": well_cost, "years": years, "n_initial": n_initial, "n_screen": n_screen, "n_top": n_top,
                "generations": generations, "children": children, "seed": seed,
            },
            key="search",
            deadline_s=3600,
        )
        total = 1 + n_initial + n_top + generations * children
        run_line(run, f"The default search runs 87 simulations of 2.6 s each and takes about two minutes on two cores. This one runs {total}.")
        pl.progress(run, total=total - 1, field=1, where=(0, "simulation"))
        a, b, c = pl.columns(3)
        simulated = rows_of(run, "simulation")
        a.metric("Best concept NPV (MUSD)", max(r[2] for r in simulated) / 1e6 if simulated else None, fmt=".2f")
        published = rows_of(run, "published")
        b.metric("Published layout NPV (MUSD)", published[0][2] / 1e6 if published else None, fmt=".2f")
        samples = [r for r in simulated if r[6] == "sample"]
        c.metric("Best random layout NPV (MUSD)", max(r[2] for r in samples) / 1e6 if samples else None, fmt=".2f")
        pl.caption(
            "On the Egg model with the defaults, three seeds gave 24.6 to 25.0 MUSD for the best concept, 23.04 MUSD for the "
            "published layout and 23.8 to 24.7 MUSD for the best of 60 random layouts."
        )
        pl.line_chart(
            run, x=1, y=[2, 3], where=(0, "simulation"),
            labels=["Simulation", "NPV (USD)"], legend=["Layout", "Best so far"], key="npv_chart",
        )
        pl.subheader("Surrogate models")
        pl.feed(
            run, fields=[5], labels=["Scores (USD), cross-validated and on held-out layouts"], where=(0, "surrogate"),
            height=150, key="surrogates", empty="The scores appear after the random layouts.",
        )
        pl.caption(
            "The mean predictor is the benchmark of the surrogates. On the Egg model the surrogates explain only a small part "
            "of the NPV differences, and on held-out layouts they beat the mean in two of three seeds."
        )
        best = rows_of(run, "best")
        if grid_file is None:
            shown = [("published", published[0][5])] if published else []
            if best:
                shown.append(("best", best[0][5]))
            egg_map(shown)
        if best:
            pl.json(json.loads(best[0][5]))
        pl.feed(
            run, fields=[6, 1, 2, 4, 5], labels=["Stage", "Simulation", "NPV (USD)", "Predicted (USD)", "Layout"],
            where=(0, "simulation"), newest_first=True, key="layouts",
        )
    else:
        saved = state.get("opm_state", "")
        if pl.action("Start a new search", icon="refresh", key="reset"):
            state["opm_state"] = ""
            saved = ""
        batch = pl.button(
            "Run the next batch" if saved else "Start the search",
            callable=opm_search,
            kwargs={
                **({} if deck_file is None else {"deck_data": deck_file}), "state": saved, "runs": o_runs, "min_producers": o_min, "max_producers": o_max,
                "min_spacing": o_spacing, "oil_price": o_oil, "gas_price": o_gas, "water_cost": o_water,
                "injection_cost": o_inj, "well_cost": o_well, "discount_rate": o_rate, "seed": o_seed,
            },
            key="opm_batch",
            deadline_s=1800,
        )
        run_line(batch, "One SPE9 run takes about 14 seconds. A batch of 12 takes about two minutes on two cores, and a whole search of 51 runs five batches.")
        finals = rows_of(batch, "state")
        if batch.state == "done" and finals and finals[-1][5] != saved:
            state["opm_state"] = finals[-1][5]
            pl.rerun()
        if saved:
            progress = json.loads(saved)
            values = [v for _, v in progress["evaluated"]]
            a, b, c = pl.columns(3)
            a.metric("Best concept NPV (MUSD)", max(values) / 1e6 if values else None, fmt=".0f")
            b.metric("Published layout NPV (MUSD)", (progress["published"] or 0) / 1e6, fmt=".0f")
            c.metric("Simulations", len(values) + 1)
            pl.line_chart([(n + 1, v / 1e6) for n, v in enumerate(values)], labels=["Simulation", "NPV (MUSD)"], key="opm_chart")
        pl.caption(
            "On SPE9 with the defaults, three seeds of 50 concepts gave 1,120 to 1,163 MUSD for the best concept against "
            "1,143 MUSD for the published 25-producer layout, and 945 to 993 MUSD for the best of 24 random layouts."
        )
        pl.feed(
            batch, fields=[6, 1, 2, 4, 5], labels=["Stage", "Simulation", "NPV (USD)", "Predicted (USD)", "Producer cells"],
            where=(0, "simulation"), newest_first=True, key="opm_feed",
        )

with single_tab:
    if engine == MINIRES:
        one = pl.button(
            "Simulate the layout",
            callable=evaluate_layout,
            kwargs={
                **own, "cell_size": cell_size,
                "thickness": thickness, "porosity": porosity, "oil_price": oil_price, "water_cost": water_cost,
                "injection_cost": injection_cost, "discount_rate": discount_rate, "well_cost": well_cost, "years": years,
            },
            key="evaluate",
        )
        run_line(one, "One simulation of 10 years on the Egg model takes about 3 seconds.")
        a, b = pl.columns(2)
        a.metric("NPV (MUSD)", one.last[1] / 1e6 if one.outputs and one.last[0] == "npv" else None, fmt=".2f")
        b.metric("Recovery of the oil in place", one.last[2] if one.outputs and one.last[0] == "npv" else None, fmt=".3f")
        pl.line_chart(
            one, x=1, y=[2, 3, 4], where=(0, "rate"), labels=["Day", "m³/day"],
            legend=["Oil", "Produced water", "Injected water"], key="rates",
        )
        formats = pl.button("Get the sample input files", callable=sample_inputs, key="samples", type="secondary")
        if formats.state == "done" and formats.result:
            files = json.loads(formats.result)
            pl.download("Egg permeability (JSON)", lambda: json_text(grid_rows(files["permeability_csv"])).encode(), filename="egg_permeability.json", mime="application/json", key="dl_perm")
            pl.download("Egg wells (JSON)", lambda: json_text(records_of(files["wells_csv"])).encode(), filename="egg_wells.json", mime="application/json", key="dl_wells")
    else:
        pl.markdown("The OPM mode evaluates layouts within the concept search. The published layout of the deck is always its first simulation.")

with check_tab:
    a, b = pl.columns(2)
    with a:
        pl.subheader("MiniRes against ECLIPSE 100 on the Egg model")
        egg = pl.button("Run the Egg check", callable=egg_validation, key="egg_check", type="secondary")
        run_line(egg, "About 3 seconds. Published: water-cut RMS within 0.01, oil rates within 4 to 6 %, recovery 0.57 against 0.59.")
        if egg.state == "done" and egg.result:
            pl.json(json.loads(egg.result))
    with b:
        pl.subheader("OPM Flow against ECLIPSE on SPE9")
        spe9 = pl.button("Run the SPE9 check", callable=opm_validation, key="spe9_check", type="secondary")
        run_line(spe9, "About 15 seconds. Published: FOPR within 1.4 %, gas-oil ratio within 0.3 %.")
        if spe9.state == "done" and spe9.result:
            pl.json(json.loads(spe9.result))
    pl.caption(
        "Egg model data by Jansen et al. (2014), TU Delft, under the 4TU General Terms of Use. SPE9 deck from OPM/opm-tests. "
        "Simulator MiniRes by Patrick N. Raanes, MIT licence."
    )
