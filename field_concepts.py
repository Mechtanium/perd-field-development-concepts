"""Field development concepts for a waterflood, generated, scored by NPV and ranked.

A concept is the number and the placement of the injectors and the producers on a
2D reservoir grid. The MiniRes simulator (``minires``) runs the waterflood of a
concept, and the net present value (NPV) of its oil and water volumes scores it.
A cheap surrogate model on features of the layout screens thousands of random
concepts, and a short evolutionary search refines the best of them with full
simulations.

The bundled sample is realization 1 of the Egg benchmark model (Jansen et al.,
2014), flattened to 2D as in ``examples/egg.py``. The module needs numpy, scipy
and minires, and it does not need PERD.

The NPV of a concept is

.. math::

    \\mathrm{NPV} = \\sum_{k=1}^{N} \\frac{\\Delta t \\, (p_o q_{o,k} - c_w q_{w,k} - c_i q_{i,k})}{(1 + r)^{t_k / 365}} - c_{well} \\, n_{wells}

where:

- :math:`q_{o,k}`, :math:`q_{w,k}` and :math:`q_{i,k}` are the oil production, the water production and the water injection of step :math:`k` in m³/day
- :math:`p_o` is the oil price, and :math:`c_w` and :math:`c_i` are the costs of produced and injected water, in USD per m³
- :math:`r` is the yearly discount rate, :math:`t_k` the end of step :math:`k` in days and :math:`\\Delta t` the step length in days
- :math:`c_{well}` is the cost of a well and :math:`n_{wells}` the number of wells
"""

from __future__ import annotations

import json
import math
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import asdict, dataclass, field
from multiprocessing import get_context
from pathlib import Path
from typing import Callable, Iterator

import numpy as np

HERE = Path(__file__).resolve().parent
EGG_FILE = HERE / "examples" / "egg.npz"

# The published Egg layout, from the WELSPECS of the deck, as 1-based (i, j).
EGG_INJECTORS = [(5, 57), (30, 53), (2, 35), (27, 29), (50, 35), (8, 9), (32, 2), (57, 6)]
EGG_PRODUCERS = [(16, 43), (35, 40), (23, 16), (43, 18)]

# Darcy's constant for m, day, bar, mD and cP, as in examples/egg.py.
CDARCY = 86400 * 9.869233e-16 * 1e5 / 1e-3
EGG_FLUID = dict(vw=1, vo=5, swc=0.2, sor=0.15, nw=3, no=4, krw0=0.6, kro0=0.8)

FEATURE_NAMES = [
    "producer log10 K, mean",
    "producer log10 K, min",
    "producer log10 K, max",
    "producer to injector distance, mean",
    "producer to injector distance, min",
    "producer to injector distance, max",
    "producer to producer distance, mean",
    "producer to producer distance, min",
    "producer to boundary distance, mean",
    "producer to boundary distance, min",
    "injector log10 K, mean",
    "injector to producer distance, mean",
    "injector to boundary distance, mean",
    "log10 K on the producer to injector line, mean",
    "log10 K on the producer to injector line, min",
    "pore volume nearer an injector than a producer, share",
    "distance of the pore volume to the nearest injector, mean",
    "producer drainage pore volume, smallest share",
    "log injector to producer connectivity, sum",
    "log injector to producer connectivity, max",
    "log travel time to the nearest injector, mean over producers",
    "log travel time to the nearest injector, min over producers",
    "log travel time over all injector and producer pairs, mean",
]


# ------------------------------------------------------------------------ inputs
@dataclass
class Grid:
    """A 2D reservoir grid, with arrays indexed ``[i, j]`` (x first)."""

    perm: np.ndarray  # permeability [mD], (nx, ny)
    porosity: np.ndarray  # (nx, ny)
    active: np.ndarray  # bool, (nx, ny)
    cell_size: float  # [m]
    thickness: float  # [m]
    name: str = "grid"

    @property
    def shape(self) -> tuple[int, int]:
        return self.perm.shape

    def ooip(self, sw0: float) -> float:
        """The oil in place in m³."""
        pore = self.porosity * self.active * self.cell_size**2 * self.thickness
        return float(pore.sum() * (1 - sw0))


@dataclass
class Economics:
    """Prices and costs in USD, and the yearly discount rate."""

    oil_price: float = 126.0  # USD per m³ of oil produced
    water_cost: float = 19.0  # USD per m³ of water produced
    injection_cost: float = 6.0  # USD per m³ of water injected
    discount_rate: float = 0.10  # per year
    well_cost: float = 0.0  # USD per well

    def check(self) -> None:
        for name in ("oil_price", "water_cost", "injection_cost", "well_cost"):
            value = getattr(self, name)
            if not (math.isfinite(value) and 0 <= value <= 1e9):
                raise ValueError(f"{name} must be a number between 0 and 1e9, not {value}.")
        if not (math.isfinite(self.discount_rate) and 0 <= self.discount_rate <= 1):
            raise ValueError(f"discount_rate must lie between 0 and 1 (0.1 is 10 %), not {self.discount_rate}.")


@dataclass
class Controls:
    """The operation of the wells and the length of the simulation."""

    injection_rate: float = 79.5  # m³/day per injector
    producer_bhp: float = 395.0  # bar
    initial_pressure: float = 400.0  # bar
    initial_water: float = 0.1  # initial water saturation
    years: float = 10.0
    step_days: float = 30.0
    fluid: dict = field(default_factory=lambda: dict(EGG_FLUID))

    @property
    def steps(self) -> int:
        return max(1, round(self.years * 365 / self.step_days))

    def check(self) -> None:
        if not (math.isfinite(self.years) and 0.25 <= self.years <= 30):
            raise ValueError(f"years must lie between 0.25 and 30, not {self.years}.")
        if not (math.isfinite(self.step_days) and 1 <= self.step_days <= 365):
            raise ValueError(f"step_days must lie between 1 and 365, not {self.step_days}.")
        if not (math.isfinite(self.injection_rate) and 0 < self.injection_rate <= 1e5):
            raise ValueError(f"injection_rate must be positive and at most 1e5 m³/day, not {self.injection_rate}.")
        if not (math.isfinite(self.producer_bhp) and 0 < self.producer_bhp < self.initial_pressure):
            raise ValueError(
                f"producer_bhp ({self.producer_bhp} bar) must be positive and below the initial pressure ({self.initial_pressure} bar)."
            )


@dataclass
class Rules:
    """Spacing rules for a layout, in cells."""

    min_spacing: float = 10.0  # between any two wells
    min_boundary: float = 1.0  # distance to the nearest inactive cell or the grid edge, 1 for any active cell

    def check(self) -> None:
        if not (math.isfinite(self.min_spacing) and 0 <= self.min_spacing <= 1000):
            raise ValueError(f"min_spacing must lie between 0 and 1000 cells, not {self.min_spacing}.")
        if not (math.isfinite(self.min_boundary) and 0 <= self.min_boundary <= 1000):
            raise ValueError(f"min_boundary must lie between 0 and 1000 cells, not {self.min_boundary}.")


@dataclass
class Layout:
    """Well positions as 0-based cell indices (i, j)."""

    injectors: np.ndarray  # (n_inj, 2) int
    producers: np.ndarray  # (n_prod, 2) int

    def __post_init__(self) -> None:
        self.injectors = np.asarray(self.injectors, dtype=int).reshape(-1, 2)
        self.producers = np.asarray(self.producers, dtype=int).reshape(-1, 2)

    @property
    def wells(self) -> np.ndarray:
        return np.vstack([self.injectors, self.producers])

    def key(self) -> tuple:
        """A key that does not depend on the order of the wells of one kind."""
        return (tuple(sorted(map(tuple, self.injectors))), tuple(sorted(map(tuple, self.producers))))

    def to_json(self) -> str:
        """1-based indices, as the deck and the page number cells."""
        return json.dumps(
            {"injectors": (self.injectors + 1).tolist(), "producers": (self.producers + 1).tolist()}
        )

    @classmethod
    def from_json(cls, text: str) -> "Layout":
        data = json.loads(text)
        return cls(np.array(data["injectors"]) - 1, np.array(data["producers"]) - 1)


def load_egg() -> Grid:
    """The Egg model, realization 1, vertically averaged to 2D as in examples/egg.py."""
    data = np.load(EGG_FILE, allow_pickle=False)
    perm, active3 = data["perm"].astype(float), data["active"]
    nz = perm.shape[2]
    footprint = active3.any(-1)
    k = (perm * active3).sum(-1) / nz
    k = np.where(footprint, k, k[footprint].mean())
    porosity = 0.2 * active3.mean(-1)
    return Grid(perm=k, porosity=porosity, active=footprint, cell_size=8.0, thickness=4.0 * nz, name="Egg")


def egg_reference() -> dict:
    """The ECLIPSE 100 reference rates of the 3D Egg model, in m³/day per producer."""
    data = np.load(EGG_FILE, allow_pickle=False)
    return {"time": data["ref_time"], "oil": data["ref_orat"], "water": data["ref_wrat"]}


def published_layout() -> Layout:
    """The layout of the Egg deck, 8 injectors and 4 producers."""
    return Layout(np.array(EGG_INJECTORS) - 1, np.array(EGG_PRODUCERS) - 1)


def read_permeability_csv(text: str, cell_size: float, thickness: float, porosity: float) -> Grid:
    """A grid from CSV text of permeabilities in mD.

    The rows are j (y) and the columns are i (x), without a header. Empty cells,
    ``nan`` and values of zero or less mark inactive cells.
    """
    if not text.strip():
        raise ValueError("The permeability CSV is empty. Give one row per j and one column per i, in mD.")
    if not (math.isfinite(cell_size) and 0 < cell_size <= 1e4):
        raise ValueError(f"cell_size must be positive and at most 10,000 m, not {cell_size}.")
    if not (math.isfinite(thickness) and 0 < thickness <= 1e4):
        raise ValueError(f"thickness must be positive and at most 10,000 m, not {thickness}.")
    if not (math.isfinite(porosity) and 0 < porosity < 1):
        raise ValueError(f"porosity must lie between 0 and 1, not {porosity}.")
    rows = [line.replace(";", ",").split(",") for line in text.strip().splitlines() if line.strip()]
    if len({len(row) for row in rows}) != 1:
        raise ValueError("The rows of the permeability CSV differ in length. Give the same number of columns in all rows.")
    try:
        values = np.array([[float(v) if v.strip() else np.nan for v in row] for row in rows])
    except ValueError:
        raise ValueError("The permeability CSV holds text that is not a number. Remove any header row.") from None
    perm = values.T  # (nx, ny)
    nx, ny = perm.shape
    if nx < 5 or ny < 5 or nx * ny > 40000:
        raise ValueError(f"The grid must have at least 5 × 5 and at most 40,000 cells, not {nx} × {ny}.")
    active = np.isfinite(perm) & (perm > 0)
    if active.sum() < 25:
        raise ValueError("The permeability CSV has fewer than 25 active cells with a positive permeability.")
    perm = np.where(active, perm, perm[active].mean())
    return Grid(perm=perm, porosity=np.full(perm.shape, porosity), active=active, cell_size=cell_size, thickness=thickness, name="upload")


def read_wells_csv(text: str, grid: Grid) -> Layout:
    """A layout from CSV text with the columns ``name, type, i, j``.

    ``type`` is ``INJ`` or ``PROD``, and ``i`` and ``j`` are 1-based cell indices.
    A header row is optional.
    """
    injectors, producers = [], []
    for number, line in enumerate(text.strip().splitlines(), 1):
        parts = [p.strip() for p in line.replace(";", ",").split(",")]
        if not line.strip() or (number == 1 and parts[0].lower() == "name"):
            continue
        if len(parts) != 4:
            raise ValueError(f"Line {number} of the well list has {len(parts)} fields. Give name, type, i and j.")
        kind = parts[1].upper()
        try:
            i, j = int(parts[2]) - 1, int(parts[3]) - 1
        except ValueError:
            raise ValueError(f"Line {number} of the well list has indices that are not whole numbers.") from None
        if kind.startswith("INJ"):
            injectors.append((i, j))
        elif kind.startswith("PROD"):
            producers.append((i, j))
        else:
            raise ValueError(f"Line {number} of the well list has the type {parts[1]!r}. Use INJ or PROD.")
    layout = Layout(np.array(injectors), np.array(producers))
    check_layout(grid, layout, Rules(min_spacing=0, min_boundary=0))
    return layout


# ------------------------------------------------------------------------ layouts
def boundary_distance(grid: Grid) -> np.ndarray:
    """The distance of the cells to the nearest inactive cell or the grid edge, in cells."""
    from scipy import ndimage

    return ndimage.distance_transform_edt(np.pad(grid.active, 1))[1:-1, 1:-1]


def check_layout(grid: Grid, layout: Layout, rules: Rules) -> None:
    """Raise ``ValueError`` if the layout breaks the grid or the spacing rules."""
    if len(layout.injectors) < 1 or len(layout.producers) < 1:
        raise ValueError("A layout needs at least one injector and one producer.")
    nx, ny = grid.shape
    wells = layout.wells
    if (wells < 0).any() or (wells[:, 0] >= nx).any() or (wells[:, 1] >= ny).any():
        raise ValueError(f"A well lies outside the grid of {nx} × {ny} cells.")
    if not grid.active[wells[:, 0], wells[:, 1]].all():
        raise ValueError("A well lies on an inactive cell. Move it inside the reservoir.")
    if len({tuple(w) for w in wells}) < len(wells):
        raise ValueError("Two wells share a cell.")
    if rules.min_boundary > 0 and (boundary_distance(grid)[wells[:, 0], wells[:, 1]] < rules.min_boundary).any():
        raise ValueError(f"A well lies closer than {rules.min_boundary} cells to the boundary.")
    if rules.min_spacing > 0:
        d = np.sqrt(((wells[:, None] - wells[None]) ** 2).sum(-1))
        d[np.diag_indices(len(wells))] = np.inf
        if d.min() < rules.min_spacing:
            raise ValueError(f"Two wells lie {d.min():.1f} cells apart, closer than the {rules.min_spacing} cells of the spacing rule.")


class Sampler:
    """Draws random layouts on the allowed cells under the spacing rules."""

    def __init__(self, grid: Grid, rules: Rules, n_injectors: int, n_producers: int):
        self.grid, self.rules = grid, rules
        self.n_injectors, self.n_producers = n_injectors, n_producers
        allowed = grid.active & (boundary_distance(grid) >= rules.min_boundary)
        self.cells = np.argwhere(allowed)
        if len(self.cells) < n_injectors + n_producers:
            raise ValueError("The grid has fewer allowed cells than wells. Relax the boundary rule.")

    def _place(self, rng: np.random.Generator, n: int, fixed: np.ndarray) -> np.ndarray | None:
        placed = [tuple(w) for w in fixed]
        free = self.cells
        if len(placed) and self.rules.min_spacing > 0:
            d = np.sqrt(((free[:, None] - np.array(placed)[None]) ** 2).sum(-1)).min(1)
            free = free[d >= self.rules.min_spacing]
        out = []
        for _ in range(n):
            if not len(free):
                return None
            cell = free[rng.integers(len(free))]
            out.append(cell)
            if self.rules.min_spacing > 0:
                free = free[np.sqrt(((free - cell) ** 2).sum(-1)) >= self.rules.min_spacing]
            else:
                free = free[(free != cell).any(1)]
        return np.array(out)

    def random(self, rng: np.random.Generator, tries: int = 200) -> Layout:
        n = self.n_injectors + self.n_producers
        for _ in range(tries):
            wells = self._place(rng, n, np.empty((0, 2), int))
            if wells is not None:
                order = rng.permutation(n)
                wells = wells[order]
                return Layout(wells[: self.n_injectors], wells[self.n_injectors :])
        raise ValueError(
            f"{n} wells do not fit under a spacing of {self.rules.min_spacing} cells. Use fewer wells or a smaller spacing."
        )

    def mutate(self, rng: np.random.Generator, layout: Layout, step: float = 4.0, tries: int = 50) -> Layout:
        """Move one or two wells by a random step of about ``step`` cells."""
        for _ in range(tries):
            wells = layout.wells.copy()
            moved = rng.choice(len(wells), size=min(len(wells), 1 + int(rng.random() < 0.4)), replace=False)
            wells[moved] += np.rint(rng.normal(0, step, size=(len(moved), 2))).astype(int)
            candidate = Layout(wells[: len(layout.injectors)], wells[len(layout.injectors) :])
            try:
                check_layout(self.grid, candidate, self.rules)
            except ValueError:
                continue
            if candidate.key() != layout.key():
                return candidate
        return self.random(rng)


# ------------------------------------------------------------------------ simulation
@dataclass
class Production:
    """Rates per report step in m³/day, at the times ``time`` in days (ends of the steps)."""

    time: np.ndarray
    oil: np.ndarray  # (steps, n_prod)
    water: np.ndarray  # (steps, n_prod)
    injected: np.ndarray  # (steps,), all injectors together
    recovery: float  # fraction of the oil in place


def simulate(grid: Grid, layout: Layout, controls: Controls) -> Production:
    """Run the waterflood of a layout with MiniRes."""
    from minires import ResSim

    nx, ny = grid.shape
    h, thickness = grid.cell_size, grid.thickness
    rate = controls.injection_rate / thickness  # per unit thickness, as ResSim takes it
    wells = {}
    for n, (i, j) in enumerate(layout.injectors):
        wells[f"I{n + 1}"] = dict(xy=[(i + 0.5) * h, (j + 0.5) * h], rw=0.2, rate=rate)
    for n, (i, j) in enumerate(layout.producers):
        wells[f"P{n + 1}"] = dict(xy=[(i + 0.5) * h, (j + 0.5) * h], rw=0.2, bhp=controls.producer_bhp)
    model = ResSim(
        Lx=nx * h, Ly=ny * h, Nx=nx, Ny=ny, cdarcy=CDARCY, K=grid.perm, por=grid.porosity,
        active=grid.active, ct=1e-5, fluid=controls.fluid, wells=wells,
    )
    steps, dt = controls.steps, controls.step_days
    S, _ = model.sim(
        dt, steps, np.full(model.Nxy, controls.initial_water),
        P0=np.full(model.Nxy, controls.initial_pressure), pbar=False,
    )
    n_inj = len(layout.injectors)
    cells = model.xy2ind(*model.wells.xy[n_inj:].T)
    cut = model.fluid.fractional_flow(S[1:][:, cells])
    total = -model.wells.actual_rates[n_inj:].T * thickness
    oil, water = total * (1 - cut), total * cut
    injected = model.wells.actual_rates[:n_inj].sum(0) * thickness
    recovery = float(oil.sum() * dt / grid.ooip(controls.initial_water))
    return Production(time=dt * np.arange(1, steps + 1), oil=oil, water=water, injected=injected, recovery=recovery)


def npv(production: Production, economics: Economics, n_wells: int) -> float:
    """The net present value of a production in USD."""
    dt = np.diff(np.concatenate([[0.0], production.time]))
    cash = dt * (
        economics.oil_price * production.oil.sum(1)
        - economics.water_cost * production.water.sum(1)
        - economics.injection_cost * production.injected
    )
    factor = (1 + economics.discount_rate) ** (-production.time / 365.0)
    return float((cash * factor).sum() - economics.well_cost * n_wells)


def evaluate(grid: Grid, layout: Layout, controls: Controls, economics: Economics) -> float:
    """The NPV of a layout in USD, from a full simulation."""
    return npv(simulate(grid, layout, controls), economics, len(layout.wells))


# ------------------------------------------------------------------------ features
class Featurizer:
    """Features of a layout that a surrogate can learn the NPV from."""

    def __init__(self, grid: Grid, radius: int = 3):
        from scipy import ndimage

        self.grid = grid
        logk = np.log10(np.maximum(grid.perm, 1e-6))
        window = 2 * radius + 1
        weight = ndimage.uniform_filter(grid.active.astype(float), window, mode="constant")
        total = ndimage.uniform_filter(np.where(grid.active, logk, 0.0), window, mode="constant")
        self.local = np.where(weight > 0, total / np.maximum(weight, 1e-12), logk)
        self.logk = np.where(grid.active, logk, np.log10(1e-6))
        self.boundary = boundary_distance(grid)
        self.cells = np.argwhere(grid.active).astype(float)
        self.pore = grid.porosity[grid.active]
        self.perm = np.maximum(grid.perm, 1e-6)

    def __call__(self, layout: Layout) -> np.ndarray:
        inj, prod = layout.injectors.astype(float), layout.producers.astype(float)
        d_pi = np.sqrt(((prod[:, None] - inj[None]) ** 2).sum(-1))  # (n_prod, n_inj)
        d_pp = np.sqrt(((prod[:, None] - prod[None]) ** 2).sum(-1))
        d_pp[np.diag_indices(len(prod))] = np.inf
        nearest_pp = d_pp.min(1) if len(prod) > 1 else np.array([0.0])
        p_local = self.local[layout.producers[:, 0], layout.producers[:, 1]]
        i_local = self.local[layout.injectors[:, 0], layout.injectors[:, 1]]
        p_bnd = self.boundary[layout.producers[:, 0], layout.producers[:, 1]]
        i_bnd = self.boundary[layout.injectors[:, 0], layout.injectors[:, 1]]
        nearest = inj[d_pi.argmin(1)]
        s = np.linspace(0, 1, 16)[None, :, None]
        points = np.rint(prod[:, None] + s * (nearest - prod)[:, None]).astype(int)  # (n_prod, 16, 2)
        line = self.logk[points[..., 0], points[..., 1]].mean(1)
        # The flood pattern, from the nearest wells of the active cells.
        d_ci = np.sqrt(((self.cells[:, None] - inj[None]) ** 2).sum(-1)).min(1)
        d_cp_all = np.sqrt(((self.cells[:, None] - prod[None]) ** 2).sum(-1))
        d_cp = d_cp_all.min(1)
        nearer = d_ci < d_cp
        total = self.pore.sum()
        drained = np.bincount(d_cp_all.argmin(1), weights=self.pore * ~nearer, minlength=len(prod))
        # Connectivity and a travel time proxy, from the harmonic mean K on the straight lines.
        s4 = np.linspace(0, 1, 24)[None, None, :, None]
        pts = np.rint(prod[:, None, None] + s4 * (inj[None, :, None] - prod[:, None, None])).astype(int)
        harmonic = 1 / np.mean(1 / self.perm[pts[..., 0], pts[..., 1]], axis=2)  # (n_prod, n_inj)
        d2 = np.maximum(d_pi, 1.0) ** 2
        connect, travel = harmonic / d2, d2 / harmonic
        return np.array([
            p_local.mean(), p_local.min(), p_local.max(),
            d_pi.min(1).mean(), d_pi.min(1).min(), d_pi.min(1).max(),
            nearest_pp.mean(), nearest_pp.min(),
            p_bnd.mean(), p_bnd.min(),
            i_local.mean(), d_pi.min(0).mean(), i_bnd.mean(),
            line.mean(), line.min(),
            (self.pore * nearer).sum() / total, (self.pore * d_ci).sum() / total, drained.min() / total,
            np.log(connect.sum()), np.log(connect.max()),
            np.log(travel.min(1)).mean(), np.log(travel.min(1)).min(), np.log(travel).mean(),
        ])

    def many(self, layouts: list[Layout]) -> np.ndarray:
        return np.array([self(layout) for layout in layouts])


# ------------------------------------------------------------------------ surrogates
class MeanModel:
    """The benchmark: it predicts the mean NPV of the training layouts."""

    name = "mean"

    def fit(self, X: np.ndarray, y: np.ndarray) -> "MeanModel":
        self.value = float(np.mean(y))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.full(len(X), self.value)


class _Scaled:
    def _scale(self, X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.mu, self.sd = X.mean(0), X.std(0)
        self.sd[self.sd == 0] = 1
        self.y_mu, self.y_sd = float(y.mean()), float(y.std()) or 1.0
        return (X - self.mu) / self.sd, (y - self.y_mu) / self.y_sd


class RidgeModel(_Scaled):
    """Linear ridge regression on standardized features. The leave-one-out error chooses the penalty."""

    name = "ridge"
    alphas = (1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RidgeModel":
        Z, t = self._scale(X, y)
        Z1 = np.hstack([Z, np.ones((len(Z), 1))])
        best = None
        for alpha in self.alphas:
            P = np.eye(Z1.shape[1]) * alpha
            P[-1, -1] = 0
            A = np.linalg.solve(Z1.T @ Z1 + P, Z1.T)
            H = Z1 @ A
            loo = (t - H @ t) / np.maximum(1 - np.diag(H), 1e-9)
            score = float(np.mean(loo**2))
            if best is None or score < best[0]:
                best = (score, alpha, A @ t)
        _, self.alpha, self.coef = best
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        Z = (X - self.mu) / self.sd
        return (np.hstack([Z, np.ones((len(Z), 1))]) @ self.coef) * self.y_sd + self.y_mu


class KernelRidgeModel(_Scaled):
    """Kernel ridge regression with a Gaussian kernel. The leave-one-out error chooses the width and the penalty."""

    name = "kernel ridge"
    alphas = (1e-3, 1e-2, 0.1, 1.0)
    widths = (0.5, 1.0, 2.0, 4.0)

    def _kernel(self, A: np.ndarray, B: np.ndarray, width: float) -> np.ndarray:
        d2 = ((A[:, None] - B[None]) ** 2).sum(-1)
        return np.exp(-d2 / (2 * width**2 * A.shape[1]))

    def fit(self, X: np.ndarray, y: np.ndarray) -> "KernelRidgeModel":
        Z, t = self._scale(X, y)
        self.Z = Z
        best = None
        for width in self.widths:
            K = self._kernel(Z, Z, width)
            for alpha in self.alphas:
                inverse = np.linalg.inv(K + alpha * np.eye(len(Z)))
                weights = inverse @ t
                loo = weights / np.maximum(np.diag(inverse), 1e-12)
                score = float(np.mean(loo**2))
                if best is None or score < best[0]:
                    best = (score, width, alpha, weights)
        _, self.width, self.alpha, self.weights = best
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        Z = (X - self.mu) / self.sd
        return (self._kernel(Z, self.Z, self.width) @ self.weights) * self.y_sd + self.y_mu


MODELS = {"mean": MeanModel, "ridge": RidgeModel, "kernel ridge": KernelRidgeModel}


@dataclass
class Score:
    model: str
    cv_rmse: float  # cross-validated RMSE on the training layouts, USD
    cv_r2: float
    test_rmse: float  # RMSE on the held-out layouts, USD
    test_r2: float


def _r2(y: np.ndarray, p: np.ndarray) -> float:
    ss = float(((y - y.mean()) ** 2).sum())
    return 1 - float(((y - p) ** 2).sum()) / ss if ss > 0 else 0.0


def cross_validate(name: str, X: np.ndarray, y: np.ndarray, folds: int, seed: int) -> tuple[float, float]:
    """The RMSE and the R² of out-of-fold predictions."""
    order = np.random.default_rng(seed).permutation(len(y))
    predicted = np.empty(len(y))
    for part in np.array_split(order, min(folds, len(y))):
        train = np.setdiff1d(order, part)
        predicted[part] = MODELS[name]().fit(X[train], y[train]).predict(X[part])
    return float(np.sqrt(np.mean((y - predicted) ** 2))), _r2(y, predicted)


def compare_surrogates(X: np.ndarray, y: np.ndarray, seed: int, test_share: float = 0.2, folds: int = 5) -> list[Score]:
    """Score the models by cross-validation on a training part, and on a held-out part that no choice has seen."""
    order = np.random.default_rng(seed + 7).permutation(len(y))
    n_test = max(2, int(round(test_share * len(y))))
    test, train = order[:n_test], order[n_test:]
    scores = []
    for name in MODELS:
        cv_rmse, cv_r2 = cross_validate(name, X[train], y[train], folds, seed)
        p = MODELS[name]().fit(X[train], y[train]).predict(X[test])
        scores.append(Score(name, cv_rmse, cv_r2, float(np.sqrt(np.mean((y[test] - p) ** 2))), _r2(y[test], p)))
    return scores


# ------------------------------------------------------------------------ search
def _worker_init(grid: Grid, controls: Controls, economics: Economics) -> None:
    global _STATE
    _STATE = (grid, controls, economics)


def _worker_eval(layout: Layout) -> float:
    grid, controls, economics = _STATE
    return evaluate(grid, layout, controls, economics)


class Evaluator:
    """Full simulations, in a pool of processes when ``workers`` is above 1."""

    def __init__(self, grid: Grid, controls: Controls, economics: Economics, workers: int = 1):
        self.args = (grid, controls, economics)
        self.pool = None
        if workers > 1:
            self.pool = ProcessPoolExecutor(workers, mp_context=get_context("spawn"), initializer=_worker_init, initargs=self.args)

    def map(self, layouts: list[Layout]) -> Iterator[float]:
        grid, controls, economics = self.args
        done = 0
        if self.pool is not None:
            try:
                for value in self.pool.map(_worker_eval, layouts):
                    done += 1
                    yield value
                return
            except (BrokenProcessPool, OSError):
                # A host that cannot start processes runs the simulations in this process.
                self.close()
                self.pool = None
        for layout in layouts[done:]:
            yield evaluate(grid, layout, controls, economics)

    def close(self) -> None:
        if self.pool is not None:
            self.pool.shutdown(cancel_futures=True)


@dataclass
class Event:
    """A progress item of the search."""

    kind: str  # published, sample, surrogate, screen, refine, best
    step: int  # number of full simulations so far, or the rank of a surrogate
    npv: float  # USD, the NPV of this item
    best: float  # USD, the best NPV so far
    value: float = 0.0  # kind-specific: the surrogate prediction, or the held-out RMSE
    text: str = ""  # kind-specific: a layout as JSON, or the scores as JSON


@dataclass
class SearchSettings:
    n_injectors: int = 8
    n_producers: int = 4
    n_initial: int = 60  # random layouts, simulated
    n_screen: int = 3000  # random layouts, screened with the surrogate
    n_top: int = 8  # best screened layouts, simulated
    generations: int = 3
    children: int = 6  # simulated per generation
    seed: int = 1

    def check(self) -> None:
        limits = dict(n_injectors=(1, 30), n_producers=(1, 30), n_initial=(10, 400), n_screen=(0, 50000),
                      n_top=(0, 100), generations=(0, 20), children=(1, 50), seed=(0, 2**31 - 1))
        for name, (low, high) in limits.items():
            value = getattr(self, name)
            if not (low <= value <= high):
                raise ValueError(f"{name} must lie between {low} and {high}, not {value}.")

    @property
    def simulations(self) -> int:
        return 1 + self.n_initial + self.n_top + self.generations * self.children


def search(
    grid: Grid,
    controls: Controls,
    economics: Economics,
    rules: Rules,
    settings: SearchSettings,
    reference: Layout | None = None,
    workers: int = 1,
    stop: Callable[[], bool] = lambda: False,
) -> Iterator[Event]:
    """Generate, screen and refine concepts, and yield the progress as events.

    The search runs in four stages. (1) It simulates the reference layout, if any,
    and ``n_initial`` random layouts. (2) It compares the surrogates on those
    samples, with a held-out part. (3) The best surrogate, refitted on all
    samples, ranks ``n_screen`` random layouts, and the ``n_top`` best are
    simulated. (4) An evolutionary search mutates the best layouts for
    ``generations`` rounds, the surrogate ranks the mutants, and ``children`` of
    them are simulated per round.
    """
    for part in (controls, economics, rules, settings):
        part.check()
    if reference is not None:
        check_layout(grid, reference, Rules(0, 0))
    rng = np.random.default_rng(settings.seed)
    sampler = Sampler(grid, rules, settings.n_injectors, settings.n_producers)
    featurize = Featurizer(grid)
    evaluator = Evaluator(grid, controls, economics, workers)
    done: dict[tuple, tuple[Layout, float]] = {}
    best = -np.inf
    count = 0

    def run(layouts: list[Layout], kind: str, predictions: list[float] | None = None) -> Iterator[Event]:
        nonlocal best, count
        for n, value in enumerate(evaluator.map(layouts)):
            count += 1
            done[layouts[n].key()] = (layouts[n], value)
            best = max(best, value)
            yield Event(kind, count, value, best, predictions[n] if predictions else 0.0, layouts[n].to_json())
            if stop():
                return

    try:
        if reference is not None:
            value = next(evaluator.map([reference]))
            yield Event("published", 0, value, value, 0.0, reference.to_json())
        samples = []
        while len(samples) < settings.n_initial:
            layout = sampler.random(rng)
            if layout.key() not in {s.key() for s in samples}:
                samples.append(layout)
        yield from run(samples, "sample")
        if stop():
            return
        sampled = [done[s.key()] for s in samples]
        X = featurize.many([s for s, _ in sampled])
        y = np.array([v for _, v in sampled])
        scores = compare_surrogates(X, y, settings.seed)
        for rank, s in enumerate(scores, 1):
            yield Event("surrogate", rank, s.cv_rmse, s.test_rmse, s.test_r2, json.dumps(asdict(s)))
        chosen = min((s for s in scores if s.model != "mean"), key=lambda s: s.cv_rmse).model

        def ranked(candidates: list[Layout], n: int) -> tuple[list[Layout], list[float]]:
            layouts = [layout for layout, _ in done.values()]
            model = MODELS[chosen]().fit(featurize.many(layouts), np.array([v for _, v in done.values()]))
            unique = {c.key(): c for c in candidates if c.key() not in done}
            pool = list(unique.values())
            if not pool:
                return [], []
            p = model.predict(featurize.many(pool))
            order = np.argsort(-p)[:n]
            return [pool[i] for i in order], [float(p[i]) for i in order]

        if settings.n_top and settings.n_screen:
            top, predicted = ranked([sampler.random(rng) for _ in range(settings.n_screen)], settings.n_top)
            yield from run(top, "screen", predicted)
        for generation in range(settings.generations):
            if stop():
                return
            parents = sorted(done.values(), key=lambda item: -item[1])[:4]
            mutants = [sampler.mutate(rng, parent) for parent, _ in parents for _ in range(60)]
            picked, predicted = ranked(mutants, settings.children)
            yield from run(picked, f"refine {generation + 1}", predicted)
        layout, value = max(done.values(), key=lambda item: item[1])
        yield Event("best", count, value, value, 0.0, layout.to_json())
    finally:
        evaluator.close()
