"""Field development concepts on a 3D three-phase deck, run with OPM Flow.

This optional mode places the producers of a concept freely on the areal grid of
an ECLIPSE deck, keeps its injectors, writes the wells into the SCHEDULE section
(WELSPECS, COMPDAT, WCONINJE and WCONPROD) and runs the deck with the Python
bindings of OPM Flow (``opm.simulators.BlackOilSimulator``). The NPV comes from
the field totals FOPT, FGPT, FWPT and FWIT, read with ``opm.io.ecl.ESmry``.

The bundled sample is the SPE9 deck (24 × 25 × 15 cells, three-phase live oil,
one water injector and 25 producers) from OPM/opm-tests, with the stored ECLIPSE
summary of the same case for comparison. A search runs in batches of full
simulations, and its state is JSON text that the next batch continues from, so
that one call stays short.

The NPV is

.. math::

    \\mathrm{NPV} = \\sum_{k} \\frac{p_o \\Delta O_k + p_g \\Delta G_k - c_w \\Delta W_k - c_i \\Delta I_k}{(1 + r)^{t_k / 365}} - c_{well} \\, n_{wells}

where:

- :math:`\\Delta O_k`, :math:`\\Delta G_k`, :math:`\\Delta W_k` and :math:`\\Delta I_k` are the oil (bbl), gas (Mscf), produced water (bbl) and injected water (bbl) of report step :math:`k`
- :math:`p_o` and :math:`p_g` are the oil and gas prices, and :math:`c_w` and :math:`c_i` the water costs
- :math:`t_k` is the time of report :math:`k` in days, :math:`r` the yearly discount rate, :math:`c_{well}` the cost of a well and :math:`n_{wells}` the number of wells, injectors included

The module needs numpy and, to simulate, the ``opm`` package. It does not need PERD.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterator

import numpy as np

HERE = Path(__file__).resolve().parent
SPE9_DIR = HERE / "examples" / "spe9"
SPE9_DECK = "SPE9_REF.DATA"
SPE9_ECLIPSE = SPE9_DIR / "eclipse-simulation" / "SPE9_CP.SMSPEC"

LIST_KEYWORDS = {"WELSPECS", "COMPDAT", "WCONPROD", "WCONINJE"}
ALLOWED_SCHEDULE = LIST_KEYWORDS | {"TSTEP", "DATES", "TUNING", "RPTRST", "RPTSCHED", "END", "NEXTSTEP"}
SUMMARY_KEYS = ("FOPT", "FGPT", "FWPT", "FWIT")
PRODUCER_PREFIX = "CP"
M2_PER_MD = 9.869233e-16
BBL_PER_M3 = 6.289811
MSCF_PER_M3 = 0.0353147
TIMEOUT = 540  # seconds for one simulation


@dataclass
class Economics:
    """Prices and costs in USD, and the yearly discount rate."""

    oil_price: float = 60.0  # per bbl
    gas_price: float = 2.5  # per Mscf
    water_cost: float = 3.0  # per bbl produced
    injection_cost: float = 1.0  # per bbl injected
    well_cost: float = 4e6  # per well
    discount_rate: float = 0.10

    def check(self) -> None:
        for name in ("oil_price", "gas_price", "water_cost", "injection_cost", "well_cost"):
            value = getattr(self, name)
            if not (math.isfinite(value) and 0 <= value <= 1e9):
                raise ValueError(f"{name} must be a number between 0 and 1e9, not {value}.")
        if not (math.isfinite(self.discount_rate) and 0 <= self.discount_rate <= 1):
            raise ValueError(f"discount_rate must lie between 0 and 1 (0.1 is 10 %), not {self.discount_rate}.")


def _strip(line: str) -> str:
    return line.split("--", 1)[0].strip()


def _keyword(line: str) -> str | None:
    text = _strip(line)
    return text if re.fullmatch(r"[A-Z][A-Z0-9_]{0,7}", text) else None


def _fields(record: str) -> list[str]:
    """The fields of one record, with ``n*`` defaults expanded and quotes removed."""
    body = _strip(record).rstrip("/").strip()
    out: list[str] = []
    for token in re.findall(r"'[^']*'|\S+", body):
        match = re.fullmatch(r"(\d+)\*", token)
        if match:
            out += ["1*"] * int(match[1])
        else:
            out.append(token.strip("'"))
    return out


def _record(fields: list[str]) -> str:
    def quote(f: str) -> str:
        return f if re.fullmatch(r"-?[\d.eE+-]+|\d*\*", f) else f"'{f}'"

    return "  " + " ".join(quote(f) for f in fields) + " /"


@dataclass
class Deck:
    """A parsed base deck, with the parts a concept replaces."""

    folder: Path
    name: str  # the .DATA file
    text: str
    nx: int
    ny: int
    nz: int
    max_wells: int
    metric: bool
    injectors: list[str]  # names
    injector_cells: list[tuple[int, int]]  # 0-based (i, j)
    producer_cells: list[tuple[int, int]]  # 0-based (i, j) of the base producers
    welspecs_template: list[str]  # fields of a producer's WELSPECS record
    compdat_template: list[str]  # fields of a producer's COMPDAT record
    digest: str

    @property
    def completion_layers(self) -> tuple[int, int]:
        return int(self.compdat_template[3]) - 1, int(self.compdat_template[4]) - 1


def load_deck(folder: Path, name: str) -> Deck:
    """Read a deck and check that a concept can replace its producers."""
    path = folder / name
    text = path.read_text(errors="replace")
    lines = text.splitlines()
    tokens = [_strip(line) for line in lines]

    def after(keyword: str) -> list[str] | None:
        for n, t in enumerate(tokens):
            if t == keyword:
                rest = " ".join([t for t in tokens[n + 1 : n + 40] if t][:6])
                return _fields(rest.split("/", 1)[0] + " /")
        return None

    dims = after("DIMENS")
    if not dims or len(dims) < 3:
        raise ValueError("The deck has no DIMENS keyword with three numbers. Use a deck in ECLIPSE format with a Cartesian grid size.")
    nx, ny, nz = (int(v) for v in dims[:3])
    welldims = after("WELLDIMS")
    max_wells = int(welldims[0]) if welldims and welldims[0] != "1*" else 0
    if "SCHEDULE" not in tokens:
        raise ValueError("The deck has no SCHEDULE section.")
    if not {"OIL", "GAS", "WATER"} <= set(tokens):
        raise ValueError("The deck is not three-phase. This OPM build runs black-oil decks with OIL, WATER and GAS.")
    start = tokens.index("SCHEDULE")
    welspecs, compdat, injected = [], [], set()
    current = None
    for line in lines[start + 1 :]:
        key = _keyword(line)
        if key:
            if key not in ALLOWED_SCHEDULE:
                raise ValueError(
                    f"The SCHEDULE section uses {key}, which the concept writer does not handle. Remove it, or use only {', '.join(sorted(ALLOWED_SCHEDULE))}."
                )
            current = key
            continue
        t = _strip(line)
        if not t or t == "/" or current not in LIST_KEYWORDS:
            continue
        f = _fields(t)
        if current == "WELSPECS":
            welspecs.append(f)
        elif current == "COMPDAT":
            compdat.append(f)
        elif current == "WCONINJE":
            injected.add(f[0])
    names = [w[0] for w in welspecs]
    injectors = [n for n in names if n in injected]
    producers = [w for w in welspecs if w[0] not in injected]
    if not injectors or not producers:
        raise ValueError("The deck needs at least one injector (in WCONINJE) and one producer in WELSPECS.")
    first = producers[0][0]
    comp = next((c for c in compdat if c[0] == first), None)
    if comp is None or comp[3] == "1*" or comp[4] == "1*":
        raise ValueError(f"The producer {first} has no COMPDAT record with explicit layers K1 and K2.")
    return Deck(
        folder=folder, name=name, text=text, nx=nx, ny=ny, nz=nz, max_wells=max_wells,
        metric="METRIC" in tokens[:start],
        injectors=injectors,
        injector_cells=[(int(w[2]) - 1, int(w[3]) - 1) for w in welspecs if w[0] in injected],
        producer_cells=[(int(w[2]) - 1, int(w[3]) - 1) for w in producers],
        welspecs_template=producers[0], compdat_template=comp,
        digest=hashlib.sha256(text.encode()).hexdigest()[:16],
    )


def spe9() -> Deck:
    """The bundled SPE9 deck."""
    return load_deck(SPE9_DIR, SPE9_DECK)


def unpack_upload(data: bytes, into: Path) -> str:
    """Extract an uploaded zip with one .DATA file and its includes. Return the name of the .DATA file."""
    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile:
        raise ValueError("The deck upload must be a zip file with one .DATA file and its include files.") from None
    total = 0
    for info in archive.infolist():
        target = (into / info.filename).resolve()
        if not str(target).startswith(str(into.resolve())) or info.filename.startswith("/"):
            raise ValueError(f"The zip holds a path outside its folder: {info.filename}.")
        total += info.file_size
        if total > 200 * 2**20:
            raise ValueError("The deck is larger than 200 MB when unpacked.")
    archive.extractall(into)
    decks = [p for p in into.rglob("*") if p.suffix.upper() == ".DATA" and p.is_file() and _is_main(p)]
    if len(decks) != 1:
        raise ValueError(f"The zip must hold exactly one deck with RUNSPEC, not {len(decks)}.")
    return str(decks[0].relative_to(into))


def _is_main(path: Path) -> bool:
    try:
        return any(_strip(line) == "RUNSPEC" for line in path.read_text(errors="replace").splitlines())
    except OSError:
        return False


# ------------------------------------------------------------------------ concepts
@dataclass
class Rules:
    min_producers: int = 6
    max_producers: int = 25
    min_spacing: float = 2.0  # cells between any two wells

    def check(self, deck: Deck) -> None:
        if not (1 <= self.min_producers <= self.max_producers):
            raise ValueError(f"min_producers ({self.min_producers}) must be at least 1 and at most max_producers ({self.max_producers}).")
        if deck.max_wells and self.max_producers + len(deck.injectors) > deck.max_wells:
            raise ValueError(
                f"max_producers plus {len(deck.injectors)} injectors exceeds the {deck.max_wells} wells of WELLDIMS. Lower max_producers to {deck.max_wells - len(deck.injectors)}."
            )
        if not (0 <= self.min_spacing <= 50):
            raise ValueError(f"min_spacing must lie between 0 and 50 cells, not {self.min_spacing}.")


def check_producers(deck: Deck, cells: np.ndarray, rules: Rules) -> None:
    n = len(cells)
    if not (rules.min_producers <= n <= rules.max_producers):
        raise ValueError(f"A concept has {n} producers, outside {rules.min_producers} to {rules.max_producers}.")
    if (cells < 0).any() or (cells[:, 0] >= deck.nx).any() or (cells[:, 1] >= deck.ny).any():
        raise ValueError(f"A producer lies outside the areal grid of {deck.nx} × {deck.ny} cells.")
    wells = np.vstack([np.array(deck.injector_cells), cells])
    d = np.sqrt(((wells[:, None] - wells[None]) ** 2).sum(-1))
    d[np.diag_indices(len(wells))] = np.inf
    if d.min() < max(rules.min_spacing, 1):
        raise ValueError(f"Two wells lie {d.min():.1f} cells apart, closer than the spacing rule.")


def concept_text(deck: Deck, cells: np.ndarray) -> str:
    """The deck text with the producers replaced by ``cells`` (0-based i, j) and the NPV totals added to SUMMARY."""
    out: list[str] = []
    current = None
    schedule = False
    block = 0
    for line in deck.text.splitlines():
        key = _keyword(line)
        if key == "SCHEDULE":
            schedule = True
        if key == "SUMMARY":
            out.append(line)
            out += list(SUMMARY_KEYS)
            current = key
            continue
        if key:
            current = key
            if key == "RPTRST":  # restart files are not needed
                current = "skip"
                continue
            if schedule and key in LIST_KEYWORDS:
                out.append(line)
                out += _records(deck, key, cells, block)
                block += key == "WCONPROD"
                current = "replace"
                continue
            out.append(line)
            continue
        if current in ("replace", "skip"):
            if current == "skip" and _strip(line).endswith("/"):
                current = None
            continue
        if current == "SUMMARY" and _strip(line) in SUMMARY_KEYS:
            continue
        out.append(line)
    text = "\n".join(out) + "\n"
    folder = deck.folder.resolve()

    def absolute(match: re.Match) -> str:
        return f"{match[1]}'{(folder / match[2].strip()).as_posix()}' /"

    return re.sub(r"(INCLUDE\s+)'?([^'\n/]+(?:/[^'\n/]+)*?)'?\s*/", absolute, text)


def _records(deck: Deck, key: str, cells: np.ndarray, block: int) -> list[str]:
    """The records of one list keyword, ending with its terminating slash."""
    out = []
    names = [f"{PRODUCER_PREFIX}{n + 1:02d}" for n in range(len(cells))]
    current, kept = None, []
    for line in deck.text.splitlines()[[_strip(x) for x in deck.text.splitlines()].index("SCHEDULE") + 1 :]:
        k = _keyword(line)
        if k:
            current = k
            continue
        t = _strip(line)
        if current == key and t and t != "/":
            kept.append(_fields(t))
    if key == "WCONPROD":
        # One record for all concept producers, from the first record of the first WCONPROD block.
        blocks = _wconprod_records(deck)
        return [_record([f"{PRODUCER_PREFIX}*"] + blocks[min(block, len(blocks) - 1)][1:]), "/"]
    for f in kept:
        if f[0] in deck.injectors:
            out.append(_record(f))
    if key == "WELSPECS":
        for name, (i, j) in zip(names, cells):
            out.append(_record([name] + [deck.welspecs_template[1], str(i + 1), str(j + 1)] + deck.welspecs_template[4:]))
    if key == "COMPDAT":
        for name, (i, j) in zip(names, cells):
            out.append(_record([name, str(i + 1), str(j + 1)] + deck.compdat_template[3:]))
    return out + ["/"]


def _wconprod_records(deck: Deck) -> list[list[str]]:
    lines = deck.text.splitlines()
    start = [_strip(x) for x in lines].index("SCHEDULE")
    blocks, current, first = [], None, None
    for line in lines[start + 1 :]:
        k = _keyword(line)
        if k:
            current, first = k, True
            continue
        t = _strip(line)
        if current == "WCONPROD" and t and t != "/" and first:
            blocks.append(_fields(t))
            first = False
    if not blocks:
        raise ValueError("The deck has no WCONPROD record to copy the producer controls from.")
    return blocks


def write_concept(deck: Deck, cells: np.ndarray, folder: Path) -> Path:
    path = folder / "CONCEPT.DATA"
    path.write_text(concept_text(deck, cells))
    return path


# ------------------------------------------------------------------------ simulation
def run_deck(path: Path, timeout: float = TIMEOUT) -> Path:
    """Run a deck with OPM Flow in a child process and return its SMSPEC file.

    The output files land beside the deck. OPM exits without an error on a missing deck, so the SMSPEC file is checked.
    """
    code = (
        "import sys\n"
        "from opm.simulators import BlackOilSimulator\n"
        "BlackOilSimulator(sys.argv[1]).run()\n"
    )
    smspec = path.with_suffix(".SMSPEC")
    smspec.unlink(missing_ok=True)
    done = subprocess.run(
        [sys.executable, "-I", "-c", code, path.name],
        capture_output=True, text=True, timeout=timeout, cwd=path.parent,
    )
    if done.returncode or not smspec.exists():
        tail = (done.stderr or done.stdout)[-600:]
        raise RuntimeError(f"OPM Flow failed on {path.name}: {tail}")
    return smspec


def read_summary(smspec: Path, keys: tuple[str, ...]) -> dict[str, np.ndarray]:
    from opm.io.ecl import ESmry

    summary = ESmry(str(smspec))
    return {key: np.array(summary[key], dtype=float) for key in ("TIME",) + keys}


def npv(totals: dict[str, np.ndarray], economics: Economics, n_wells: int, metric: bool = False) -> float:
    """The NPV in USD from the cumulative field totals."""
    oil, gas, water, injected = (np.diff(np.concatenate([[0.0], totals[k]])) for k in SUMMARY_KEYS)
    if metric:
        oil, water, injected = oil * BBL_PER_M3, water * BBL_PER_M3, injected * BBL_PER_M3
        gas = gas * MSCF_PER_M3
    cash = economics.oil_price * oil + economics.gas_price * gas - economics.water_cost * water - economics.injection_cost * injected
    factor = (1 + economics.discount_rate) ** (-totals["TIME"] / 365.0)
    return float((cash * factor).sum() - economics.well_cost * n_wells)


def evaluate(deck: Deck, cells: np.ndarray, economics: Economics) -> float:
    with tempfile.TemporaryDirectory(prefix="concept_") as folder:
        smspec = run_deck(write_concept(deck, cells, Path(folder)))
        totals = read_summary(smspec, SUMMARY_KEYS)
    return npv(totals, economics, len(cells) + len(deck.injectors), deck.metric)


def reproduce_spe9() -> dict:
    """Run SPE9_REF.DATA as it is and compare FOPR and FGOR with the stored ECLIPSE run at the common report times."""
    with tempfile.TemporaryDirectory(prefix="spe9_") as folder:
        for name in (SPE9_DECK, "SPE9_REF.GRDECL", "PERMVALUES.DATA"):
            shutil.copy(SPE9_DIR / name, folder)
        ours = read_summary(run_deck(Path(folder) / SPE9_DECK), ("FOPR", "FGOR"))
    ref = read_summary(SPE9_ECLIPSE, ("FOPR", "FGOR"))
    common, a, b = np.intersect1d(ours["TIME"], ref["TIME"], return_indices=True)
    out = {"reports": int(len(common))}
    for key in ("FOPR", "FGOR"):
        x, y = ours[key][a], ref[key][b]
        keep = y > 0
        out[key] = float(np.mean(np.abs(x[keep] - y[keep]) / y[keep]))
    return out


# ------------------------------------------------------------------------ features and search
class Featurizer:
    """Features of a set of producers, for a ridge surrogate of the NPV."""

    names = [
        "producers", "log10 K, mean", "log10 K, min", "log10 K, max",
        "distance to the injector, mean", "distance to the injector, min",
        "nearest producer distance, mean", "nearest producer distance, min",
        "distance to the grid edge, mean", "i index, mean", "j index, mean",
    ]

    def __init__(self, deck: Deck):
        self.deck = deck
        self.logk = self._log_perm(deck)

    @staticmethod
    def _log_perm(deck: Deck) -> np.ndarray:
        """log10 of the mean PERMX (mD) over the completion layers, per column."""
        try:
            from opm.io.ecl_state import EclipseState
            from opm.io.parser import Parser

            state = EclipseState(Parser().parse(str(deck.folder / deck.name)))
            grid = state.grid()
            perm = np.full((deck.nx, deck.ny, deck.nz), np.nan)
            values = np.array(state.field_props()["PERMX"]) / M2_PER_MD
            for n in range(grid.nactive):
                i, j, k = grid.getIJK(n)
                perm[i, j, k] = values[n]
            k1, k2 = deck.completion_layers
            column = np.nanmean(perm[:, :, k1 : k2 + 1], axis=2)
            return np.log10(np.where(np.isfinite(column) & (column > 0), column, 1e-3))
        except ImportError:
            return np.zeros((deck.nx, deck.ny))

    def __call__(self, cells: np.ndarray) -> np.ndarray:
        c = cells.astype(float)
        inj = np.array(self.deck.injector_cells, float)
        d_inj = np.sqrt(((c[:, None] - inj[None]) ** 2).sum(-1)).min(1)
        d = np.sqrt(((c[:, None] - c[None]) ** 2).sum(-1))
        d[np.diag_indices(len(c))] = np.inf
        near = d.min(1) if len(c) > 1 else np.array([0.0])
        k = self.logk[cells[:, 0], cells[:, 1]]
        edge = np.minimum.reduce([c[:, 0], c[:, 1], self.deck.nx - 1 - c[:, 0], self.deck.ny - 1 - c[:, 1]])
        return np.array([
            len(c), k.mean(), k.min(), k.max(), d_inj.mean(), d_inj.min(), near.mean(), near.min(),
            edge.mean(), c[:, 0].mean(), c[:, 1].mean(),
        ])


class Sampler:
    def __init__(self, deck: Deck, rules: Rules):
        self.deck, self.rules = deck, rules
        self.cells = np.argwhere(np.ones((deck.nx, deck.ny), bool))
        inj = np.array(deck.injector_cells)
        d = np.sqrt(((self.cells[:, None] - inj[None]) ** 2).sum(-1)).min(1)
        self.cells = self.cells[d >= max(rules.min_spacing, 1)]

    def random(self, rng: np.random.Generator, n: int | None = None) -> np.ndarray:
        n = int(rng.integers(self.rules.min_producers, self.rules.max_producers + 1)) if n is None else n
        for _ in range(100):
            free, out = self.cells, []
            for _ in range(n):
                if not len(free):
                    break
                cell = free[rng.integers(len(free))]
                out.append(cell)
                free = free[np.sqrt(((free - cell) ** 2).sum(-1)) >= max(self.rules.min_spacing, 1)]
            if len(out) == n:
                return np.array(out)
        raise ValueError(f"{n} producers do not fit under a spacing of {self.rules.min_spacing} cells.")

    def mutate(self, rng: np.random.Generator, cells: np.ndarray) -> np.ndarray:
        for _ in range(50):
            new = cells.copy()
            move = rng.random()
            if move < 0.2 and len(new) < self.rules.max_producers:
                new = np.vstack([new, self.cells[rng.integers(len(self.cells))]])
            elif move < 0.4 and len(new) > self.rules.min_producers:
                new = np.delete(new, rng.integers(len(new)), axis=0)
            else:
                k = rng.integers(len(new))
                new[k] += np.rint(rng.normal(0, 2.0, 2)).astype(int)
            try:
                check_producers(self.deck, new, self.rules)
            except ValueError:
                continue
            return new
        return self.random(rng)


def _key(cells: np.ndarray) -> str:
    return json.dumps(sorted(map(list, (cells + 1).tolist())))


@dataclass
class SearchSettings:
    n_initial: int = 24
    n_screen: int = 3000
    n_top: int = 8
    generations: int = 3
    children: int = 6
    seed: int = 1

    def check(self) -> None:
        limits = dict(n_initial=(6, 400), n_screen=(0, 50000), n_top=(0, 100), generations=(0, 20), children=(1, 50), seed=(0, 2**31 - 1))
        for name, (low, high) in limits.items():
            value = getattr(self, name)
            if not (low <= value <= high):
                raise ValueError(f"{name} must lie between {low} and {high}, not {value}.")

    @property
    def simulations(self) -> int:
        return 1 + self.n_initial + self.n_top + self.generations * self.children


@dataclass
class Event:
    kind: str  # published, sample, surrogate, screen, refine N, best, state
    step: int
    npv: float
    best: float
    value: float = 0.0
    text: str = ""


def _plan(state: dict, settings: SearchSettings) -> str:
    """The stage of the search that the next simulation belongs to."""
    n = len(state["evaluated"])
    if state.get("published") is None:
        return "published"
    if n < settings.n_initial:
        return "sample"
    if n < settings.n_initial + settings.n_top and settings.n_screen:
        return "screen"
    g = (n - settings.n_initial - (settings.n_top if settings.n_screen else 0)) // settings.children
    return f"refine {g + 1}" if g < settings.generations else "done"


def search_batch(
    deck: Deck,
    economics: Economics,
    rules: Rules,
    settings: SearchSettings,
    state_json: str = "",
    runs: int = 12,
    workers: int = 2,
    stop: Callable[[], bool] = lambda: False,
) -> Iterator[Event]:
    """Continue a search by up to ``runs`` full simulations and yield the progress.

    The last event has the kind ``state`` and carries the JSON text that the next
    batch continues from. The search ends when ``_plan`` says ``done``.
    """
    import field_concepts as fc

    economics.check()
    rules.check(deck)
    settings.check()
    fingerprint = {"deck": deck.digest, "economics": asdict(economics), "rules": asdict(rules), "settings": asdict(settings)}
    state = json.loads(state_json) if state_json.strip() else {**fingerprint, "published": None, "evaluated": []}
    for name, value in fingerprint.items():
        if state.get(name) != value:
            raise ValueError(f"The state belongs to a search with other {name}. Start a new search with an empty state.")
    rng = np.random.default_rng([settings.seed, len(state["evaluated"])])
    sampler, featurize = Sampler(deck, rules), Featurizer(deck)
    done = {key: value for key, value in state["evaluated"]}
    best = max([v for v in done.values()] + ([state["published"]] if state["published"] is not None else []), default=-np.inf)
    count = len(done)

    def fitted():
        X = np.array([featurize(np.array(json.loads(k)) - 1) for k in done])
        return fc.RidgeModel().fit(X, np.array(list(done.values())))

    pool = ThreadPoolExecutor(max(1, workers))
    try:
        left = runs
        while left > 0 and not stop():
            stage = _plan(state, settings)
            if stage == "done":
                break
            if stage == "published":
                cells = np.array(deck.producer_cells)
                value = evaluate(deck, cells, economics)
                state["published"] = value
                best = max(best, value)
                left -= 1
                yield Event("published", count, value, best, float(len(cells)), _key(cells))
                continue
            if stage == "sample":
                n = min(left, settings.n_initial - count)
                batch = []
                while len(batch) < n:
                    cells = sampler.random(rng)
                    if _key(cells) not in done and all(_key(cells) != _key(b) for b in batch):
                        batch.append(cells)
                predicted = [0.0] * n
            else:
                if stage == "screen":
                    pool_cells = [sampler.random(rng) for _ in range(settings.n_screen)]
                    n = min(left, settings.n_initial + settings.n_top - count)
                else:
                    parents = sorted(done.items(), key=lambda item: -item[1])[:4]
                    pool_cells = [sampler.mutate(rng, np.array(json.loads(k)) - 1) for k, _ in parents for _ in range(60)]
                    used = count - settings.n_initial - (settings.n_top if settings.n_screen else 0)
                    n = min(left, settings.children - used % settings.children)
                unique = {}
                for c in pool_cells:
                    if _key(c) not in done:
                        unique[_key(c)] = c
                candidates = list(unique.values())
                model = fitted()
                p = model.predict(np.array([featurize(c) for c in candidates]))
                order = np.argsort(-p)[:n]
                batch, predicted = [candidates[i] for i in order], [float(p[i]) for i in order]
                if stage == "screen" and count == settings.n_initial:
                    X = np.array([featurize(np.array(json.loads(k)) - 1) for k in done])
                    y = np.array(list(done.values()))
                    for rank, s in enumerate(fc.compare_surrogates(X, y, settings.seed)[:2], 1):
                        yield Event("surrogate", rank, s.cv_rmse, s.test_rmse, s.test_r2, json.dumps(asdict(s)))
            for cells, value, guess in zip(batch, pool.map(lambda c: evaluate(deck, c, economics), batch), predicted):
                count += 1
                left -= 1
                done[_key(cells)] = value
                state["evaluated"].append([_key(cells), value])
                best = max(best, value)
                yield Event(stage, count, value, best, guess, _key(cells))
        if done:
            key, value = max(done.items(), key=lambda item: item[1])
            yield Event("best", count, value, best, float(len(json.loads(key))), key)
        yield Event("state", count, state["published"] or 0.0, best, 1.0 if _plan(state, settings) == "done" else 0.0, json.dumps(state))
    finally:
        pool.shutdown(cancel_futures=True)
