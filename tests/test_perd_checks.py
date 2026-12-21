"""PERD's pre-publish checks, run locally. Copy this file unchanged."""

import tomllib
from pathlib import Path

from perd_worker.compiler import compile_contract

import workflow

ROOT = Path(__file__).resolve().parents[1]


def test_the_operations_compile_as_on_perd():
    assert workflow.workflow.ops
    assert compile_contract("rework", workflow.workflow) is not None


def test_perd_toml_passes_the_build_schema():
    data = tomllib.loads((ROOT / "perd.toml").read_text())
    assert set(data) <= {"compute", "workflow"}
    assert set(data["compute"]) <= {"class", "disk"}
    assert data["compute"]["class"] in {"small", "medium", "large", "gpu_t4"}
    meta = data["workflow"]
    assert set(meta) <= {"summary", "tags", "category", "license", "homepage"}
    assert 0 < len(meta["summary"]) <= 500
    assert len(meta["tags"]) <= 12 and all(len(tag) <= 32 for tag in meta["tags"])
    assert all(len(meta.get(key, "")) <= 200 for key in ("category", "license", "homepage"))


def test_the_requirements_leave_perd_worker_to_the_build():
    lines = (ROOT / "requirements.txt").read_text().splitlines()
    assert not any(line.strip().lower().startswith(("perd-worker", "perd_worker")) for line in lines)


def test_the_icon_is_within_the_limit():
    icon = ROOT / "favicon.ico"
    assert not icon.exists() or icon.stat().st_size <= 256 * 1024


def test_the_page_renders_and_runs_an_operation():
    from perdlit._script import check_page

    summary = check_page("page", "workflow")
    assert summary["buttons"]
