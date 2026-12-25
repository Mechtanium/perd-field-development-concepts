"""Grids, well lists and decks of the user's reach the operations in the forms that they read."""

import io
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
from perd_worker import WorkflowData

from deck_files import deck_of, deck_zip, grid_of, grid_rows, wells_of

ROOT = Path(__file__).resolve().parents[1]


def file(content, name="mine.json"):
    return WorkflowData.from_bytes(json.dumps(content).encode(), name=name)


def test_a_grid_and_a_well_list_become_the_texts_that_the_readers_take():
    assert grid_of("typed", None) == "typed"
    assert grid_of("", file([[1, 2.5, None], [0, 4, 5]])) == "1,2.5,\n0,4,5"
    assert grid_rows("1;2.5;\n0;4;5") == [[1, 2.5, None], [0, 4, 5]]
    # The reader takes the columns by their order, and a file may have another.
    wells = file([{"i": 3, "j": 4, "name": "I1", "type": "INJ"}])
    assert wells_of("", wells) == "name,type,i,j\nI1,INJ,3,4"
    with pytest.raises(ValueError, match="no field type"):
        wells_of("", file([{"name": "I1", "i": 3, "j": 4}]))
    with pytest.raises(ValueError, match="Row 2"):
        grid_of("", file([[1, 2], [1, "x"]]))


def test_a_zipped_deck_survives_the_way_through_the_file_manager(tmp_path):
    source = tmp_path / "deck.zip"
    with zipfile.ZipFile(source, "w") as archive:
        archive.writestr("CASE.DATA", "RUNSPEC\n")
        archive.writestr("include/PERM.INC", "PERMX\n 1 /\n")
        archive.writestr("notes.bin", b"\xff\xfe\x00")
    subprocess.run([sys.executable, str(ROOT / "tools/to_json.py"), str(source)], check=True, capture_output=True)
    data = WorkflowData.from_file(tmp_path / "deck.json", type="reservoir-data")
    with zipfile.ZipFile(io.BytesIO(deck_zip(data))) as archive:
        assert archive.read("CASE.DATA") == b"RUNSPEC\n" and archive.read("notes.bin") == b"\xff\xfe\x00"
        assert archive.read("include/PERM.INC") == b"PERMX\n 1 /\n"
    assert deck_of(b"zip", None) == b"zip"
    with pytest.raises(ValueError, match="is no deck"):
        deck_zip(file({"files": []}))


def test_the_script_tells_a_grid_from_a_table(tmp_path):
    for name, text, expected in (("perm.csv", "1,2\n3,\n", [[1, 2], [3, None]]), ("wells.csv", "name,type,i,j\nP1,PROD,1,2\n", [{"name": "P1", "type": "PROD", "i": 1, "j": 2}])):
        (tmp_path / name).write_text(text)
        subprocess.run([sys.executable, str(ROOT / "tools/to_json.py"), str(tmp_path / name)], check=True, capture_output=True)
        assert json.loads((tmp_path / name).with_suffix(".json").read_text()) == expected
