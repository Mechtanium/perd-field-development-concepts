"""Grids and decks from PERD's file manager.

The file manager takes JSON alone. A permeability grid is a list of rows there, each a list of numbers with ``null`` for an inactive cell. A deck is an object whose ``files`` hold the text of the .DATA file and its include files by their paths, or ``{"base64": "..."}`` for a file that is no text. ``tools/to_json.py`` makes both, and the reservoir files of the gNN workflow have the same ``files``.
"""

from __future__ import annotations

import base64
import binascii
import io
import zipfile
from typing import Any


def grid_text(data: Any) -> str:
    """The rows of a grid as CSV text without a header."""
    if not data.is_records or len(data) > 40_000:
        raise ValueError(f"{data.name} is no grid. A grid is a list of at most 40,000 rows, one per j, with one permeability in mD per i.")
    lines = []
    for number, row in enumerate(data.records(), 1):
        if not isinstance(row, list) or not all(v is None or isinstance(v, (int, float)) for v in row):
            raise ValueError(f"Row {number} of {data.name} is no list of numbers. A grid has one row per j with one permeability in mD per i.")
        lines.append(",".join("" if v is None else repr(v) for v in row))
    return "\n".join(lines)


def deck_zip(data: Any) -> bytes:
    """The files of a deck as a zip file, which the workflow unpacks and checks."""
    document = data.json()
    files = document.get("files") if isinstance(document, dict) else None
    if not isinstance(files, dict) or not files:
        raise ValueError(f"{data.name} is no deck. A deck is an object whose files hold the .DATA file and its include files. tools/to_json.py in this workflow's repository makes one from a zip file.")
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, body in files.items():
            try:
                content = base64.b64decode(body["base64"], validate=True) if isinstance(body, dict) else body.encode()
            except (KeyError, TypeError, AttributeError, binascii.Error):
                raise ValueError(f"The file {name} of {data.name} is neither text nor base64.") from None
            archive.writestr(name, content)
    return out.getvalue()


def wells_of(text: str, data: Any) -> str:
    """The well list of a call: that of the user's file if one came with it, else ``text``. The reader takes the columns by their order."""
    if data is None:
        return text
    columns = ("name", "type", "i", "j")
    missing = [c for c in columns if c not in data.columns]
    if missing:
        raise ValueError(f"{data.name} has no field {', '.join(missing)}. A well list is a list of records with the fields name, type (INJ or PROD), i and j.")
    return "\n".join([",".join(columns), *(",".join(str(v) for v in record) for record in data.records(fields=columns))])


def grid_of(text: str, data: Any) -> str:
    """The grid of a call: that of the user's file if one came with it, else ``text``."""
    return text if data is None else grid_text(data)


def deck_of(archive: bytes, data: Any) -> bytes:
    """The deck of a call: that of the user's file if one came with it, else ``archive``."""
    return archive if data is None else deck_zip(data)


def deck_document(archive: bytes) -> dict:
    """A zipped deck as a JSON document."""
    files: dict[str, Any] = {}
    with zipfile.ZipFile(io.BytesIO(archive)) as source:
        for info in source.infolist():
            if info.is_dir():
                continue
            body = source.read(info)
            try:
                files[info.filename] = body.decode("utf-8")
            except UnicodeDecodeError:
                files[info.filename] = {"base64": base64.b64encode(body).decode()}
    return {"format": "eclipse-deck", "files": files}


def grid_rows(text: str) -> list[list[float | None]]:
    """The rows of a grid from CSV text without a header."""
    rows = [line.replace(";", ",").split(",") for line in text.strip().splitlines() if line.strip()]
    return [[float(v) if v.strip() and v.strip().lower() != "nan" else None for v in row] for row in rows]
