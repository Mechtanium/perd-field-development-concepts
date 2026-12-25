"""Turn a grid, a well list or a deck into the JSON that PERD's file manager takes.

    python tools/to_json.py wells.csv            # a list of records, wells.json
    python tools/to_json.py permeability.csv     # no header line: a list of rows
    python tools/to_json.py deck.zip             # the .DATA file and its include files
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from deck_files import deck_document, grid_rows  # noqa: E402
from user_files import json_text, records_of  # noqa: E402


def main(arguments: list[str]) -> None:
    if not 1 <= len(arguments) <= 2:
        raise SystemExit(__doc__)
    source = Path(arguments[0])
    target = Path(arguments[1]) if len(arguments) > 1 else source.with_suffix(".json")
    if target.resolve() == source.resolve():
        raise SystemExit("The result needs another name than the source.")
    if source.suffix.lower() == ".zip":
        document = deck_document(source.read_bytes())
        target.write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")
        print(f"{target}: {len(document['files'])} files")
        return
    text = source.read_text(encoding="utf-8-sig", errors="replace")
    try:
        records = grid_rows(text)
        kind = "rows"
    except ValueError:  # a header line, so a table
        records = records_of(text)
        kind = "records"
    target.write_text(json_text(records), encoding="utf-8")
    print(f"{target}: {len(records):,} {kind}")


if __name__ == "__main__":
    main(sys.argv[1:])
