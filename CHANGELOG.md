# Changelog

## 0.2.0

- The page takes the user's data from PERD's file manager with **Permeability grid**, **Well list** and **Deck**, as JSON, in place of CSV and zip uploads. `tools/to_json.py` makes such files.
- `evaluate_layout`, `search_concepts` and `opm_search` accept the files as the new optional parameters `permeability_data`, `wells_data` and `deck_data` and read them from the file manager. Earlier parameters and all answers are unchanged.
- The workflow is built with perd-worker 0.10, so its worker and its page have read-only files, `/tmp` in memory and 50 MiB of scratch disk each.

## 0.1.0

- First version as a PERD workflow, built on MiniRes 0.3.3 by Patrick N. Raanes at commit 274bcde.
- Concept generation for waterfloods, with spacing rules, an NPV with prices, costs and a discount rate as parameters, random sampling, a surrogate on layout features compared with a mean predictor and a ridge model, surrogate screening and a short evolutionary refinement.
- The bundled Egg model is the sample, and an uploaded permeability grid and well list replace it.
- An optional mode runs OPM Flow on a 3D three-phase deck in batches, with the SPE9 deck from OPM/opm-tests as the sample.
- `minires/__init__.py` falls back on the version 0.3.3 when the package is imported from the folder without an install.
- The upstream README and changelog moved to `docs/`.
