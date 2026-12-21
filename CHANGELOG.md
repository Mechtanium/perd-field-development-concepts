# Changelog

## 0.1.0

- First version as a PERD workflow, built on MiniRes 0.3.3 by Patrick N. Raanes at commit 274bcde.
- Concept generation for waterfloods, with spacing rules, an NPV with prices, costs and a discount rate as parameters, random sampling, a surrogate on layout features compared with a mean predictor and a ridge model, surrogate screening and a short evolutionary refinement.
- The bundled Egg model is the sample, and an uploaded permeability grid and well list replace it.
- An optional mode runs OPM Flow on a 3D three-phase deck in batches, with the SPE9 deck from OPM/opm-tests as the sample.
- `minires/__init__.py` falls back on the version 0.3.3 when the package is imported from the folder without an install.
- The upstream README and changelog moved to `docs/`.
