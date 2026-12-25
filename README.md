# Field Development Concept Screening

This PERD workflow generates and ranks field development concepts for a waterflood. A concept is the number and the placement of the injectors and the producers. A reservoir simulator runs the waterflood of a concept, and the net present value (NPV) of its oil and water volumes scores it. A surrogate model on features of the layout screens thousands of random concepts, and a short evolutionary search refines the best of them with full simulations.

The default engine is [MiniRes](https://github.com/patnr/MiniRes), a lean 2D two-phase simulator by Patrick N. Raanes, with the Egg benchmark model as the bundled sample. An optional mode runs [OPM Flow](https://opm-project.org) on a 3D three-phase deck, with the SPE9 deck as the sample.

This workflow is a rework of [patnr/MiniRes](https://github.com/patnr/MiniRes) at commit `274bcde`, under the MIT licence of the original. The simulator in `minires/`, its examples and its tests are the work of Patrick N. Raanes and are kept unchanged, apart from a version fallback in `minires/__init__.py`. The upstream README is in `docs/UPSTREAM_README.md`.

## Method

The NPV of a MiniRes concept is

$$\mathrm{NPV} = \sum_{k=1}^{N} \frac{\Delta t \, (p_o q_{o,k} - c_w q_{w,k} - c_i q_{i,k})}{(1 + r)^{t_k / 365}} - c_{well} \, n_{wells}$$

where:

- $q_{o,k}$, $q_{w,k}$ and $q_{i,k}$ are the oil production, the water production and the water injection of step $k$ in m³/day
- $p_o$ is the oil price (126 USD/m³ by default), and $c_w$ and $c_i$ are the costs of produced water (19 USD/m³) and injected water (6 USD/m³)
- $r$ is the yearly discount rate (10 %), $t_k$ the end of step $k$ in days and $\Delta t$ the step length (30 days)
- $c_{well}$ is the cost of a well (0 by default, since the well count is fixed) and $n_{wells}$ the number of wells

The search runs in four stages.

1. The published layout and 60 random layouts are simulated. Random layouts keep at least 10 cells between wells and lie on active cells.
2. Three surrogates of the NPV are compared on 23 layout features, such as the local permeability at the wells, the distances between injectors, producers and the boundary, the share of pore volume nearer an injector than a producer, and a travel time proxy from the permeability on the lines between wells. The models are a mean predictor (the benchmark), a linear ridge model and a kernel ridge model. A 5-fold cross-validation on 80 % of the samples chooses the model, and the other 20 % score it as held-out data.
3. The chosen model screens 3,000 random layouts, and the 8 best are simulated.
4. Three rounds of mutation move one or two wells of the four best layouts. The surrogate ranks 240 mutants per round, and the 6 best are simulated.

The default search runs 87 simulations of 10 years and takes about two minutes on two cores.

## Results

**Reproduction of the original.** The script `examples/egg.py` of MiniRes publishes an RMS water-cut misfit within 0.01 per producer against the 3D ECLIPSE 100 solution of the Egg model, a mean oil-rate misfit of 4 to 6 % and a recovery of 0.57 of the oil in place against 0.59 in 3D. The rework reproduces 0.009, 0.010, 0.012 and 0.011 for the water cut, 4.2, 5.6, 4.2 and 3.6 % for the oil rate and a recovery of 0.572 against 0.590. All 198 tests of the original pass.

**Concepts on the Egg model**, over three seeds with the default settings, in MUSD over 10 years.

| Seed | Published layout | Median of 60 random layouts | Best random layout | Best concept |
| --- | --- | --- | --- | --- |
| 1 | 23.04 | 20.2 | 23.8 | 24.6 |
| 2 | 23.04 | 20.3 | 24.7 | 24.9 |
| 3 | 23.04 | 20.1 | 24.3 | 25.0 |

The best concepts beat the published layout by 7 to 9 % in NPV, but the best of the 60 random layouts already comes within 1 to 3 % of them. The surrogate is weak. The NPVs of random layouts spread by only about 2 MUSD, and the cross-validated R² of the chosen model was 0.23 to 0.44. On the held-out layouts its RMSE was 2.3, 1.7 and 2.7 MUSD against 1.7, 2.0 and 3.3 MUSD for the mean predictor, so it beat the mean in two of three seeds. Most of the gain comes from the random sampling and the refinement, and the screening stage adds little on this model. The best concepts put the producers near the edge of the egg and the injectors inside it, the reverse of the published pattern.

**OPM Flow on SPE9.** The stored ECLIPSE run of SPE9 matches OPM Flow within 1.4 % in the oil rate and 0.3 % in the gas-oil ratio, according to the owner of this listing. The rework measured mean relative differences of 0.03 % in FOPR and 0.07 % in FGOR at the 91 common report times. A run takes about 14 seconds. With oil at 60 USD/bbl, gas at 2.5 USD/Mscf, produced and injected water at 3 and 1 USD/bbl, 4 MUSD per well (the injector included) and a 10 % discount rate, the published layout with 25 producers is worth 1,143 MUSD. Three searches of 50 concepts each, with 6 to 25 producers, gave the following.

| Seed | Median of 24 random layouts | Best random layout | Best concept | Ridge CV RMSE | Mean CV RMSE |
| --- | --- | --- | --- | --- | --- |
| 1 | 631 | 945 | 1,163 | 73 | 216 |
| 2 | 779 | 982 | 1,120 | 75 | 194 |
| 3 | 756 | 993 | 1,157 | 117 | 258 |

The best concepts reach 98 to 102 % of the published layout, and all of them use the full 25 producers. On SPE9 the ridge surrogate is clearly better than the mean, with held-out R² of 0.88 and 0.71 in two seeds and −0.9 in the third. An earlier test by the owner reported 1,169 MUSD for the published layout. The rework gets 1,143 MUSD and could not find the convention behind the difference.

## Operations

| Operation | Kind | Content |
| --- | --- | --- |
| `search_concepts` | output stream | The MiniRes concept search, with the published layout, the random layouts, the surrogate scores, the screened and refined layouts and the best concept |
| `evaluate_layout` | output stream | One MiniRes simulation of a layout, with its rates per step, its NPV and its recovery |
| `egg_validation` | unary | The Egg model in 2D against the 3D ECLIPSE 100 reference, as in `examples/egg.py` |
| `sample_inputs` | unary | The Egg permeability grid and well list as CSV texts, in the formats that the operations accept |
| `opm_search` | output stream | A batch of an OPM Flow concept search, resumable from its JSON state, so that a call stays short |
| `opm_validation` | unary | SPE9 in OPM Flow against the stored ECLIPSE run |

A permeability grid of your own has one row per j and one column per i, in mD, where zero or an empty field marks an inactive cell. A well list has the columns name, type (INJ or PROD), i and j, with 1-based indices. An OPM deck of your own is one three-phase `.DATA` file with its include files. Its injectors stay, and its first producer gives the completion layers, the WELSPECS fields and the WCONPROD controls of the concept producers. The SCHEDULE section may use only WELSPECS, COMPDAT, WCONPROD, WCONINJE, TSTEP, DATES, TUNING, RPTRST, RPTSCHED, NEXTSTEP and END.

The method lives in `field_concepts.py` (MiniRes) and `opm_concepts.py` (OPM Flow), which import without PERD.

## A file of your own

On the page, press **Permeability grid**, **Well list** or **Deck**. The buttons offer the JSON files of PERD's file manager, and the operations read the chosen ones themselves. A grid is a list of rows, such as `[[812.0, 640.5, null], ...]`, a well list is a list of records, such as `[{"name": "INJ1", "type": "INJ", "i": 5, "j": 57}, ...]`, and a deck is an object whose `files` hold the texts by their paths. `python tools/to_json.py` makes them from a CSV file or a zipped deck, and the reservoir files of the gNN workflow work as well. In a call from Python, pass connected files as `permeability_data`, `wells_data` and `deck_data`, or CSV text and zip bytes as before.

## Limitations

- MiniRes is a 2D, immiscible, isothermal simulator without gravity. The Egg reduction averages the 7 layers, and its residual misfit to the 3D model comes from that flattening.
- Oil volumes are taken as stock-tank volumes, since MiniRes has no formation volume factor.
- The MiniRes concepts keep the published well count and rates (8 injectors at 79.5 m³/day and 4 producers at 395 bar). The well count is a parameter, but the controls are the same for all wells.
- The OPM mode moves only the producers. It keeps the injectors and the schedule of the deck.
- A search on one realization of the Egg ensemble ignores geological uncertainty.

## Data and terms

- `examples/egg.npz` holds realization 1 of the Egg model (Jansen, J. D., et al., 2014, The egg model, a geological ensemble for reservoir simulation, Geoscience Data Journal 1, 192 to 195, [doi:10.1002/gdj3.21](https://doi.org/10.1002/gdj3.21)), with the ECLIPSE 100 reference solution, from JutulDarcy's copy of the TU Delft deck. The data set ([doi:10.4121/uuid:916c86cd-3558-4672-829a-105c62985ab2](https://doi.org/10.4121/uuid:916c86cd-3558-4672-829a-105c62985ab2)) is under the 4TU General Terms of Use. It comes with the original repository.
- `examples/spe9/` holds the SPE9 deck (`SPE9_REF.DATA`, `SPE9_REF.GRDECL`, `PERMVALUES.DATA`) and its stored ECLIPSE summary (`eclipse-simulation/SPE9_CP.SMSPEC` and `.UNSMRY`) from [OPM/opm-tests](https://github.com/OPM/opm-tests) at commit `bc64864`. The SPE9 case is the ninth SPE comparative solution project (Killough, J. E., 1995). The opm-tests repository has no licence file at that commit, and the decks of its sister repository OPM/opm-data are under the Open Database License (ODbL). The owner of this listing chose to include the files.
- OPM Flow is installed from PyPI as `opm` and `opm-simulators` 2026.10, under the GNU GPL 3.0 or later. The simulations run in separate processes, and the workflow imports `opm.io` to read decks and summaries. The code of this rework stays under the MIT licence, and OPM is a requirement, not part of the repository.

## Credits

- MiniRes by Patrick N. Raanes, MIT licence, [github.com/patnr/MiniRes](https://github.com/patnr/MiniRes). Its numerics follow the Matlab codes of Aarnes, Gimse and Lie (2007).
- The Egg model by Jansen et al. (2014) at TU Delft.
- OPM Flow and the opm-tests data by the Open Porous Media initiative.
