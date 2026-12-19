# Delivery memberships under economies of density

Code, routing instances, and result files for the paper

> N. Moradi, "Unlimited or Quota? Designing Delivery Memberships Under Economies of Density."

The paper studies a retailer that sells delivery memberships (an unlimited plan, a plan with a quota of free deliveries,
or both) to customers who differ in impatience and in distance to a free pickup locker, when the cost of a home stop falls
with stop density. This repository holds everything needed to reproduce the tables and figures of the paper and of its
online supplement.

## Contents

| Path | Content |
|---|---|
| `code/` | Python scripts and the result files (`results_*.csv`) they read and write |
| `code/instances.zip` | 427 routing instances used to calibrate and validate the cost approximation |
| `figures/` | Figures 2 to 6 of the paper (PDF and PNG), as written by the scripts |
| `tables/` | LaTeX bodies of the tables of the paper and supplement, as written by the scripts |

## Requirements

Python 3.10 or later with `numpy`, `scipy`, `pandas`, and `matplotlib` (`pip install -r requirements.txt`).
[PyVRP](https://pyvrp.org) is needed only for the routing runs (`hgs_*.py`, `endogenous_pattern_validation.py`).
The table and figure scripts were run with Python 3.13, numpy 2.5, scipy 1.18, pandas 3.0, and matplotlib 3.11.

All scripts are run from the `code/` folder:

```
cd code
```

## Tables and figures from the stored results

The result files of every experiment are included, so the tables and figures can be rebuilt in a few seconds:

```
python make_tables_final.py        # Figures 4 and 5; Table 7; Tables S11 to S13 and S15
python make_tariff_outputs.py      # Figures 3 and 6; prints the numbers quoted in Section 5.3
python make_tariff_tables.py       # Tables 4, 5, 6, 8; Tables S16 to S22
python make_validation_tables.py   # Tables S1, S2, S3, S5, S6
python make_verify_tables.py       # Tables S8 and S9
python make_extra_tables.py        # Tables S4, S10, S14
python fig_v0b.py                  # Figure 2
```

Run `make_tables_final.py` first: it merges `results_final_A.csv` to `results_final_E.csv` into
`results_experiments_final.csv`, which other scripts read. Fonts in the figures depend on the matplotlib version.

| Item | Script | Result files |
|---|---|---|
| Figure 2 (identical customers) | `fig_v0b.py`, `v0_identical_v2.py` | none (closed form) |
| Figure 3 (results by density) | `make_tariff_outputs.py` | `results_final_A.csv`, `results_tariff_R1_*.csv` |
| Figure 4 (plan choice by type) | `make_tables_final.py` | `results_final_A.csv` |
| Figure 5 (sensitivity) | `make_tables_final.py` | `results_final_A.csv`, `results_final_B.csv` |
| Figure 6 (splitting cap) | `make_tariff_outputs.py` | `results_tariff_R2.csv`, `results_tariff_R1_*.csv` |
| Table 4 (stand-alone quota) | `make_tariff_tables.py` | `results_tariff_k_table.csv` |
| Table 5 (designs at density 20) | `make_tariff_tables.py` | `results_final_A.csv`, `results_tariff_R1_*.csv`, `results_tariff_screening_20.csv`, `results_tariff_noswitch_20.csv` |
| Table 6 (designs by density) | `make_tariff_tables.py` | `results_final_A.csv`, `results_tariff_R1_*.csv` |
| Table 7 (fleet capacity, carbon price) | `make_tables_final.py` | `results_final_C.csv` |
| Table 8 (customer cost, profit, emission cost) | `make_tariff_tables.py` | `results_final_A.csv`, `results_tariff_R1_*.csv` |
| Tables S1 to S3, S5, S6 (routing validation) | `make_validation_tables.py` | `results_ca_*.csv`, `results_hgs_*.csv` |
| Table S4 (stop pattern of the menu) | `make_extra_tables.py` | `results_endogenous_pattern.csv` |
| Tables S8, S9 (search verification) | `make_verify_tables.py` | `results_verify_*.csv`, `results_final_A.csv` |
| Table S10 (exact line searches in the fees) | `make_extra_tables.py` | `results_fee_vertex_check.csv` |
| Tables S11 to S13, S15 | `make_tables_final.py` | `results_final_B.csv`, `results_final_D.csv`, `results_final_E.csv`, `results_final_A.csv` |
| Table S14 (shipment friction, integer counts) | `make_extra_tables.py` | `results_final_F.csv` |
| Tables S16 to S22 | `make_tariff_tables.py` | `results_tariff_*.csv` |

Tables 1 to 3 and S7 contain no computed results.

## Scripts

**Model and search**

- `model_v1.py`: customers (impatience, Manhattan distance to the nearest locker), pay-per-delivery, the unlimited plan
  (Plan H), the quota plan (Plan G), the continuous-approximation cost per stop, emissions, and the search procedures for
  the menu (full grid over quota and credit, and the structured heuristic).
- `tariff_family.py`: fast fee solver for the wider design family with a member price per home stop beyond the allowance.
  A member price equal to the posted charge gives Plan G, a zero allowance gives the two-part tariff (Plan T), and both free
  give the three-part tariff.
- `v0_identical_v2.py`: identical customers (Proposition 1).

**Routing calibration and validation**

- `cw_sim.py`, `cw_sim2.py`: instance generation (uniform, clustered, center-concentrated) and Clarke-Wright with 2-opt.
- `hgs_benchmark.py`, `hgs_validation.py`, `hgs_holdout.py`: hybrid genetic search (PyVRP) on the calibration and hold-out
  batches, and the runs with additional seeds.
- `endogenous_pattern_validation.py`: routes for the stop pattern that the optimized menu generates.

**Experiments**

- `run_final.py A|B|C|D|E`: base case by density (A), one-at-a-time sensitivities (B), fleet capacity and carbon price (C),
  integer vehicle-days (D), alternative calibration (E). Each part writes `results_final_<part>.csv`.
- `run_extra.py`: per-shipment friction and integer shipment counts (`results_final_F.csv`).
- `verify_final.py`, `reoptimize_fees_E2.py`, `rerun_H.py`, `fee_vertex_check.py`: verification of the numerical search.
- `run_tariff.py R1|R2|R3|R4`: two-part and three-part tariffs by density (R1), splitting cap (R2), posted charge without
  a plan (R3), and the two-part tariff with one parameter changed at a time (R4). Each part writes
  `results_tariff_<part>.csv`. The stored R1 results come from two runs,
  `python run_tariff.py R1 10 5 30 3 15` and `python run_tariff.py R1 20 50 7 100 2`.
- `run_tariff_extras.py pickup|twogroup`: quota plan with pickup-only overage; population with two impatience groups.
- `analysis_screening.py`, `analysis_noswitch.py`, `analysis_k_table.py`: screening role of the quota inside the menu, the
  counterfactual menu in which the buyers of Plan H cannot switch, and the stand-alone quota against the shipment counts of
  the marginal joiner and the median member.

The experiment scripts are slow, which is why their result files are stored. Several of them are resumable (their header
says so): they keep the rows already in their result file and compute only the missing ones.

**Checks of the formal results**

- `stress_test_propositions.py`: brute-force search for counterexamples to Lemma 1, Propositions 1 to 3, and Corollary 1,
  with an implementation that shares no routine with `model_v1.py`. Its output is in `stress_test_output.txt`.
  A passing run checks the implementation and the reading of the statements. It is not evidence for the statements, which
  are proved in Appendix A of the paper.

## Instances

`code/instances.zip` contains the folder `instances/` with one file per instance. The file
`instances/{pattern}_n{n}_s{seed}.csv` holds the coordinates (`x`, `y`, in km) of `n` stops in a square of
10 km by 10 km; the depot is at (0, 5). Patterns: `uniform` (calibration batch), `uniformB` (hold-out batch), `clustered`,
`center` (center-concentrated), and `home` (uniform instances of the first Clarke-Wright runs).
Sizes range from 25 to 3,200 stops. No script reads these files: the routing scripts generate each instance from its seed
and write it to `instances/`.

## Contact

Nima Moradi, Leeds University Business School, University of Leeds (n.moradi@leeds.ac.uk).
