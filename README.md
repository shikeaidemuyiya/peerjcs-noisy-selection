# peerjcs-noisy-selection

**When Labels Are Noisy in Model Selection: A Pre-Specified Audit of Tabular Cross-Validation and Noise-Correction Rules**

Pre-specified, publicly time-stamped audit of model selection under label noise in tabular learning. The frozen protocol was originally prepared for a PeerJ Computer Science Stage 1 Registered Report and archived on 2026-12-21 (Zenodo DOI `10.5281/zenodo.25481372`, GitHub tag `v1.0.0-stage1`, commit `9432ecf`). The study was subsequently executed and is reported as a standard Research Article targeted at the *International Journal of Machine Learning and Cybernetics* (Springer).

## Current status (updated 2026-12-28)

- **Pilot**: 4 datasets x 4 scenarios x 2 seeds = 32 realizations (9,760 fits), complete (2026-12-21).
- **Confirmatory run**: 20 frozen datasets x 12 scenarios x 10 seeds = **2,400 realizations**, **732,000 model fits**, completed 2026-12-25 23:58 (first start 2026-12-23 08:06; resumed from 1,306 checkpoints + 1,094 fresh).
  - 0 errors, 0 missing cells; EM converged 2,400/2,400 with no S9 fallback; cleanlab 2.9.0 backend in 2,400/2,400.
  - Final cumulative process CPU time **265.88 CPU-hours** against the pre-declared budget `B_max = 750` CPU-hours (fit wall-clock sum 254.78 h; per-realization wall-clock sum 290.88 h; these are not CPU-hour totals).
- **Primary analysis**: `code/analyze_confirmatory.py` -> 19 pre-specified tests (Holm within H1-H4 families, dataset-level paired Wilcoxon/TOST, BCa 95% CI, paired sign counts/dominance, wild cluster bootstrap sensitivity, full epsilon-grid sensitivity).
- **Supportive analysis**: `code/analyze_confirmatory_supportive.py` -> LMMs (3 admissible, 4 boundary, 12 singular-matrix numerical failures reported under the pre-declared fallback) and two-part MisSel/conditional-regret models.
- **Exploratory mechanism re-summaries (zero new training)**: `code/exploratory_mechanism.py` -> switch-decision analysis (S9 changed 19.0% of selections; 63.4% of those changes harmful), class-conditional vs instance-dependent noise layers, S9b/S13a/S13b/pruning retention, S12 crossover, epsilon-grid and test discretisation.
- **Manuscript**: `paper/main.tex` + `paper/main.pdf` (38 pages incl. appendices; LaTeX source with `sn-jnl.cls`, `sn-mathphys-num.bst`; `paper/IJMLC_submission_source.zip`).
- **Archival note**: the frozen protocol is v1.0.0-stage1 (DOI `10.5281/zenodo.25481372`, archived 2026-12-21). Confirmatory code, results and manuscript are in this repository and archived at Zenodo DOI `10.5281/zenodo.25709229` (version `v2.0.0-confirmatory`, archived 2026-12-28; concept DOI `10.5281/zenodo.25481371`; GitHub release `v2.0.0-confirmatory`).

## Layout

- `code/` — frozen simulation code (`config.py`, `noise.py`, `sel_rules.py`, `run_one.py`, `run_pilot.py`, `calibrate.py`, ...), confirmatory pipeline (`run_confirmatory.py`, `preflight_confirmatory.py`), analyses (`analyze_confirmatory.py`, `analyze_confirmatory_supportive.py`, `exploratory_mechanism.py`), figures (`make_figures.py`).
- `protocol/Stage1_Protocol_EN_v4.md` — frozen protocol v4 (English).
- `data/frozen/` — `confirmatory_datasets_frozen.json`, `confirmatory_processed_manifest.json`, `splits/*.npz` (8 pilot + 200 confirmatory; the latter materialised at confirmatory run start and hashed).
- `results/` — `confirmatory_realizations.jsonl` (2,400 realizations, 732,000 fits), `confirmatory_analysis.json/.txt`, `confirmatory_supportive.json/.txt`, `exploratory_mechanism.json/.txt`, budget monitor/status/preflight, plus pilot files.
- `paper/` — manuscript LaTeX source, bibliography, class/bst, figures, compiled `main.pdf`, submission source zip.
- `logs/` — pilot/confirmatory/analysis run logs.
- `g0_search/` — G0 scoping search scripts and raw JSON archives.
- Raw OpenML datasets are not redistributed; OpenML identifiers, versions, preprocessing scripts and SHA-256 hashes are recorded in `data/frozen/`.

## Confirmatory design (frozen)

- 20 tabular classification datasets (10 binary, 10 multiclass; OpenML versions fixed).
- Per (dataset, seed): 10% generator / 50% noisy training / 15% noisy validation / 20% clean test / 5% clean reference validation.
- Noise injected into the pooled 65% training+validation set: N0 clean; N1 symmetric eta in {0.1,0.2,0.3}; N2 class-asymmetric; N3 instance-dependent (clean HGB generator); N3b instance-dependent (noisy generator, eta in {0.2,0.3}).
- Candidate pool: 39 configurations (HGB 12, XGBoost 6, RF 8, kNN 5, LR 4, MLP 4); 305 fits per realization.
- Selection rules S1-S13b (15 rules) plus pool oracle; co-primary endpoints clean-test regret (P1) and MisSel at epsilon* = 0.01 (P2).
- Primary inference: dataset-level paired Wilcoxon/TOST, BCa 95% CI (10,000 resamples), paired sign counts/dominance, Holm within H1 (6), H2 (3), H3 (6), H4 (4); wild cluster bootstrap (999 draws) sensitivity.

## Reproduce

```powershell
$py = "C:\Users\B525\AppData\Local\Programs\Python\Python312\python.exe"
$env:OMP_NUM_THREADS="1"; $env:OPENBLAS_NUM_THREADS="1"; $env:MKL_NUM_THREADS="1"
Set-Location D:\trae-workspace\projects\peerjcs-noisy-selection\code

# frozen settings / data preprocessing
& $py prepare_confirmatory_processed.py
& $py preflight_confirmatory.py
& $py run_confirmatory.py --list-only

# confirmatory run (resumable; completed run is in results/)
& $py run_confirmatory.py

# analyses and figures
& $py analyze_confirmatory.py
& $py analyze_confirmatory_supportive.py
& $py exploratory_mechanism.py
& $py make_figures.py
```

Compile the manuscript with pdflatex + bibtex + pdflatex x2 from `paper/` (MiKTeX or TeX Live).

## Key pointer results

- H1a (S3 high N2/N3 vs N0): regret +0.0200 (BCa 95% CI 0.0138-0.0321, Holm p=0.00027); MisSel +0.3413 (CI 0.2463-0.4300, Holm p=0.00035).
- H1b_P1 (S3 high N1 vs N0, TOST): +0.0054 (90% CI 0.0023-0.0085), within margin 0.0113, Holm p=0.0152; H1b_P2 inconclusive.
- H1c (S3 N2/N3 vs N1): regret +0.0146 (Holm p=0.0015); MisSel +0.2263 (Holm p=0.0012); exploratory decomposition shows the pooled contrast is driven mainly by N3.
- H3: S9 vs S3 not significant (regret +0.0006, Holm p=1; changed-case win share 36.6%); S8 oracle point estimates -0.0041 (Holm p=0.075) and -0.0413 (Holm p=0.229); S13b much worse (+0.0411 regret, +0.3313 MisSel; one-sided pre-specified direction p=1, descriptive degradation).
- S12 (separate 5% clean reference set) crossover: helps only in N3/N3b at eta >= 0.2 and worsens 8 of 12 scenarios.

## Code freeze / deviations

- Relative to tag `v1.0.0-stage1`: `code/noise.py` and `code/sel_rules.py` are unchanged (zero diff); `config.py` adds confirmatory scenario/seed constants and sets `B_MAX_CPU_H=750`; `run_one.py` makes worker count/output paths environment-overridable; `run_confirmatory.py` only adds budget-monitor resume de-duplication.
- All deviations and pre-specified-but-not-performed optional analyses (E4b, validation-only noise, clean-then-retrain) are listed in the manuscript Appendix G and `paper/main.tex` / `33_IJMLC修订稿说明_审读意见落实.md`.
