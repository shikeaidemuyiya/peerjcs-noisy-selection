# peerjcs-noisy-selection

Pre-registered audit of model selection under label noise in tabular learning (PeerJ CS Stage 1 RR, D2=B).

## Layout

- `code/` — `config.py` (frozen pool/ladder/splits), `prepare_data.py`, `noise.py`, `sel_rules.py`, `run_one.py`, `run_pilot.py`, `calibrate.py`, `bench_throughput.py`, `pilot_projection.py`, `check_pool_quality.py`, `inspect_candidates.py`
- `configs/` — JSON snapshots of dataset/noise/pool/selector/analysis configs
- `data/` — `processed/` (pilot npz + SHA256 json), `frozen/` (splits, noise seeds)
- `checkpoints/pilot/` — atomic per-(dataset|scenario|seed) JSON checkpoints (resumable)
- `results/` — `pilot_realizations.jsonl`, `calibration.json`, `calibration_summary.txt`, `throughput_projection.json`, `projection_summary.json`, `pool_quality_small_n.json`
- `logs/` — run/calibration logs
- `g0_search/` — G0 novelty search scripts + `raw/` JSON archives
- Data cache: `D:\trae-workspace\data\openml\{id}\dataset_{id}.pq`

## Reproduce (PowerShell, Python 3.12)

```powershell
$py = "C:\Users\B525\AppData\Local\Programs\Python\Python312\python.exe"
$env:OMP_NUM_THREADS="1"; $env:OPENBLAS_NUM_THREADS="1"; $env:MKL_NUM_THREADS="1"
Set-Location D:\trae-workspace\projects\peerjcs-noisy-selection\code
& $py prepare_data.py        # download + freeze 4 pilot datasets (SHA256)
& $py run_pilot.py           # 32 realizations, 8 workers pinned to cores 8-15, BELOW_NORMAL
& $py calibrate.py           # Delta_eq, epsilon*, power, summary tables
& $py pilot_projection.py    # C_proj(L) summary
& $py check_pool_quality.py  # wdbc small-n pool quality check
& $py bench_throughput.py    # worst-case synthetic benchmark (n=10000, d=60, K=5)
```

Every realization = 7*|C| + 32 fits (L0: 305). Seeds derive from `zlib.crc32` (`noise.py`), splits and noise realizations are frozen under `data/frozen/`.

## Confirmatory run (post-IPA only)

The 2,400 confirmatory realizations (20 frozen primary datasets x 12 scenarios x 10 seeds, L0 = 39 configurations, 305 fits each) are **not** run before In-Principle Acceptance. Preparation only:

```powershell
& $py prepare_confirmatory_processed.py   # 20 frozen datasets -> data/processed_confirmatory/*.npz (preprocessing only; assert n/d/K/class counts against G1 freeze)
& $py run_confirmatory.py --list-only     # validate 2,400 unique tasks
& $py run_confirmatory.py --self-test     # end-to-end dry run on tiny synthetic data (not confirmatory data)
& $py run_confirmatory.py                 # after IPA: launch/resume; CPU monitor at 240/600 realizations, pause if projected > 750 CPU-h
```

Outputs: `checkpoints/confirmatory/*.json`, `results/confirmatory_realizations.jsonl`, `results/confirmatory_budget_monitor.json`, `results/confirmatory_status.json`, `logs/run_confirmatory.log`.

## Protocol

- `protocol/Stage1_Protocol_EN_v4.md` — English Stage 1 Registered Report protocol (frozen 2026-12-21), including Appendix A dataset list and SHA256 hashes, Appendix B configuration pool, Appendix C EM/cleanlab details, Appendix D pilot diagnostics, Appendix E design-planner answers.
- `protocol/G1_dataset_freeze_SHA256_zh.md` — G1 dataset freeze checklist (Chinese working record: inclusion criteria, verification, substitutions, SHA256).

## Status

Stage 1 protocol frozen; no confirmatory model fitting or noise injection has been performed. Confirmatory run (2,400 realisations, L0, B_max = 750 CPU-hours) starts only after In-Principle Acceptance.

Archive: release `v1.0.0-stage1` (commit `9432ecf5f73c936309fcc427fbe7f2c81c039b66`) is archived at Zenodo, version DOI [10.5281/zenodo.25481372](https://doi.org/10.5281/zenodo.25481372) (concept DOI 10.5281/zenodo.25481371).

## License

MIT (see `LICENSE`).
