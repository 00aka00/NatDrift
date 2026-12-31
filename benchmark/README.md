# Running NatDrift

Use Python 3.11 with the versions in [requirements.txt](requirements.txt). Run the commands from this directory. The reports read the released scores and need no network connection.

## Recreate the comparisons

```sh
python -B code/strict_tests.py
python -B code/strict_report.py --out ../reproduced
python -B code/strict_report.py --frozen --out ../reproduced
python -B code/strict_budget.py --out ../reproduced
python -B code/strict_budget.py --frozen --out ../reproduced
python -B code/strict_events.py --out ../reproduced
```

The chronological split fits on early P2 records. The whole-period split fits and selects within P1, then tests on P2 and P3. See the [protocol](notes/strict_protocols.md) for details and [tables/](tables/) for the released output.

## Recreate the paper tables

```sh
python -B -X utf8 analysis/paired.py .
python -B -X utf8 analysis/rank_scope.py .
python -B -X utf8 analysis/make_tables.py .
```

These scripts write derived CSVs to `analysis/` and typeset tables to `tex/`. The last step uses `tex/tab_detectors.tex` and `tex/tab_detector_repairs.tex` as inputs. [ANALYSIS.md](analysis/ANALYSIS.md) describes the columns. The paper source is in [paper/tex](../paper/tex/).

## Recompute detector scores

```sh
python -B code/strict_run.py --jobs 4 --out ../rerun-chronological
python -B code/frozen_run.py --jobs 4 --out ../rerun-whole-period
```

Use `--results` with the corresponding reporting command to read a new score directory. The original window scores are in `results_strict/`, `results_frozen/` and `results_strict_events/`. Each NPZ records the stage indices and scores for one table. Results for the original unequal-history designs and ablations are in `results_periods*/` and `results_events*/`.

## Try another method

From `code/`, run `python -B bench.py --test` for a detector and a feature-selection example. A detector returns one score per window, with larger values indicating more change. The original protocol is implemented in `periods.py`, with detector and repair interfaces in `bench.py`. Use `--tables development` for tuning.

## Additional sources

All 67 primary inputs are present. Eight event series are released as scores only. [Event dates](notes/event_dates.md) and the JSON files in `data/events/` give their sources. `python -B events.py build`, run from `code/`, downloads them from the publishers and overwrites local copies.

For the remaining 13 development inputs, follow the [publisher links](notes/development.csv) and check source terms. Keep the source order or sort by the listed fields. Publishers may have changed these files since collection. None of the downloads is needed to reproduce the reported results.
