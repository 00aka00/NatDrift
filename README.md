# NatDrift 2.1

**[Judged on the Wrong Windows: Drift Detectors on Consecutive Records](paper/NatDrift2-KDD2027-ACM.pdf)**  
Chenbo Lin · Newcastle University

NatDrift compares drift detectors on consecutive records and randomly sampled windows. It separates the effect of window sampling from the difference between injected changes and changes observed over time.

[Dataset catalog](results/datasets.csv) · [Source credits and licenses](benchmark/DATA_LICENSES.md) · [Experimental design](benchmark/notes/strict_protocols.md) · [Reproduction guide](benchmark/README.md)

## Start with the results

Open `index.html` locally to search all 82 study tables and inspect detector results offline. CSVs retain the original precision.

| Study | Inputs | Results |
|---|---|---|
| Chronological | [67 three-period tables](benchmark/data/periods/), 7,107,007 rows | [AUROC](benchmark/tables/strict_auroc.csv) · [Window scores](benchmark/results_strict/) |
| Whole-period holdout | The same tables, with fitting, calibration and selection confined to period one | [AUROC](benchmark/tables/frozen_auroc.csv) · [Window scores](benchmark/results_frozen/) |
| Documented events | [Seven prepared inputs and metadata for 15 events](benchmark/data/events/) | [Event summaries](benchmark/tables/strict_events.csv) · [Window scores](benchmark/results_strict_events/) |
| Development | [19 inputs](benchmark/data/stream/) from [32 sources](benchmark/notes/development.csv) | [Development results](benchmark/tables/development_scores.csv) |

Each of the 23 detectors receives 1,500 fitting records in both main splits. See [paired estimates](benchmark/analysis/estimates.csv), [individual detector comparisons](benchmark/analysis/by_detector.csv) and the [data guide](benchmark/DATASHEET.md).

## Reproduce the results

Run these commands from the repository root with Python 3.11. They use the included scores and write the reports to `reproduced/`.

```sh
python -m pip install -r benchmark/requirements.txt
python benchmark/code/strict_report.py --out reproduced
python benchmark/code/strict_report.py --frozen --out reproduced
python benchmark/code/strict_events.py --out reproduced
```

The [reproduction guide](benchmark/README.md) covers detector runs, tests and paper tables. To build the manuscript, run `latexmk -norc -pdf main.tex` in [paper/tex](paper/tex/).

## Citation

```bibtex
@misc{lin2026natdrift,
  author       = {Lin, Chenbo},
  title        = {Judged on the Wrong Windows: Drift Detectors on Consecutive Records},
  year         = {2026},
  howpublished = {\url{https://github.com/00aka00/NatDrift}},
  note         = {Preprint. NatDrift 2.1}
}
```

## Use and attribution

Software is distributed under [MIT](LICENSE). Authored scores and results are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Source datasets and the paper have separate terms. Consult the [source notices](benchmark/DATA_LICENSES.md) before reuse. Eight event inputs and 13 development inputs are omitted. The [machine-readable description](benchmark/croissant.json) accompanies the [source inventory](results/sources.csv).

The information used here was obtained free of charge from and is copyrighted by Retrosheet. Interested parties may contact Retrosheet at www.retrosheet.org.

Supported by National Energy SO Open Data. Housing & Development Board records are provided under the [Singapore Open Data Licence](https://data.gov.sg/open-data-licence).

## Contact

Send questions and corrections to [C.Lin28@newcastle.ac.uk](mailto:C.Lin28@newcastle.ac.uk). The [data guide](benchmark/DATASHEET.md#interpretation-and-responsible-use) lists the tables with demographic or location columns.
