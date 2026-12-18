# NYC Facade Risk Classification

Can building characteristics and previous violations help rank New York City facade filings by their likelihood of an Unsafe rating? This course project combines public NYC datasets and compares several machine learning models on historical inspection records.

**This is a retrospective research prototype, not a tool for determining whether a building is safe.** Current PLUTO data is joined to historical filings; characteristics may have changed after an inspection. A building-level holdout is not a future-time validation, and the recorded label is an inspector's finding rather than a direct measurement of risk.

## Data and approach

- **Facade compliance filings:** outcomes and filing characteristics.
- **PLUTO:** building and tax-lot characteristics.
- **DOB ECB violations:** violations dated before each filing.

The analysis treats Unsafe as the positive class and Safe and SWARMP as the negative class. It retains initial filings and splits by building so a building does not appear in both training and test sets. Three feature stages compare filing features alone, with PLUTO features, and with earlier violations. Model preprocessing and cross-validation are described in the notebooks and code.

## Results from this archived run

The source project reports **53,498 filings from 15,795 buildings**. The table below reports the full-feature test results saved in `results/comparison_table.csv`; these are not results from a new run.

| Model | ROC AUC | Unsafe recall | Unsafe precision |
| --- | ---: | ---: | ---: |
| Naive Bayes | 0.708 | 0.419 | 0.483 |
| Random Forest | 0.806 | 0.603 | 0.557 |
| Neural network | 0.786 | 0.377 | 0.755 |
| kNN, distance-weighted | 0.761 | 0.207 | 0.822 |

Other project versions use different source snapshots and experiments; their results should not be mixed with these figures. Results will change when the underlying data or software changes. See the saved comparison table and report notebook for other feature stages and metrics.

## Getting started

Python 3.10 or later is recommended. From the repository root:

```bash
python -m venv .venv
```

On Windows PowerShell, activate it with `.\.venv\Scripts\Activate.ps1`; on macOS/Linux, use `source .venv/bin/activate`. Then:

```bash
python -m pip install -r requirements.txt
python -m src.download_data
python -m src.data_check
python -m src.build_table
python -m src.run_models
```

Downloads can be large. The archived raw files are not included, so current NYC Open Data downloads may differ from the original snapshot. City schemas may change; inspect the data check before proceeding. Notebook execution requires Jupyter (`jupyter notebook notebooks/`). End-to-end execution against current live downloads has not been verified for this repository.

## Repository guide

- `notebooks/00_final_report.ipynb`: report, figures and model interpretation.
- `notebooks/01_naive_bayes.ipynb` through `05_comparison.ipynb`: model analyses and comparison.
- `src/`: downloading, validation, feature construction, training and evaluation.
- `results/`: archived metrics and source manifests, without raw property data.
- `tests/`: small synthetic fixtures and download tests; synthetic data is not used for reported results.

## Sources

- [DOB facade compliance filings](https://data.cityofnewyork.us/d/xubg-57si)
- [PLUTO land-use data](https://data.cityofnewyork.us/d/64uk-42ks)
- [DOB ECB violations](https://data.cityofnewyork.us/d/6bgk-3dad)

## Attribution

CS 513 group project, Stevens Institute of Technology. Source headers are preserved. Results describe the archived group analysis; individual contributions should be described separately.
