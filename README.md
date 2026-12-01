# Cristiano Ronaldo’s Champions League Legacy

CSE 163, Autumn 2026 · Rodrigo Li and Larry Zhang

We compare five UEFA career records and nine selected player-seasons, then analyze 1,619 main-draw Champions League fixtures from 2011–12 through 2023–24. The player tables and fixture archive have different units and coverage. The prediction target is three or more combined goals in a fixture.

## Run the project

Use **Python 3.12**. The final report was reproduced with Python 3.12.14 and the package versions in `requirements.txt`. The source data are included. After installing the dependencies, the analysis runs offline. From a terminal on macOS or Linux:

```bash
git clone https://github.com/yiranli7-code/CSE163-UCL-Data-Analysis.git
cd CSE163-UCL-Data-Analysis
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python collect_openfootball.py --local-root source_openfootball
python eda.py
python model.py
python final_analysis.py
python -m unittest discover -p 'test_*.py' -v
python -m flake8 *.py
```

For the downloaded project ZIP, open a terminal in its extracted project folder and start at the virtual-environment command. On Windows, use `py -3.12 -m venv .venv` and activate with `.venv\Scripts\Activate.ps1` in PowerShell. For lint on Windows use `python -m flake8 --exclude=.venv,.git,__pycache__ .`.

## Files

| File | Purpose |
| --- | --- |
| `collect_openfootball.py` | Reads the 13 local season texts, checks the match and group counts, and writes `data/matches_2011_2024.csv`. |
| `eda.py` | Validates fixtures, derives team form using strictly earlier dates, computes EDA and stage statistics, and produces the eight EDA figures. |
| `model.py` | Selects among six settings on validation F1, refits, scores the later seasons and writes predictions, metrics and training-form summaries. |
| `final_stats.py` | Computes player rates, checks season totals, estimates stage and trend effects and repeats estimates after omitting individual seasons. |
| `final_analysis.py` | Reconciles fixtures to season summaries and writes the six final figures and the machine-readable results. |
| `test_eda.py` | Parser, missingness, date order, season reset, bootstrap and archive checks. |
| `test_model.py` | Chronological splits, estimator training, confusion counts, single-class handling and isolation of the training summary. |
| `test_final_stats.py` | Synthetic statistical and reconciliation checks, including unequal season sizes and gaps between calendar years. |
| `make_report.py` | Optional generator for the historical Part 2 report. Running `python make_report.py` rebuilds `eda.pdf` from the current EDA and model outputs. |
| `source_openfootball/`, `data/` | Original season text and license, dated UEFA tables, parsed fixtures and the separately transcribed 2023–24 pilot. Source notes and checksums accompany the data. |
| `outputs/`, `figures/` | Match-level and seasonal summaries, model outputs and EDA graphics. |
| `final_outputs/`, `final_figures/` | Final numerical results and figures embedded in the Part 3 report. |
| `supporting_data/`, root-level CSV/JSON/PNG copies | Historical project snapshots. The full pipeline above uses the subdirectory inputs and regenerates its outputs. |

## Reproduce individual report results

| Report item | Where to find it |
| --- | --- |
| Figures 1 and 2, career totals and rates | `final_figures/01_career_contributions.png`, `02_appearance_rates.png` and the `players` array in `final_outputs/final_results.json`. Only three players have appearances. |
| Figure 3, selected campaigns | `final_figures/03_selected_peak_seasons.png` and `data/verified_peak_seasons.csv`. The Ronaldo panel uses numeric starting years. |
| Table 1, features by eventual outcome | `outputs/training_form_by_outcome.csv` contains means, medians, quartiles and group sizes for the 975 training fixtures. |
| Figure 4, stage association | `final_figures/05_stage_goal_frequency.png` and the `stage` object in the final JSON. Differences and bootstrap endpoints are proportions. Multiply by 100 for percentage points. |
| Figure 5 and Table 2, test performance | `final_figures/06_model_baseline.png` and `outputs/model_metrics.json`. In `outputs/test_predictions.csv`, cross-tabulate `high_scoring` (observed) with `predicted_high` (predicted). Class 1 means 3+ goals. |
| Figure 6, season trend | `final_figures/04_season_goal_trend.png`, `outputs/season_summary.csv` and the `trend` object in the final JSON. |

The full run reconciles **1,619 fixtures and 4,809 goals**, with 975/218/218 eligible fixtures in the training, validation and test sets. In the pinned environment, validation selects a depth-four random forest. It calls 216 of 218 test fixtures high-scoring, identifies 2 of 101 lower-scoring fixtures and has ROC-AUC 0.473. An earlier software environment selected logistic regression (ROC-AUC 0.495). Both runs found weak discrimination. Use the pinned versions and `outputs/model_metrics.json` for the Part 3 report.

The assignment requires the Part 3 **PDF** on Gradescope. The archived `eda.pdf` is the Part 2 submission.
