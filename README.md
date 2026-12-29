# Risk-Aware Multi-Period Hotel Overbooking Optimization

**Using Machine Learning and Genetic Algorithms**  
CM4607 — Computational Intelligence | Part A coursework

## 1. Overview

Hotels face uncertain reservation cancellations and arrivals. Accepting too few reservations can leave rooms unused, while accepting too many can cause costly guest relocations. This project develops a notebook-based computational methodology and interactive Streamlit decision-support prototype that combines cancellation probability prediction, Monte Carlo simulation and genetic algorithms (GAs) to select reservations while controlling relocation risk.

The decision problem uses 100 candidate reservations across 14 nights, with room-type-specific capacity and protected existing commitments. A binary acceptance chromosome creates a search space of 2^100 (approximately 1.27 × 10^30) possible policies. Evaluating each policy across uncertain future scenarios makes exhaustive enumeration impractical at this scale. A GA provides a heuristic search rather than a guarantee of global optimality.

## 2. System architecture

### Holistic architecture

![Holistic AI system architecture](docs/diagrams/holistic_system_architecture.png)

### Detailed modularized architecture

![Detailed modularized system architecture](docs/diagrams/modularized_system_architecture.png)

Editable Draw.io sources are retained alongside both PNG files in `docs/diagrams/`.

## 3. Dataset and operational scope

The Hotel Booking Demand dataset contains 119,390 records and 32 original variables, covering City Hotel and Resort Hotel. The study focuses on City Hotel (79,330 records), room types A, D and F, lead times of 0–60 days and stays of 1–14 nights. The original cancellation indicator is the prediction target.

Place the unchanged `hotel_bookings.csv` in `data/raw/`. The setup script checks its SHA-256 fingerprint against the original experimental dataset.

The chronological fixed-gap partitions contain 12,594 training, 1,823 validation, 2,254 calibration and 4,564 test records. A 74-day maturity gap accounts for the maximum lead time and stay duration. The subsequent planned-departure maturity analysis recovers additional eligible development records for the selected model. Booking dates are estimated from arrival dates and lead times; outcome-dependent fields are excluded from the predictors.

## 4. Project structure

```text
CM4607 Risk_Aware_Hotel_Overbooking_Optimization/
├── config.py                 # Project paths, metadata and default seed
├── main.py                   # Setup and raw dataset integrity check
├── requirements.txt          # Original Windows environment freeze
├── requirements-ui.txt       # Streamlit interface dependencies
├── app.py                    # Interactive seven-page application
├── .streamlit/
│   └── config.toml           # Application theme
├── README.md
├── .gitignore
├── data/
│   ├── raw/
│   └── processed/
│       ├── feature_engineering/
│       ├── ml_training/
│       └── probability_calibration/
├── notebooks/                # Nine sequential implementation notebooks
├── models/
│   ├── initial_ml/
│   ├── tuned/
│   ├── temporal_robustness/
│   └── calibration/
├── results/
│   ├── figures/
│   ├── tables/
│   └── optimization/
│       ├── notebook07/
│       └── notebook08/
├── docs/
│   └── diagrams/
├── src/
│   ├── __init__.py
│   └── live_optimizer.py     # Live computational engine
└── tests/                    # Reserved directory; currently empty
```

The notebooks contain the research implementation and embedded validation checks. `main.py` verifies setup and dataset integrity; `app.py` launches the interactive prototype and calls `src/live_optimizer.py` for live optimization. Automated interface checks were executed during final verification; no standalone automated test suite is bundled.

## 5. Installation and execution

The experimental environment used Windows and Python 3.11.5. Open PowerShell in the project root. To create a separate environment using an installed Python 3.11 interpreter:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python --version
python -m pip install -r requirements.txt
python -m pip install -r requirements-ui.txt
python -m pip check
python main.py
```

Alternatively, activate the existing compatible experimental environment. The requirements file preserves the original package freeze; installation in a new environment has not been independently verified. If activation is restricted, use the environment's Python executable directly. The setup check should report 13/13 passed when the original dataset and required directories are available.

Open the project folder in VS Code with Python and Jupyter support, or launch JupyterLab using `python -m jupyterlab`. Select the compatible environment as the notebook kernel. For full reproduction, restart each notebook kernel, run all cells in order, check the validation outputs and save the executed notebook before continuing.

| Order | Notebook | Purpose |
|---|---|---|
| 1 | `01_data_understanding_and_analysis.ipynb` | Data audit, exploratory and operational analysis |
| 2 | `02_preprocessing_and_features.ipynb` | Cleaning, eligibility, temporal partitions and features |
| 3 | `03A_ml_model_development.ipynb` | Model comparison and hyperparameter tuning |
| 4 | `03B_ml_temporal_robustness.ipynb` | Temporal robustness and final model selection |
| 5 | `04_probability_calibration.ipynb` | Calibration, test evaluation and probability export |
| 6 | `05_environment_and_simulation.ipynb` | Hotel environment and Monte Carlo scenarios |
| 7 | `06_genetic_algorithm.ipynb` | Initial GA and baseline comparisons |
| 8 | `07_evaluation_and_robustness.ipynb` | Independent evaluation, stress tests and improved GA |
| 9 | `08_final_integrated_system.ipynb` | Robust optimization, approval, final audit and decisions |

Notebook 03A includes 166 tuning configurations and 830 cross-validation fits; allow sufficient execution time (approximately 17–22 minutes in recorded runs, hardware dependent). Later notebooks depend on upstream artifacts. Rerunning can overwrite generated outputs and change artifact fingerprints. Reproduce downstream stages in order when upstream artifacts change. Do not manually delete required inputs. Keep a backup of the submitted results before reproduction.

For a demonstration, use the Streamlit application with the retained trained models and experimental artifacts. No notebook rerun or model retraining is required. Notebook 08 can be rerun separately for research reproduction with its verified upstream artifacts intact; it clears previous decision exports and completion summary before generating new approved recommendations. Back up the submitted results before doing so.

## 6. Interactive application

### Launch and demonstration

From the project root, with the compatible Python environment activated:

```powershell
python -B -m streamlit run app.py --server.address 127.0.0.1 --server.port 8504 --browser.gatherUsageStats false
```

Open http://localhost:8504 in a browser. If the port is occupied, choose another available port. Stop the server with Ctrl+C. The tested UI dependencies are Streamlit 1.69.0, pandas 3.1.2 and Altair 6.4.0, as recorded in `requirements-ui.txt`. Both requirements files are needed for a new environment.

| Page | Purpose |
|---|---|
| Run Optimization | Configure demand, execute the live pipeline and inspect approved recommendations |
| System Overview | Saved final policy metrics and architecture diagrams |
| Machine Learning & Calibration | Saved model comparisons, calibration and evaluation evidence |
| Optimization Results | Saved strategy comparisons, financial results and approval evidence |
| Risk and Robustness | Saved uncertainty, capacity and independent audit evidence |
| Reservation Decisions | Saved reservation decisions, search, filtering and CSV export |
| Genetic Algorithm Performance | Saved GA run summaries, convergence and benchmark evidence |

### Live workflow

1. Select low, moderate or high demand pressure (ratios 0.90, 1.25 and 1.60 respectively).
2. Review the fixed experimental settings: 100 candidate reservations, 14 nights, room capacities A=150, D=40 and F=5, 2% internal GA risk limit and 5% operational risk limit.
3. Click Run Optimization. The application loads the trained Random Forest and sigmoid calibrator, replays probability inference, generates simulation scenarios, executes robust GA search and comparator evaluation, independently approves a policy and conducts a separate final audit.
4. Inspect the selected policy, expected contribution, financial gain, risk bound, acceptance counts and audit evidence.
5. Search by reservation ID or filter by decision. Download the approved binary decisions as CSV (`record_id`, `accept`, where 1 means accept and 0 means reject). Failed final audits block recommendations.

Live execution uses the retained experimental candidate batch and one selected demand environment; it does not retrain the model or accept arbitrary new bookings. The six research pages display saved evidence, not newly computed experiments. Live results are held in the application session; changing demand must not display stale results from another environment.

Recorded final live verification runtimes were 70.4 seconds (low), 62.0 seconds (moderate) and 48.0 seconds (high); runtime varies by hardware and workload. The application is a local academic prototype, not a production booking service.

## 7. Predictive intelligence

Seven model families are compared: dummy baseline, Logistic Regression, Random Forest, HistGradientBoosting, XGBoost, LightGBM and CatBoost. Model selection uses chronological validation and Brier score rather than classification accuracy alone, because the optimizer requires probabilities.

The selected model is a Random Forest with 300 trees, maximum depth 8, minimum leaf size 20, square-root feature sampling and seed 42. It uses 16 predictors and 14,803 planned-departure-mature training records. Predictors cover lead time, stay duration, guest counts, arrival weekday encoding, reserved room type, meal, market segment, distribution channel and customer type. Fitted preprocessing is contained in the model pipeline.

Sigmoid calibration is fitted on validation predictions, selected using the calibration partition and evaluated on the reserved test partition. Show-up probability is calculated as `p_show = 1 - p_cancel`.

| Metric | Result |
|---|---:|
| Weighted temporal CV Brier score | 0.190713 |
| Historical CV baseline Brier score | 0.202660 |
| CV Brier skill | 5.89% |
| Reserved test records | 4,564 |
| Raw test Brier score | 0.181645 |
| Sigmoid test Brier score | 0.181754 |
| Historical test Brier score | 0.199641 |
| Test ROC-AUC | 0.6930 |

Sigmoid calibration was retained according to the predefined selection procedure. It did not improve the raw model's Brier score on the reserved test set. The exported probabilities support stochastic reservation evaluation rather than hard cancellation classification.

## 8. Hotel simulation and genetic algorithm

The simulated hotel uses reference capacities of 150, 40 and 5 rooms for types A, D and F respectively. Existing commitments reduce available capacity and are protected. Low, moderate and high demand-pressure environments use the same candidate batch with different available capacity. Each accepted reservation requires one room of its reserved type for its entire stay.

Financial contribution is accommodated stay revenue minus operating costs and relocation costs. The simulation uses representative nightly rates of €88.50, €114.30 and €171.00 for A, D and F, operating costs of 25% and relocation costs of 200% of the simulated stay revenue. These are modelling assumptions, not verified hotel accounts.

| GA setting | Value |
|---|---|
| Framework | DEAP |
| Chromosome | 100 binary genes (1 accept, 0 reject) |
| Population / generations | 60 / 60 |
| Tournament size | 3 |
| Two-point crossover probability | 0.8 |
| Mutation probability | 0.3 |
| Per-gene bit-flip probability | 0.01 |
| Elites | 2 |
| Experimental seeds | 42, 43, 44 |
| Initial empirical risk limit | 5% |
| Final robust internal risk limit | 2% |
| Operational risk limit | 5% |

The GA initializes baseline and random chromosomes, evaluates scenario-based fitness, selects parents, generates offspring using crossover and mutation, evaluates offspring and retains elites. Fitness is lexicographic: prioritize feasibility, minimize risk violation and maximize expected contribution. The final robust GA uses independent-condition mean contribution and worst-condition relocation risk.

The initial GA uses 200 optimization scenarios and 2,000 independent evaluation scenarios. The final robust system evaluates four uncertainty conditions: independent arrivals, correlated arrivals (latent correlation 0.25), adverse arrivals (show-up probability increased by 0.05 and clipped), and correlated adverse arrivals.

The final system uses 1,000 optimization, 5,000 independent approval and 5,000 separate final audit scenarios per condition. Approval requires positive independent contribution improvement over the conservative baseline and multiplicity-adjusted one-sided Wilson risk upper bounds no greater than 5% in all conditions. If no eligible alternative exists, the conservative policy is selected. The frozen policy is audited without reselection; failed audit blocks recommendation export.

## 9. Experimental findings

The initial GA found policies with empirical optimization relocation risks of 3.5% (moderate) and 5.0% (high). Independent evaluation increased these estimates to 5.35% and 8.9%, demonstrating the need for independent risk validation. The exact 12-reservation benchmark gave an optimum of €1,257.81; the best GA achieved €1,214.66 (96.57% of the optimum). This small benchmark does not establish optimality for 100 reservations.

The improved optimization in Notebook 07 used a stricter internal risk threshold and larger scenario sample. Its approval process retained conservative policies. Notebook 08 extends the approach with robust search across four uncertainty conditions and adjusted risk bounds.

### Final independently audited policies (Notebook 08)

| Metric | Low pressure | Moderate pressure | High pressure |
|---|---:|---:|---:|
| Selected policy | Conservative | Robust GA | Robust GA |
| Accepted reservations | 100 | 90 | 80 |
| Expected contribution | €13,280.30 | €11,822.16 | €10,269.37 |
| Gain over conservative baseline | €0.00 | €303.19 | €188.33 |
| Percentage gain | 0.00% | 2.63% | 1.87% |
| Observed relocation risk | 0% | 0% | 0% |
| Worst adjusted risk upper bound | 0.139% | 0.139% | 0.139% |
| Final audit | Pass | Pass | Pass |

All final policies are feasible even if every accepted reservation shows up. Therefore, the final gains reflect improved reservation selection, not actual capacity-exceeding acceptance. Zero observed relocation events in simulated scenarios do not prove zero real-world risk.

## 10. Important outputs and verification

- `data/processed/optimizer_reservations.csv`: reservation-level probabilities and economic inputs.
- `models/`: fitted pipelines, calibration artifacts and model configurations.
- `results/optimization/`: environment configurations, candidate data, scenario arrays and initial GA results.
- `results/optimization/notebook07/evaluation_checkpoint.json`: verified evaluation handover.
- `results/optimization/notebook08/policy_summary.csv`: final policy metrics.
- `results/optimization/notebook08/approval.csv` and `final_audit.csv`: approval and independent audit evidence.
- `results/optimization/notebook08/decisions_low.csv`, `decisions_moderate.csv`, `decisions_high.csv`: approved reservation-level decisions.
- `results/optimization/notebook08/final_system_summary.json`: final system completion summary.
- `results/tables/` and `results/figures/`: supporting analyses and visualizations.

Validation is embedded in the notebooks, including input fingerprints, probability alignment, prediction replay, scenario reproducibility, allocation feasibility, financial calculations and final risk checks. The default seed is 42, with separate seeds for experimental runs and independent scenario samples. Inspect saved validation outputs rather than treating the setup check alone as proof of correctness.

### Final software verification

Final checks performed on 29 December 2026 in the existing Windows experimental environment:

| Check | Result |
|---|---|
| Saved notebook execution | 9 notebooks, 389 executed code cells, no saved execution errors |
| Python syntax | Application and live engine passed |
| UI page/demand combinations | 21/21 passed across comprehensive and corrected targeted tests |
| Live optimization | 3/3 demand environments passed |
| Live numerical and decision agreement | Final policy, contribution, gain, risk bounds, complete chromosome and four audit conditions matched saved evidence |
| Probability checks | Valid probabilities and complementary cancellation/show-up values |
| Interaction checks | Search, filtering, download control and stale-result prevention passed |
| Actual high-demand CSV download | All 100 reservation IDs and binary decisions matched saved results (80 accepted, 20 rejected) |
| Protected experimental artifacts | 294 files; no modifications, additions or removals during final UI tests |

The initial UI test failures were resolved by correcting test widget lookups, fraction parsing and currency-header matching; no computational changes were required for those corrections. Notebook 03A reproduction details are documented in `docs/03A_reproduction_verification.md`. These checks do not establish fresh-environment installation, pixel-level visual correctness, every chart data point, or real-world operational validity.

## 11. Assumptions and limitations

- Historical data are from two hotels; the optimizer focuses on one hotel and three room types. Generalization to other hotels is untested.
- Estimated booking dates, static candidate batches and simulated existing commitments do not reconstruct a live sequential booking system.
- Capacity, representative rates, operating costs and relocation costs are assumed. No room substitution, partial stays or cancellation fees are modelled.
- Full-dataset exploratory analysis preceded model development; the reserved test partition is not a completely untouched external dataset.
- Cancellation probabilities and simulated dependence may differ from future operational conditions. Statistical risk bounds apply to the specified simulation model.
- The GA is a heuristic. The final policies demonstrate simulated decision-support benefits, not verified real-world profit improvements or globally optimal solutions.

## 12. References and acknowledgement

- António, N., de Almeida, A. and Nunes, L. (2019). Hotel booking demand datasets. *Data in Brief*, 22, 41–49. https://doi.org/10.1016/j.dib.2018.11.126
- Streamlit documentation: https://docs.streamlit.io/\n- DEAP documentation: https://deap.readthedocs.io/
- scikit-learn documentation: https://scikit-learn.org/stable/
- NumPy, pandas, SciPy, Matplotlib, seaborn, XGBoost, LightGBM and CatBoost support the implementation and analysis; exact environment versions are recorded in `requirements.txt`.

Dataset attribution identifies the underlying published dataset. Confirm the specific CSV distribution source and redistribution terms before public repository publication.

Generative AI (ChatGPT) assisted with implementation development, debugging, interpretation, documentation and architecture diagrams. The coursework submission should include an accurate account of AI assistance and student verification in accordance with the assessment requirements.
