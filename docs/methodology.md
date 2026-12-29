# Methodology, assumptions and limitations

## Predictive intelligence

The operational scope is City Hotel, reserved room types A, D and F, lead time 0–60 days and stay duration 1–14 nights. Estimated booking dates are derived from arrival dates and lead time. The fixed 74-day maturity gap supports chronological separation; planned-departure maturity is subsequently evaluated to recover eligible training records. Outcome fields are excluded from prediction inputs. The selected Random Forest uses 16 predictors, 300 trees, maximum depth 8, minimum leaf size 20 and 14,803 training records. Sigmoid calibration is fitted on validation records, selected on the calibration partition and assessed on the reserved test partition. The calibrated test Brier score is slightly worse than the raw model; calibration is retained according to the frozen selection procedure. Earlier full-data EDA and validation reuse limit claims of complete independence.

## Hotel environment

| Setting | Value |
|---|---|
| Physical capacity assumptions (A/D/F) | 150/40/5 rooms |
| Planning horizon | 14 nights |
| Candidate batch | 100 reservations |
| Representative nightly rates (A/D/F) | EUR 88.50/114.30/171.00 |
| Operating cost | 25% of accommodated stay revenue |
| Relocation cost | 200% of simulated stay revenue for relocated reservations |
| Demand pressure | Low, moderate, high |
| Latent Gaussian correlation | 0.25 |
| Adverse show-up adjustment | +0.05, clipped to valid probabilities |

Each reservation requests one room for its entire stay. Capacity is room-type and night specific; departure dates are exclusive. Existing commitments are synthetic, deterministic and protected. No room substitution, partial stays or cancellation fees are modelled. Financial contribution is accommodated stay revenue less operating and relocation costs; existing commitment revenue is excluded from incremental comparisons. Rates, capacities and costs are assumptions, not verified hotel accounts or inventory.

## Evolutionary optimization and independent evaluation

A 100-bit chromosome encodes accept/reject decisions (1/0), giving 2^100 possible policies. DEAP uses population 60, 60 generations, tournament size 3, two-point crossover probability 0.8, mutation probability 0.3, per-gene flip probability 0.01, two elites and seeds 42, 43 and 44. Fitness prioritizes feasibility, lower risk violation and higher contribution. Final robust fitness uses independent-condition expected contribution and worst-condition relocation risk.

The initial GA uses 200 optimization scenarios and a 5% empirical risk limit, with 2,000 independent evaluation scenarios. The improved and final robust methods use a 2% internal risk limit. The final robust system uses independent, correlated, adverse and correlated-adverse conditions, with separate samples of 1,000 optimization, 5,000 approval and 5,000 final audit scenarios per condition. Approval requires positive independent-condition contribution gain over the conservative baseline and adjusted one-sided Wilson upper risk bounds no greater than 5% in every condition; otherwise the conservative policy is selected. The selected policy is frozen before final audit. Failed audit withholds recommendations.

## Interpretation and limitations

- The final selected policies are all-show feasible; their gains reflect improved reservation selection, not capacity-exceeding acceptance. Earlier experiments demonstrate the financial and relocation-risk trade-off of overbooking.
- Zero simulated relocations does not establish zero real-world risk. Confidence bounds are conditional on the scenario model and assumptions.
- The batch is a hypothetical static decision problem, not a reconstruction of online hotel booking decisions. Predicted show-up probabilities are unconditional estimated-booking-time probabilities.
- The latent correlation parameter is not the actual binary show-up correlation. Stress settings are illustrative rather than estimated from a deployed hotel.
- Historical ADR is not a verified offered price. Training-derived rates are proxies. The dataset does not establish real capacity, relocation costs or future demand.
- The GA is a heuristic, not a proof of global optimality. The small exact benchmark supports evaluation but does not prove optimality for 100 reservations.
- Results concern one selected hotel scope and candidate batch under three simulated pressure environments. Deployment would require prospective validation, operational data and human oversight.

The notebooks and generated result files are the authoritative computational record. Validation checks are embedded in notebooks rather than a standalone test suite.
