# Notebook 03A Reproduction Verification

## Purpose

Notebook 03A was re-executed in an isolated project copy
on 28 December 2026 to verify reproducibility and restore
genuine notebook execution evidence.

## Execution environment

- Python: 3.11.5
- Kernel: cm4607-ci
- Execution method: nbclient
- Total code cells: 66
- Successfully executed cells: 66
- Missing execution counts: 0
- Execution errors: 0
- Notebook execution runtime: 19.71 minutes
- Hyperparameter configurations: 166
- Cross-validation fits: 830

## Verification findings

- Notebook source content remained unchanged.
- Training and validation dataset fingerprints matched.
- Initial and tuned validation predictions were
  numerically consistent.
- Cross-validation results and predictive performance
  metrics were numerically consistent.
- Numerical comparison tolerance: rtol=1e-8, atol=1e-10.
- The initial model comparison contained 43 columns.
- Forty columns matched within the comparison tolerance.
- Three columns differed: training_seconds,
  prediction_seconds and model_size_bytes.
- No unexpected column differences were identified.
- The tuning summary differed only in runtime.
- Both runs preserved their respective input files.

## Artifact comparison

- Original experimental artifacts: 286
- Reproduced experimental artifacts: 286
- Byte-identical artifacts: 269
- Changed artifacts: 17
- Added artifacts: 0
- Removed artifacts: 0

Three CatBoost serialized model fingerprints differed.
Their binary equivalence was not established.
Two initial model file sizes differed by two and three
bytes respectively.

## Artifact preservation

Only the executed Notebook 03A was replaced.

All 286 original experimental artifacts were retained,
including datasets, trained models, result tables,
figures and downstream optimization artifacts.

The saved notebook outputs represent the reproduction
run, while the retained experimental artifacts represent
the original run. Runtime measurements and some artifact
fingerprints therefore differ between these runs.

The original notebook and experimental artifacts remain
available in a separate pre-reproduction backup.

This verification does not claim that every regenerated
artifact was byte-identical or that the entire downstream
system was independently re-executed.
