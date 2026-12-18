# Leakage diagnostics

Six executable tests for data leakage in tabular machine-learning pipelines, and the five synthetic scenarios used to show that each one fires when it should — and stays silent when it should not.

Running `leakage_tests.py` reproduces every number in the accompanying article. No external data is needed; the scenarios are generated from a fixed seed.

## Why

Taxonomies describe the kinds of leakage. Reporting standards say what to disclose. Neither hands a researcher something they can run against their own pipeline to answer the question they actually have: *is there leakage in this model?*

These six tests do that. Each has a numeric decision rule, each is a few lines of code, and together they take minutes to run.

## The tests

| Test | What it does | Fires when |
|:--|:--|:--|
| **T1** | Fits a depth-4 decision tree | AUC > 0.95 |
| **T2** | Fits a depth-1 stump — one feature, one threshold | AUC > 0.90 |
| **T3** | Permutes the target 20× and reruns the whole pipeline | mean AUC deviates from 0.5 by > 0.05 |
| **T4** | Runs feature selection inside vs outside the CV loop | gap > 0.05 |
| **T5** | Counts duplicate and near-duplicate rows | share > 1% |
| **T6** | Compares a random split with a temporal split | gap > 0.05 |

T1 and T2 catch circularity — a target derived from the inputs. T2 is the stricter of the two and also names the feature responsible. T4 measures preprocessing leakage directly, as a difference in AUC. T6 needs a time column.

## The scenarios

| | What it contains |
|:--|:--|
| **S1** | Clean data, nothing wrong — the control |
| **S2** | Target derived deterministically from a ratio of two features |
| **S3** | 300 pure-noise features, best 10 selected on the whole dataset |
| **S4** | Every record duplicated with small added noise |
| **S5** | Concept drift: the feature-target relation reverses halfway through |

S1 matters as much as the rest. A battery that signals on healthy data is useless, so the control establishes specificity.

## Running it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python leakage_tests.py     # runs all six tests on all five scenarios
python make_figures.py      # draws the two figures
```

Results go to `results/`, or to `LEAKAGE_OUT` if you set it. `make_figures.py` reads `results/results.json` when it exists and falls back to the shipped `results_reference.json` otherwise.

## Expected output

The seed is fixed (`SEED = 20261206`), so these values should reproduce exactly. `results_reference.json` holds them for comparison.

| Scenario | Baseline AUC | T1 | T2 | T3 | T5 |
|:--|:--|:--|:--|:--|:--|
| S1 control | 0.7453 | 0.6516 | 0.5756 | 0.4899 | 0.0% |
| S2 circular | 0.9998 | 0.9970 | **0.9980** | 0.4980 | 0.0% |
| S4 duplicates | 0.7798 | — | — | — | **26.2%** |

S3 preprocessing leak: AUC 0.7771 with selection outside the CV loop against 0.6085 inside — **a gap of 0.1687**. On data with almost no real signal, nearly all of that 0.7771 is an artefact of ranking 300 noise features on the full dataset.

S5 concept drift: random split 0.6145, temporal split **0.3263** — a gap of 0.2882. The temporal figure is below 0.5, so the model is not merely useless on the later period, it is systematically inverted. A random split hides this completely.

## A note on T3

T3 did not fire in any of the five scenarios. That is the expected result, not a failure: the pipelines here are correctly constructed, and the faults were injected at the data level. T3 exists to catch faults at the *code* level — the target accidentally surviving in the feature matrix, for instance. Keep it in the battery. Silence from T3 is evidence that the pipeline is sound.

## Files

| File | Purpose |
|:--|:--|
| `leakage_tests.py` | The six tests and the five scenarios |
| `make_figures.py` | Figures 1 and 2 from the article |
| `results_reference.json` | Expected output, for checking a reproduction |

Figure labels are in Uzbek, matching the published article.

## Citing

See `CITATION.cff`. Please cite the article rather than the repository alone.

## Licence

MIT. See `LICENSE`.
