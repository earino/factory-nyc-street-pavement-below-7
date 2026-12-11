---
license: other
license_name: upstream-terms-preserved
license_link: LICENSE.md
task_categories:
- tabular-classification
configs:
- config_name: default
  data_files:
  - split: train
    path: extract/public/train.csv
  - split: validation
    path: extract/public/eval.csv
  - split: test
    path: extract/private/holdout.csv
---

<!-- dataset-factory:links -->
**Dataset Factory · v-edf40adf831d1692**

[Dataset website](https://earino.github.io/factory-nyc-street-pavement-below-7/versions/v-edf40adf831d1692/) · [GitHub release](https://github.com/earino/factory-nyc-street-pavement-below-7/releases/tag/v-edf40adf831d1692) · [Hugging Face](https://huggingface.co/datasets/earino/factory-nyc-street-pavement-below-7/tree/v-edf40adf831d1692) · [Catalogue](https://earino.github.io/dataset-factory-site/)

Artifact: 2ff0798ac70f99443d730cc583c04f24ffc71fe24b165f35d2dfec8223bb1e89
<!-- /dataset-factory:links -->

# Below-7 pavement-rating deterioration on New York City street segments at the next inspection

Will this good-rated New York City street segment fall below 7.00 on the 1-10 pavement rating at its next inspection?

Derived from New York City Department of Transportation (NYC DOT), published on NYC Open Data. This is not its official product.

Prediction time: At the decision inspection date stored as decision_date, before the follow-up inspection.

Evaluation scope: `retrospective_research`. Public validation is development data. The downloadable labeled holdout is public; it is not cryptographically sealed. No final holdout benchmark score is claimed.

## Measured baseline

The existing runner was used unchanged on public validation. See `evaluation.json` for rows, controls, per-year results and limitations.

```json
{
  "full_model": {
    "auc": 0.7312461910101395,
    "brier": 0.09270276877242724
  },
  "majority_prior": {
    "auc": 0.5,
    "brier": 0.09794532600366161
  },
  "calendar_identity": {
    "auc": 0.5,
    "brier": 0.09794532600366161
  }
}
```

## Limitations

- Current-vintage snapshot: historical inspection rows may have been revised or removed, and the first inspection after 2018-01-01 is a publication-window choice, not proof of the agency's original first inspection or historical operational availability.
- Road_Type and Direction are null for 485,734 of 531,382 rows; they are weak descriptors and require explicit missing indicators.
- SystemRating is an inspector-assigned composite on a 1-10 scale; a decline below 7.00 can reflect measurement error, segment redefinition, or changed rating practice rather than physical deterioration.
- Only exact OFT code matches are used; street-network updates that change OFT codes drop segments, and adjacent segments are spatially correlated, so independence is approximate.
- The follow-up is the first valid inspection 30-730 days later; the interval varies by segment and may select for inspection cycles, and segments without such a follow-up are excluded rather than treated as negatives.
- The dataset covers only street segments assessed by NYC DOT, not all New York City streets; no causal claim is made.
- NYC Open Data does not require attribution and the city retains ownership; the upstream data are not CC0, and any CC0 dedication applies only to this task's derived contribution.
- Current-vintage snapshot; historical inspection rows may have been revised or removed.
- No full-row availability ledger or publication timestamp is available; training_label_timing is unverified and event-time availability is not proven.
- The first inspection on or after 2018-01-01 is a publication-window choice, not proof of the agency original first inspection.
- Road_Type and Direction are null for most source rows; missing values are preserved as empty, not zero.
- Segment length may be derived from geometry; unit conversion to feet is assumed when the source length column is absent.
- The immediate next valid inspection must be 30 to 730 days later; segments without such a follow-up are excluded, not labeled negative. This can select for inspection cycles.
- Only exact OFT code matches are used; street-network updates that change OFT codes drop segments, and adjacent segments are spatially correlated.
- SystemRating is an inspector-assigned composite; a decline below 7.00 may reflect measurement error, segment redefinition, or changed rating practice.
- Categorical attributes are shipped as documented integer codes and the decision date as an integer YYYYMMDD key so that no text-typed column reaches the frozen numeric model baseline; the encoding is lossless and missing values stay empty.
- No causal claim; the dataset covers only NYC DOT-assessed street segments.
- The 7.00 target and 8.00 eligibility thresholds are frozen task definitions, not thresholds selected on eval or holdout.
- No uncertainty interval; observed differences do not establish universal headroom

## Loading and reproduction

Verify all downloaded files with `verify_dataset.py`. CSV splits live under `extract/`; `meta.json` declares the target and identifiers. `MANIFEST.json` binds data, source snapshot, code and measured evidence.

To reconstruct without network source drift, extract `source-snapshot.tar.gz` into a new cache directory, install `reproduction/requirements.txt` in an isolated Python environment, then run `python reproduction/dataset_run.py --output NEW_EMPTY_DIRECTORY --source-cache CACHE_DIRECTORY`. Compare the qualification artifact digest with this manifest. This performs full validation and baseline evaluation and may need worker resources.

See `LICENSE.md` for source terms and preserved attribution.
