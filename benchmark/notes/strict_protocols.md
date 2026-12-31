# Equal histories and time-separated evaluation

These follow-up analyses reuse the 67 prepared tables. Each has three non-overlapping calendar periods. The archive defines column names, field types, order, period boundaries and gap indicators. The archive builder infers numeric type flags across periods. Temporal isolation starts from this published schema. Records within tied timestamps cannot be ordered more finely than the source permits.

## Splits

- **Chronological** uses the first 15 eligible blocks of P2 for fitting. Subsequent nonoverlapping stretches of P2 supply 24 calibration, 18 selection and 24 test blocks. At least two entire blocks are unused between stages. The dated positive group contains 24 P3 blocks.
- **Whole periods** moves all fitting, calibration and selection to P1, with 15, 24 and 18 blocks, respectively. P2 and P3 supply 18 test blocks each. No test period contributes a row value to any fitting, threshold or selection decision.
- **Event dates** uses the chronological schedule with the selection stretch left unused. Baton Rouge has 82 complete reference blocks. There we shorten the unused middle stretch by five blocks, keeping the same 15 fitting, 24 calibration and 24 reference test blocks and all guard gaps. Each of the 15 additional tables has a documented event at the start of P3. Ten events are related stay-at-home orders. Alarm fractions measure exposure to alerts around those dates. Affected records and the time of a causal intervention are unknown.

A block contains 100 consecutive observations. Discard incomplete blocks and blocks crossing recorded gaps. Outside the fitting sample, take blocks at evenly spaced positions in the eligible part of each stage. The code saves absolute indices. The 16 two-sample detectors use all 1,500 fitting rows as their comparison sample. The seven history detectors see those same rows as 15 blocks. Order controls permute these rows and recompute the entire block representation for all seven detectors. The 12 reweighted counterparts share their input rows and reference sizes with their unmodified versions.

Feature retention is fit on the 1,500 records alone. Require at least half observed and at least two distinct retained values. Numeric fields with at most 12 observed levels are categorical. The 20 most frequent training codes, including a possible missing category, get distinct entries. The detector encoder keeps up to 12 frequent levels. Other levels share a fallback code or the default encoding. Numeric imputation uses training medians. The equal-history protocols do not screen features by a between-period distance.

## Comparisons

A random arrangement permutes exactly the rows of the given stage without replacement. In each selection stage we compare 18 windows to their edited versions, one example of each of six edits at three strengths. The edit order and seeds agree between arrangements. Test edits have independent seeds. The chronological test edits the first 18 windows of each 24-window arrangement, so the exact edited subsets can differ. The whole-period comparison edits all 18, matching the input records as well as the counts.

Within each table, compare only detectors available to all selection policies. Ties go to the first method in the stored list. The earlier dated selector in the chronological split fits on the first 15 P1 blocks, compares the final 15 P1 blocks with the first 15 P2 blocks, and sees no final test record. The 1,500-row budget applies to each fitted detector. This policy also needs a previous transition for selection. The other selectors use 1,800 pre-test records for injection. The whole-period split has two injection selectors.

## Outputs

The folders results_strict, results_frozen and results_strict_events contain one compressed file per table. Each file records scores, row indices and a fingerprint. The first two also contain observed label counts, loss sums, names of edits and the retained columns. Reuse with another software stack can trigger a version mismatch. Use the pinned dependencies in requirements.txt or regenerate scores in a separate folder.

- The strict and frozen versions of *_indices.csv give the first and last sampled row of each stage, indexed from zero.
- *_auroc.csv lists scores for each detector, variant and ensemble. CD and RD are consecutive and random dated tests. CI and RI are the two injected tests. CV and RV refer to injections in the selection stage. The earlier comparison is called past.
- *_tables.csv has one row per table. The m16 and m23 columns record the selected detector and its subsequent AUROC. Columns ending in minus_RF or minus_T2 subtract the fixed random forest or the chart of block means. A positive sign favours the selector. Column names with "alarm" use the same consecutive test windows for both calibration schemes.
- *_stats.json contains equal-table means, medians, sign counts and percentile intervals from 10,000 table resamples with seed zero. The p fields are unadjusted descriptive tests. Interval estimates condition on the sampled windows, seed and archive. A method ranking is computed by averaging fractional ranks within tables, then ranking the averages. Resampling recomputes both mean rankings.
- strict_events.csv and strict_events.json report window alarm rates after both calibrations. The first-window indicators are separate from the fractions of all event-period blocks flagged.

## Labels and thresholds

Fit the binary outcome rule to finite labels only. A numeric target with more than 12 levels is split at its median. Otherwise the modal class is compared with the rest. Unobserved targets stay missing. The classification forest uses labelled rows, and BBSD is absent if training does not supply two classes. Row loss is one minus the predicted probability of the observed class. An eligible window must have at least half of its labels. Additional summaries require 90% or complete coverage.

The loss threshold requires ten eligible calibration windows. The test must have both periods represented and at least five high-loss and five other windows. The score and loss cutoffs are order statistics at ceil(0.95 (n+1)), capped at n, with strict exceedance. In 24 windows this uses the maximum. The nominal target is 5%. An observed rate can be substantially higher, especially under drift. Recall should be interpreted together with the fraction flagged among other windows.

## Fixed review capacity

Run strict_budget.py after strict_report.py, using --frozen with each script for the whole-period split. For every table in the high-loss comparison, the number reviewed is 5% of eligible test windows rounded to the nearest integer, at least one. Ties receive fractional credit corresponding to uniform tie breaking at the cutoff. Recall is the fraction of high-loss windows in the selected set. Precision is the fraction of the selected set with high loss. This is a retrospective ranking of a completed batch. It gives all methods the same number of reviews and does not fit a streaming cutoff.

## Missing targets and cache behavior

For the original splits, BBSD scores were recalculated wherever the fitting targets contained missing values. Missing outcomes remain missing during fitting and evaluation. Run `python -B code/strict_tests.py` from the benchmark directory to test these rules.

The cache key for custom methods covers the source code, table, software versions and method identity. Use `--cache-tag` for external dependencies or weights. Use `--refresh` to recompute.
