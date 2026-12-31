# NatDrift 2.1 data guide

## Design

A row is one record in an ordered table. A detector receives a window of records and returns a change score. The main question is whether conclusions about detectors or modifications transfer from random samples to consecutive windows. Each of the 67 main tables has three disjoint periods. The collection spans 7,107,007 prepared rows in 11 subject areas. Tables receive equal weight in the aggregate comparisons.

The search began with 82 candidates. Fifteen failed the requirements for usable rows, features, access or source terms. The 67 retained tables cover separate publishers. In 64 tables the three periods occupy comparable seasons. In the other three they follow one another within weeks or months. Dates follow the source chronology, with random ordering within a day for sources that lack finer time resolution. See [per-table metadata](data/periods/) for exceptions and the [source catalog](SOURCES.csv) for download dates and links.

## Representation

`data/periods/<table>.npz` holds feature names in `cols`, numeric flags in `numeric`, encoded columns in `x0`, `x1` and subsequent arrays, group sizes in `lengths` and gap indicators in `seg`. When available, `y` contains the prediction target with missing labels preserved. Windows cannot cross a recorded gap. Categorical values use integer codes and rare levels may be merged. Preparation excludes direct identifiers, free text and full timestamps. Clock features can still encode collection schedules.

The prepared schema and type flags are fixed before evaluation. The original preparation screened columns for large differences between periods. Both equal-history splits fit subsequent transformations using 1,500 fitting records. The original comparisons used different history lengths. See the [protocol](notes/strict_protocols.md).

## Event and development data

The event study covers 1,280,613 rows across 15 tables. It was added after the main study. [Event sources](notes/event_dates.md) distinguish five administrative changes from ten stay-at-home orders. The orders share a common time period. These 15 series are separate from the 15 candidates excluded during initial selection.

All 15 event score files and seven event inputs are included. For the remaining eight, use the source pages in [event metadata](data/events/). There are 32 development sources, of which 19 have prepared arrays in `data/stream/`. See the [development catalog](notes/development.csv) for source pages, terms, row order and distribution status. Use these sources for tuning. Upstream repositories may change after collection.

## Interpretation and responsible use

Period differences can reflect seasonality, reporting changes, policy or changes in the measured process. A high change score alone provides limited information about risk to a particular classifier. Some inputs come from accident reports, police records or complaints. The main tables contain no point coordinates. Two crash tables (`japan_npa_traffic_accidents` and `madrid_traffic_accidents`) include age group, and the second also includes sex. Four event inputs (`austin_311_home`, `la_crime_records_system`, `sf_311_home` and `sf_police_home`) keep the coordinates released by the publisher. Several event and development inputs include age, sex or ethnicity. Avoid attempts to identify people or to make decisions about individuals from these records.

Report errors or requests to correct or remove data to [C.Lin28@newcastle.ac.uk](mailto:C.Lin28@newcastle.ac.uk).

Language models assisted with finding candidate data sources and writing loaders. See the [paper](../paper/NatDrift2-KDD2027-ACM.pdf) for the research methods and tool disclosure, and the [license guide](DATA_LICENSES.md) for source-specific credit and reuse conditions.
