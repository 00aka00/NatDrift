# Event dates and sources

The event study was added after the 67-table comparison. The dates below mark the start of the third period. For stay-at-home orders we leave three weeks between periods. The ten orders cluster in spring 2020 and share calendar effects. An alarm on an event date does not establish a causal effect.

See the [machine-readable dates](../data/events/events.txt) and [score summaries](../tables/strict_events.csv).

| Table | Date | Kind | What changed | Source of the date |
|---|---|---|---|---|
| `la_crime_records_system` | 2024-03-07 | administrative | The police moved its reports, division by division, to a new records system; the old one stayed in use for the others. | https://data.lacity.org/d/2nrs-mtv8 (note on the page of the table) |
| `chicago_food_code` | 2018-07-01 | administrative | New food code: other definitions of violations, another check list. | https://data.cityofchicago.org/d/4ijn-s7e5 (note on the page of the table) |
| `nypd_arrests_cannabis` | 2021-03-31 | administrative | New York State legalised cannabis for adults (Marihuana Regulation and Taxation Act). | https://cannabis.ny.gov/marihuana-regulation-and-taxation-act-mrta |
| `nyc_green_taxi_surcharge` | 2019-02-02 | administrative | A congestion surcharge was added to taxi trips in the south of Manhattan. | https://www.nyc.gov/site/tlc/about/congestion-surcharge.page (planned for 1 January; by the column congestion_surcharge of the table it was charged from 2 February) |
| `nyc_yellow_taxi_fares` | 2022-12-19 | administrative | First rise of the taxi fare in ten years. | https://www.nyc.gov/assets/tlc/downloads/pdf/industry-notices/industry_notice_22_02_english.pdf |
| `chicago_crimes_home` | 2020-03-21 | stay at home | Order to stay at home | https://www.illinois.gov/government/executive-orders/executive-order.executive-order-number-10.2020.html |
| `chicago_crashes_home` | 2020-03-21 | stay at home | Order to stay at home | https://www.illinois.gov/government/executive-orders/executive-order.executive-order-number-10.2020.html |
| `sf_police_home` | 2020-03-17 | stay at home | Order to stay at home | https://en.wikipedia.org/wiki/COVID-19_pandemic_in_the_San_Francisco_Bay_Area |
| `sf_fire_home` | 2020-03-17 | stay at home | Order to stay at home | https://en.wikipedia.org/wiki/COVID-19_pandemic_in_the_San_Francisco_Bay_Area |
| `sf_311_home` | 2020-03-17 | stay at home | Order to stay at home | https://en.wikipedia.org/wiki/COVID-19_pandemic_in_the_San_Francisco_Bay_Area |
| `montgomery_stops_home` | 2020-03-30 | stay at home | Order to stay at home | https://en.wikipedia.org/wiki/COVID-19_pandemic_in_Maryland |
| `austin_311_home` | 2020-03-24 | stay at home | Order to stay at home | https://en.wikipedia.org/wiki/COVID-19_pandemic_in_Texas |
| `dallas_police_home` | 2020-03-24 | stay at home | Order to stay at home | https://en.wikipedia.org/wiki/COVID-19_pandemic_in_Texas (from 11:59 p.m. of the day before) |
| `nyc_311_home` | 2020-03-22 | stay at home | Order to stay at home | https://en.wikipedia.org/wiki/COVID-19_pandemic_in_New_York_(state) |
| `baton_rouge_crime_home` | 2020-03-23 | stay at home | Order to stay at home | https://en.wikipedia.org/wiki/U.S._state_and_local_government_responses_to_the_COVID-19_pandemic |
