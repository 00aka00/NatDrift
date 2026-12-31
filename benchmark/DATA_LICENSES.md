# Data licenses and credits

The [MIT license](LICENSE) covers the software. NatDrift detector scores, result tables and derived analyses are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Credit Chenbo Lin, NatDrift 2.1, Newcastle University. The manuscript and source data retain their separate rights.

The authors selected periods, removed fields, encoded categories and recorded gaps. The [main source catalog](SOURCES.csv) and [development catalog](notes/development.csv) link to the publishers and the terms recorded at collection. No publisher endorsement is implied.

## Source notices

- **Retrosheet.** The information used here was obtained free of charge from and is copyrighted by Retrosheet. Interested parties may contact Retrosheet at www.retrosheet.org.
- **Energy demand.** Supported by National Energy SO Open Data. [NESO Open Licence](https://www.neso.energy/data-portal/neso-open-licence).
- **Vancouver weather.** Contains information licenced under the Data Server End-use Licence of Environment and Climate Change Canada. [Licence](https://github.com/ECCC-MSC/open-data/blob/master/docs/licence/readme_en.md).
- **Toronto transit.** Contains information licensed under the Open Government Licence – Toronto. [Licence](https://open.toronto.ca/open-data-licence/).
- **Canadian wildfire data.** Contains information licensed under the Open Government Licence – Canada. Source data from Natural Resources Canada.
- **Calgary building permits.** Contains information licensed under the Open Government Licence – City of Calgary.
- **London fire incidents.** Contains public sector information licensed under the Open Government Licence v2.0.
- **Singapore resale flats.** Adapted from Housing & Development Board resale prices accessed through data.gov.sg, under the [Singapore Open Data Licence](https://data.gov.sg/open-data-licence).
- **New Taipei City.** Ministry of the Interior, Taiwan. Actual price registration, New Taipei City, January–September of 2017, 2020 and 2023. Use is subject to the [Open Government Data License 1.0](https://data.gov.tw/license).
- **Japan road accidents.** Processed by the authors using accident statistics from the [National Police Agency of Japan](https://www.npa.go.jp/). Public Data License 1.0.
- **Hong Kong marine water quality.** Credit the Hong Kong SAR Government, the Environmental Protection Department and [DATA.GOV.HK](https://data.gov.hk/en/terms-and-conditions). The government and the relevant organisations retain their intellectual property rights.
- **GeoNet.** Earthquake data were supplied by New Zealand's GeoNet programme with support from NHC, Earth Sciences NZ, LINZ, NEMA and MBIE. [Data policy](https://www.geonet.org.nz/policy).
- **De Bilt weather.** Meteorological observations provided by KNMI.
- **Cricsheet and Dallas.** The ball-level IPL data are from [Cricsheet](https://cricsheet.org/licensing/) and police incident data are from Dallas OpenData. Their databases are available under [ODC-By 1.0](https://opendatacommons.org/licenses/by/1-0/).
- **Vermont traffic stops.** Provided by the [Stanford Open Policing Project](https://openpolicing.stanford.edu/data/) under ODC-By. See Pierson et al. (2020), *A large-scale analysis of racial disparities in police stops across the United States*, Nature Human Behaviour.
- **Share-alike data.** The adapted tables `somerville_311` ([City of Somerville](https://data.somervillema.gov/d/4pyi-uqq6)) and `avocado` ([OpenML 41210](https://www.openml.org/d/41210)) are individually available under the [Open Database License 1.0](https://opendatacommons.org/licenses/odbl/1-0/). The `colombia_secop2_contracts` and `inpe_queimadas` adaptations remain under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

## Source catalog

“Scores only” indicates that the input records are omitted. The [development catalog](notes/development.csv) covers 32 additional development sources.

| Table | Publisher and source | Recorded terms | Distribution |
|---|---|---|---|
| `austin_311_home` | [City of Austin, Texas](https://data.austintexas.gov/d/xwdj-i9he) | [Public Domain](https://data.austintexas.gov/api/views/xwdj-i9he.json) | Prepared input |
| `australia_austender_contracts` | [Department of Finance (Australia)](https://data.gov.au/data/dataset/historical-australian-government-contract-data) | [CC BY 3.0 AU](https://creativecommons.org/licenses/by/3.0/au/) | Prepared input |
| `barcelona_iris_requests` | [Ajuntament de Barcelona (Spain)](https://opendata-ajuntament.barcelona.cat/data/en/dataset/iris) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Prepared input |
| `basel_road_traffic_counts` | [Kanton Basel-Stadt (Switzerland)](https://data.bs.ch/explore/dataset/100006/) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Prepared input |
| `baton_rouge_crime_home` | [Baton Rouge Police Department](https://data.brla.gov/d/fabb-cnnu) | [Public Domain](https://data.brla.gov/api/views/fabb-cnnu.json) | Prepared input |
| `beutenberg_weather_jena` | [Max Planck Institute for Biogeochemistry (OpenML 46219)](https://www.openml.org/d/46219) | [CC BY 4.0 (as stated on OpenML)](https://creativecommons.org/licenses/by/4.0/) | Prepared input |
| `boston_fire` | [City of Boston, Boston Fire Department](https://data.boston.gov/dataset/fire-incident-reporting) | [PDDL](http://www.opendefinition.org/licenses/odc-pddl) | Prepared input |
| `buffalo_parking` | [City of Buffalo, New York](https://data.buffalony.gov/d/yvvn-sykd) | [Public Domain U.S. Government](https://www.usa.gov/government-works) | Prepared input |
| `calgary_building_permits` | [City of Calgary](https://data.calgary.ca/d/c2es-76ed) | [Open Government Licence - City of Calgary 2.1](https://data.calgary.ca/stories/s/Open-Calgary-Terms-of-Use/u45n-7awa) | Prepared input |
| `cfpb_complaints` | [US Consumer Financial Protection Bureau](https://www.consumerfinance.gov/data-research/consumer-complaints/) | [CC0](https://www.consumerfinance.gov/data-research/consumer-complaints/search/api/v1/?size=0&no_aggs=true) | Prepared input |
| `chicago_crashes_home` | [City of Chicago](https://data.cityofchicago.org/d/85ca-t3if) | [Terms of the city](https://www.chicago.gov/city/en/narr/foia/data_disclaimer.html) | Scores only |
| `chicago_crimes_home` | [Chicago Police Department](https://data.cityofchicago.org/d/ijzp-q8t2) | [Terms of the city](https://www.chicago.gov/city/en/narr/foia/data_disclaimer.html) | Scores only |
| `chicago_food_code` | [City of Chicago, Department of Public Health](https://data.cityofchicago.org/d/4ijn-s7e5) | [Terms of the city](https://www.chicago.gov/city/en/narr/foia/data_disclaimer.html) | Scores only |
| `cincinnati_fleet` | [City of Cincinnati, Fleet Services](https://data.cincinnati-oh.gov/d/2a8x-bxjm) | [Public Domain](https://data.cincinnati-oh.gov/api/views/2a8x-bxjm.json) | Prepared input |
| `clickstream_clothing_shop` | [Lapczynski and Bialowas (UCI 553)](https://archive.ics.uci.edu/dataset/553/clickstream+data+for+online+shopping) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Prepared input |
| `coal_mine_methane` | [Sikora and Wrobel (OpenML 42701)](https://www.openml.org/d/42701) | [CC0 (as stated on OpenML)](https://creativecommons.org/publicdomain/zero/1.0/) | Prepared input |
| `colombia_secop2_contracts` | [Colombia Compra Eficiente](https://www.datos.gov.co/d/jbjy-vk9h) | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) | Prepared input |
| `connecticut_sales` | [State of Connecticut, Office of Policy and Management](https://data.ct.gov/d/5mzw-sjtu) | [Public Domain](https://data.ct.gov/api/views/5mzw-sjtu.json) | Prepared input |
| `cricsheet_ipl_balls` | [Cricsheet](https://cricsheet.org/downloads/) | [ODC-By 1.0](https://cricsheet.org/licensing/) | Prepared input |
| `cwfis_hotspots` | [Natural Resources Canada](https://cwfis.cfs.nrcan.gc.ca/downloads/hotspots/archive/) | [Open Government Licence - Canada](https://cwfis.cfs.nrcan.gc.ca/downloads/licence.txt) | Prepared input |
| `dallas_police_home` | [Dallas Police Department](https://www.dallasopendata.com/d/qv6i-rri7) | [ODC-BY](https://www.dallasopendata.com/api/views/qv6i-rri7.json) | Prepared input |
| `dc_parking` | [District of Columbia, District Department of Transportation](https://catalog.data.gov/dataset/parking-violations-issued-in-april-2023) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0) | Prepared input |
| `delaware_wells` | [State of Delaware, Department of Natural Resources and Environmental Control](https://data.delaware.gov/d/2655-qn8j) | [Public Domain](https://data.delaware.gov/api/views/2655-qn8j.json) | Prepared input |
| `denver_crashes` | [City and County of Denver](https://data.colorado.gov/d/cpwf-cznk) | [Public Domain](https://data.colorado.gov/api/views/cpwf-cznk.json) | Prepared input |
| `eccc_vancouver` | [Environment and Climate Change Canada](https://api.weather.gc.ca/collections/climate-hourly) | [ECCC Data Servers End-use Licence 2.1](https://github.com/ECCC-MSC/open-data/blob/master/docs/licence/readme_en.md) | Prepared input |
| `energinet_settlement` | [Energinet (Denmark)](https://www.energidataservice.dk/tso-electricity/ProductionConsumptionSettlement) | [CC BY 4.0](https://www.energidataservice.dk/terms-and-conditions) | Prepared input |
| `fcc_complaints` | [US Federal Communications Commission](https://opendata.fcc.gov/d/3xyp-aqkj) | [Public Domain U.S. Government](https://opendata.fcc.gov/api/views/metadata/v1/3xyp-aqkj) | Prepared input |
| `fda_510k` | [US Food and Drug Administration](https://www.fda.gov/medical-devices/510k-clearances/downloadable-510k-files) | [CC0 1.0 (same records on openFDA)](https://open.fda.gov/license/) | Prepared input |
| `fdic_bank_financials` | [US Federal Deposit Insurance Corporation](https://api.fdic.gov/banks/docs/) | [US public domain (entry of the data on data.gov)](https://catalog.data.gov/dataset/institution-financial-and-regulatory-data) | Prepared input |
| `fec_independent_expenditures` | [US Federal Election Commission](https://www.fec.gov/campaign-finance-data/independent-expenditures-file-description/) | [US federal government work](https://www.fec.gov/campaign-finance-data/independent-expenditures-file-description/) | Prepared input |
| `finland_road_sensor_1202` | [Fintraffic / Digitraffic (Finland)](https://www.digitraffic.fi/en/road-traffic/lam/) | [CC BY 4.0](https://www.digitraffic.fi/en/terms-of-service/) | Prepared input |
| `firms_mexico` | [NASA](https://firms.modaps.eosdis.nasa.gov/country/) | [CC0 (NASA science data)](https://science.data.nasa.gov/about/license) | Prepared input |
| `flotation_plant` | [OpenML 43311](https://www.openml.org/d/43311) | [CC0 (as stated on OpenML)](https://creativecommons.org/publicdomain/zero/1.0/) | Prepared input |
| `fra_rail_accidents` | [US Federal Railroad Administration](https://data.transportation.gov/Railroads/Rail-Equipment-Accident-Incident-Data/85tf-25kj) | [Public Domain U.S. Government](https://data.transportation.gov/api/views/metadata/v1/85tf-25kj) | Prepared input |
| `france_dvf_gironde` | [Etalab and DGFiP (France)](https://www.data.gouv.fr/fr/datasets/demandes-de-valeurs-foncieres-geolocalisees/) | [Licence Ouverte 2.0](https://www.etalab.gouv.fr/licence-ouverte-open-licence/) | Prepared input |
| `fta_transit_events` | [US Federal Transit Administration](https://data.transportation.gov/d/9ivb-8ae9) | [Public Domain U.S. Government](https://data.transportation.gov/api/views/metadata/v1/9ivb-8ae9) | Prepared input |
| `fulton_food_temps` | [Fulton County Board of Health, Georgia](https://data.fultoncountyga.gov/d/wjbk-qutn) | [CC BY 4.0](http://creativecommons.org/licenses/by/4.0/legalcode) | Prepared input |
| `gainesville_crashes` | [City of Gainesville, Florida (Gainesville Police Department)](https://data.cityofgainesville.org/d/iecn-3sxx) | [Public Domain](https://data.cityofgainesville.org/api/views/iecn-3sxx.json) | Prepared input |
| `geonet_quakes` | [GeoNet / Earth Sciences New Zealand](https://quakesearch.geonet.org.nz/) | [CC BY 3.0 NZ](https://www.geonet.org.nz/policy) | Prepared input |
| `geosphere_vienna` | [GeoSphere Austria](https://data.hub.geosphere.at/dataset/klima-v2-1h) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Prepared input |
| `gfz_kp_daily` | [GFZ Helmholtz Centre for Geosciences](https://kp.gfz.de/en/data) | [CC BY 4.0](https://kp.gfz.de/app/files/Kp_ap_Ap_SN_F107_since_1932.txt) | Prepared input |
| `hk_marine_water` | [Environmental Protection Department, Hong Kong](https://data.gov.hk/en-data/dataset/hk-epd-marineteam-marine-water-quality-historical-data-en) | [DATA.GOV.HK terms (free reuse with attribution)](https://data.gov.hk/en/terms-and-conditions) | Prepared input |
| `inpe_queimadas` | [INPE (Brazil)](https://data.inpe.br/queimadas/dados-abertos/) | [CC BY-SA 4.0](https://data.inpe.br/queimadas/faq/) | Prepared input |
| `ireland_planning_applications` | [Department of Housing, Local Government and Heritage (Ireland)](https://data.gov.ie/dataset/national-planning-applications) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Prepared input |
| `irish_buoys` | [Marine Institute, Ireland](https://erddap.marine.ie/erddap/info/IWBNetwork/index.html) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Prepared input |
| `isu_soil` | [Iowa State University, Iowa Environmental Mesonet](https://mesonet.agron.iastate.edu/agclimate/) | [public domain](https://mesonet.agron.iastate.edu/disclaimer.php) | Prepared input |
| `japan_npa_traffic_accidents` | [National Police Agency (Japan)](https://www.npa.go.jp/publications/statistics/koutsuu/opendata/index_opendata.html) | [Public Data License 1.0](https://www.npa.go.jp/rules/index.html) | Prepared input |
| `kansas_city_311` | [City of Kansas City, Missouri](https://data.kcmo.org/d/7at3-sxhp) | [Public Domain](https://data.kcmo.org/api/views/7at3-sxhp.json) | Prepared input |
| `knmi_debilt` | [KNMI](https://www.knmi.nl/nederland-nu/klimatologie/uurgegevens) | [CC0 (attribution requested)](https://www.knmi.nl/copyright) | Prepared input |
| `la_crime_records_system` | [Los Angeles Police Department](https://data.lacity.org/d/2nrs-mtv8) | [CC0 1.0](https://data.lacity.org/api/views/2nrs-mtv8.json) | Prepared input |
| `lombardy_energy_certificates` | [Regione Lombardia (Italy)](https://www.dati.lombardia.it/d/bbky-sde5) | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) | Prepared input |
| `london_fire_incidents` | [London Fire Brigade](https://data.london.gov.uk/dataset/london-fire-brigade-incident-records-em8xy) | [Open Government Licence 2.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/2/) | Prepared input |
| `madrid_traffic_accidents` | [Ayuntamiento de Madrid (Spain)](https://datos.madrid.es/dataset/300228-0-accidentes-trafico-detalle) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/legalcode.es) | Prepared input |
| `meteofrance_synop` | [Meteo-France](https://donneespubliques.meteofrance.fr/?fond=produit&id_produit=90&id_rubrique=32) | [Licence Ouverte 2.0](https://www.etalab.gouv.fr/wp-content/uploads/2017/04/ETALAB-Licence-Ouverte-v2.0.pdf) | Prepared input |
| `meteoswiss_bern` | [MeteoSwiss](https://opendatadocs.meteoswiss.ch/a-data-groundbased/a1-automatic-weather-stations) | [CC BY 4.0](https://opendatadocs.meteoswiss.ch/general/terms-of-use) | Prepared input |
| `montgomery_stops_home` | [Montgomery County, Maryland, Police](https://data.montgomerycountymd.gov/d/4mse-ku6q) | [Terms of the county](https://data.montgomerycountymd.gov/terms-of-use) | Scores only |
| `msha_accidents` | [US Mine Safety and Health Administration](https://arlweb.msha.gov/OpenGovernmentData/OGIMSHA.asp) | [US public domain (Department of Labor)](https://www.dol.gov/general/aboutdol/copyright) | Prepared input |
| `neso_demand` | [National Energy System Operator (Great Britain)](https://www.neso.energy/data-portal/historic-demand-data) | [NESO Open Data Licence 1.0](https://www.neso.energy/data-portal/neso-open-licence) | Prepared input |
| `netherlands_rdw_vehicles` | [RDW (Netherlands)](https://opendata.rdw.nl/Voertuigen/Open-Data-RDW-Gekentekende_voertuigen/m9d7-ebf2) | [public domain](https://opendata.rdw.nl/api/views/m9d7-ebf2.json) | Prepared input |
| `netherlands_train_stops_utrecht` | [Rijden de Treinen (Netherlands)](https://www.rijdendetreinen.nl/en/open-data/train-archive) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Prepared input |
| `nj_permits` | [State of New Jersey, Department of Community Affairs](https://data.nj.gov/d/w9se-dmra) | [Public Domain](https://data.nj.gov/api/views/w9se-dmra.json) | Prepared input |
| `ny_solar` | [New York State Energy Research and Development Authority](https://data.ny.gov/d/3x8r-34rs) | [OPEN-NY Terms of Use](https://data.ny.gov/download/77gx-ii52/application/pdf) | Prepared input |
| `nyc_311_home` | [New York City, 311](https://data.cityofnewyork.us/d/erm2-nwe9) | [Terms of the city](https://opendata.cityofnewyork.us/overview/) | Scores only |
| `nyc_green_taxi_surcharge` | [New York City Taxi and Limousine Commission](https://data.cityofnewyork.us/d/q5mz-t52e) | [Terms of the city](https://opendata.cityofnewyork.us/overview/) | Scores only |
| `nyc_yellow_taxi_fares` | [New York City Taxi and Limousine Commission](https://data.cityofnewyork.us/d/qp3b-zxtp) | [Terms of the city](https://opendata.cityofnewyork.us/overview/) | Scores only |
| `nypd_arrests_cannabis` | [New York City Police Department](https://data.cityofnewyork.us/d/8h9b-rp9u) | [Terms of the city](https://opendata.cityofnewyork.us/overview/) | Scores only |
| `queensland_rocklea` | [Queensland Government](https://www.data.qld.gov.au/dataset/air-quality-monitoring-2013) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Prepared input |
| `retrosheet_gamelogs` | [Retrosheet](https://www.retrosheet.org/gamelogs/index.html) | [Free for any use with the Retrosheet notice](https://www.retrosheet.org/notice.txt) | Prepared input |
| `rmi_humain` | [Royal Meteorological Institute of Belgium](https://opendata.meteo.be/geonetwork/srv/api/records/RMI_DATASET_AWS_1HOUR) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Prepared input |
| `rte_eco2mix` | [RTE (France)](https://odre.opendatasoft.com/explore/dataset/eco2mix-national-cons-def/) | [Licence Ouverte 2.0](https://www.etalab.gouv.fr/wp-content/uploads/2017/04/ETALAB-Licence-Ouverte-v2.0.pdf) | Prepared input |
| `sba_7a_loans` | [US Small Business Administration](https://data.sba.gov/dataset/7a-504-foia) | [U.S. Government Works](https://data.sba.gov/dataset/7a-504-foia) | Prepared input |
| `sf_311_home` | [City and County of San Francisco, 311](https://data.sfgov.org/d/vw6y-z8j6) | [PDDL](https://data.sfgov.org/api/views/vw6y-z8j6.json) | Prepared input |
| `sf_fire_home` | [San Francisco Fire Department](https://data.sfgov.org/d/nuek-vuh3) | [PDDL](https://data.sfgov.org/api/views/nuek-vuh3.json) | Prepared input |
| `sf_police_home` | [San Francisco Police Department](https://data.sfgov.org/d/wg3w-h783) | [PDDL](https://data.sfgov.org/api/views/wg3w-h783.json) | Prepared input |
| `singapore_hdb_resale` | [Housing & Development Board (Singapore)](https://data.gov.sg/datasets/d_8b84c4ee58e3cfc0ece0d773c8ca6abc/view) | [Singapore Open Data Licence 1.0](https://data.gov.sg/open-data-licence) | Prepared input |
| `slf_weissfluhjoch` | [WSL Institute for Snow and Avalanche Research SLF](https://measurement-data.slf.ch/) | [CC BY 4.0](https://www.slf.ch/en/services-and-products/slf-data-service) | Prepared input |
| `somerville_311` | [City of Somerville, Massachusetts](https://data.somervillema.gov/d/4pyi-uqq6) | [ODbL 1.0](http://opendatacommons.org/licenses/odbl/1.0/) | Prepared input |
| `taiwan_real_price_new_taipei` | [Ministry of the Interior (Taiwan)](https://plvr.land.moi.gov.tw/DownloadOpenData) | [Open Government Data License 1.0 (Taiwan)](https://data.gov.tw/en/license) | Prepared input |
| `toronto_ttc_bus_delays` | [Toronto Transit Commission](https://open.toronto.ca/dataset/ttc-bus-delay-data/) | [Open Government Licence - Toronto 1.0](https://open.toronto.ca/open-data-licence/) | Prepared input |
| `ucdp_ged_events` | [Uppsala Conflict Data Program, Uppsala University](https://ucdp.uu.se/downloads/) | [CC BY 4.0](https://ucdp.uu.se/downloads/) | Prepared input |
| `uscg_nrc_incidents` | [US Coast Guard, National Response Center](https://nrc.uscg.mil/) | [US federal government work](https://nrc.uscg.mil/) | Prepared input |
| `zurich_mythenquai` | [City of Zurich](https://data.stadt-zuerich.ch/dataset/sid_wapo_wetterstationen) | [CC0](http://www.opendefinition.org/licenses/cc-zero) | Prepared input |
