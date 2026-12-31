"""Weather stations, ocean buoys, snow, soil, air and water quality, electricity grids and satellite fire detections (see periods.py).

Periods avoid gaps and unit changes (see the notes of each table). P2 starts as close to the
midpoint of their starts as whole years allow (ties: the earlier year).
All three periods cover the same calendar days. Station and time columns are only used to select and to sort rows."""

from periods import fetch, pd, np, table

CC4 = "https://creativecommons.org/licenses/by/4.0/"
ETALAB = "https://www.etalab.gouv.fr/wp-content/uploads/2017/04/ETALAB-Licence-Ouverte-v2.0.pdf"


# helpers
def read(*urls, suffix="", **kw):
    """One frame from one or more csv files with the same columns."""
    return pd.concat([pd.read_csv(fetch(u, suffix), **{"low_memory": False, **kw}) for u in urls], ignore_index=True)


def read_part(path, time, a, b, **kw):
    """Rows with a <= time < b of a large csv file that is sorted by an ISO time column."""
    out = []
    for c in pd.read_csv(path, chunksize=50000, low_memory=False, **kw):
        t = c[time].astype(str)
        out.append(c[(t >= a) & (t < b)])
        if t.iloc[0] >= b:
            break
    return pd.concat(out, ignore_index=True)


def when(s, **kw):
    return pd.to_datetime(s, utc=True, **kw).dt.tz_localize(None)


def stretch(d, time, a, b, cols):
    """Rows with a <= time < b in time order; _seg goes up after every hole longer than 1% of the stretch and longer than a day."""
    t, a, b = np.asarray(time, "datetime64[s]"), np.datetime64(a, "s"), np.datetime64(b, "s")
    k = np.flatnonzero((t >= a) & (t < b))
    k = k[np.argsort(t[k], kind="stable")]
    return d.iloc[k][cols].assign(_seg=np.r_[0, np.cumsum(np.diff(t[k]) > max((b - a) // 100, np.timedelta64(86400, "s")))])


def code(s):
    """Numeric codes as text, so that they are treated as categories."""
    return ("c" + s.astype("Float64").astype("Int64").astype(str)).where(s.notna())


# weather stations
@table(
    "weather and ocean", "SwissMetNet station Bern/Zollikofen, hourly", "MeteoSwiss",
    "https://opendatadocs.meteoswiss.ch/a-data-groundbased/a1-automatic-weather-stations",
    "CC BY 4.0", "https://opendatadocs.meteoswiss.ch/general/terms-of-use", same_season=True,
    note="2012-2014, 2017-2019, 2022-2024. Dropped: columns empty at this station; gusts in km/h and pressure QNH, which repeat other columns.",
)  # fmt: skip
def meteoswiss_bern():
    c = "tre200h0 tre200hn tre200hx tre005h0 tre005hn ure200h0 pva200h0 tde200h0 prestah0 pp0qffh0 fkl010h1 dkl010h0 fkl010h0 fkl010h3 rre150h0 htoauths"
    c = (c + " gre000h0 oli000h0 sre000h0 erefaoh0 tso005hs tso010hs tso020hs").split()
    u = "https://data.geo.admin.ch/ch.meteoschweiz.ogd-smn/ber/ogd-smn_ber_h_historical_"
    d = read(f"{u}2010-2019.csv", f"{u}2020-2029.csv", sep=";", encoding="latin-1", usecols=["reference_timestamp", *c])
    t = pd.to_datetime(d.reference_timestamp, format="%d.%m.%Y %H:%M")
    return [stretch(d, t, f"{y}-01-01", f"{y + 3}-01-01", c) for y in (2012, 2017, 2022)], [], "rre150h0"


@table(
    "weather and ocean", "Hourly observations, station De Bilt", "KNMI",
    "https://www.knmi.nl/nederland-nu/klimatologie/uurgegevens",
    "CC0 (attribution requested)", "https://www.knmi.nl/copyright", same_season=True,
    note="2011-2015, 2016-2020, 2021-2025. Dropped: WW and IX (empty from 2021), T10N (every sixth hour only). Wind direction 990 (variable) is "
    "missing.",
)  # fmt: skip
def knmi_debilt():
    import zipfile

    def one(u):
        z = zipfile.ZipFile(fetch(u, ".zip"))
        lines = z.read(z.namelist()[0]).decode("latin-1").splitlines()
        i = next(i for i, x in enumerate(lines) if x.startswith("# STN"))
        rows = [[v.strip() for v in x.split(",")] for x in lines[i + 1 :] if x.strip()]
        return pd.DataFrame(rows, columns=[v.strip() for v in lines[i].split(",")])

    u = "https://cdn.knmi.nl/knmi/map/page/klimatologie/gegevens/uurgegevens/uurgeg_260_"
    d = pd.concat([one(f"{u}2011-2020.zip"), one(f"{u}2021-2030.zip")], ignore_index=True)
    t = pd.to_datetime(d.YYYYMMDD) + pd.to_timedelta(d.HH.astype(int) - 1, unit="h")
    c = "DD FH FF FX T TD SQ Q DR RH P VV N U M R S O Y".split()
    d = d[c].apply(pd.to_numeric)
    d["DD"] = d.DD.where(d.DD != 990)
    return [stretch(d, t, f"{y}-01-01", f"{y + 5}-01-01", c) for y in (2011, 2016, 2021)], [], "R"


@table(
    "weather and ocean", "SYNOP essential observations, about 60 stations, 3-hourly", "Meteo-France",
    "https://donneespubliques.meteofrance.fr/?fond=produit&id_produit=90&id_rubrique=32",
    "Licence Ouverte 2.0", ETALAB, same_season=True,
    note="January to March of 2016, 2019 and 2023. Dropped: columns that are mostly empty.",
)  # fmt: skip
def meteofrance_synop():
    c = "pmer tend cod_tend dd ff t td u vv ww n nbas hbas pres tend24 tminsol raf10 rafper per etat_sol ht_neige rr1 rr3 rr6 rr24".split()
    u = "https://donneespubliques.meteofrance.fr/donnees_libres/Txt/Synop/Archive/synop."
    P = []
    for y in (2016, 2019, 2023):
        d = read(*[f"{u}{y}{m:02d}.csv.gz" for m in (1, 2, 3)], suffix=".csv.gz", sep=";", na_values="mq", usecols=["numer_sta", "date", *c])
        d = d.sort_values(["date", "numer_sta"], kind="stable")
        for k in ("cod_tend", "ww", "nbas", "per", "etat_sol"):
            d[k] = code(pd.to_numeric(d[k], errors="coerce"))
        P.append(stretch(d, pd.to_datetime(d.date.astype(str), format="%Y%m%d%H%M%S"), f"{y}-01-01", f"{y}-04-01", c))
    return P, [], "etat_sol"


@table(
    "weather and ocean", "Hourly climate observations, Vancouver Intl A", "Environment and Climate Change Canada",
    "https://api.weather.gc.ca/collections/climate-hourly",
    "ECCC Data Servers End-use Licence 2.1", "https://github.com/ECCC-MSC/open-data/blob/master/docs/licence/readme_en.md", same_season=True,
    note="2015-2016, 2018-2019, 2022-2023. The text NA in the weather column means that no weather was reported and is a category.",
)  # fmt: skip
def eccc_vancouver():
    c = "TEMP DEW_POINT_TEMP HUMIDEX RELATIVE_HUMIDITY STATION_PRESSURE VISIBILITY WEATHER_ENG_DESC WINDCHILL WIND_DIRECTION WIND_SPEED".split()
    u = "https://api.weather.gc.ca/collections/climate-hourly/items?CLIMATE_IDENTIFIER=1108395"
    u += "&datetime={}-01-01/{}-12-31&sortby=LOCAL_DATE&f=csv&limit=10000&offset={}"
    P = []
    for y in (2015, 2018, 2022):
        d = read(*[u.format(y, y + 1, o) for o in (0, 10000)], usecols=["LOCAL_DATE", *c], keep_default_na=False, na_values=[""])
        P.append(stretch(d, pd.to_datetime(d.LOCAL_DATE), f"{y}-01-01", f"{y + 2}-01-01", c))
    return P, [], "WEATHER_ENG_DESC"


@table(
    "weather and ocean", "klima-v2-1h, station 5904 Vienna Hohe Warte, hourly", "GeoSphere Austria",
    "https://data.hub.geosphere.at/dataset/klima-v2-1h",
    "CC BY 4.0", CC4, same_season=True,
    note="2010-2012, 2016-2018, 2022-2024.",
)  # fmt: skip
def geosphere_vienna():
    c = "tl,rf,p,ff,dd,ffx,ddx,rr,rrm,cglo,so_h,tb10,tb20,tb50,tsmin"
    u = f"https://dataset.api.hub.geosphere.at/v1/station/historical/klima-v2-1h?parameters={c}&station_ids=5904"
    u += "&start={}-01-01T00:00&end={}-12-31T23:00&output_format=csv"
    P = []
    for y in (2010, 2016, 2022):
        d = read(u.format(y, y + 2))
        P.append(stretch(d, when(d.time), f"{y}-01-01", f"{y + 3}-01-01", c.split(",")))
    return P, [], "rr"


@table(
    "weather and ocean", "Automatic weather stations, hourly, station 6472 Humain", "Royal Meteorological Institute of Belgium",
    "https://opendata.meteo.be/geonetwork/srv/api/records/RMI_DATASET_AWS_1HOUR",
    "CC BY 4.0", CC4, same_season=True,
    note="2018-2019, 2020-2021, 2023-2024.",
)  # fmt: skip
def rmi_humain():
    c = "precip_quantity,temp_dry_shelter_avg,temp_grass_pt100_avg,temp_soil_avg,temp_soil_avg_5cm,temp_soil_avg_10cm,temp_soil_avg_20cm,temp_soil_avg_50cm"
    c += ",wind_speed_10m,wind_speed_avg_30m,wind_gusts_speed,humidity_rel_shelter_avg,pressure,sun_duration,short_wave_from_sky_avg,sun_int_avg"
    u = "https://opendata.meteo.be/service/ows?service=wfs&version=2.0.0&request=GetFeature&typenames=aws:aws_1hour&outputformat=csv&sortby=timestamp"
    u += f"&propertyName=code,timestamp,{c}&CQL_FILTER=code=6472%20AND%20timestamp%20BETWEEN%20'{{}}-01-01T00:00:00'%20AND%20'{{}}-12-31T23:00:00'"
    P = []
    for y in (2018, 2020, 2023):
        d = read(u.format(y, y + 1))
        P.append(stretch(d, when(d.timestamp), f"{y}-01-01", f"{y + 2}-01-01", c.split(",")))
    return P, [], "precip_quantity"


# ocean, snow, soil, lake
@table(
    "weather and ocean", "Irish Weather Buoy Network, hourly", "Marine Institute, Ireland",
    "https://erddap.marine.ie/erddap/info/IWBNetwork/index.html",
    "CC BY 4.0", CC4, same_season=True,
    note="2011, 2016, 2022, all buoys, ordered by time and buoy. Dropped: DewPoint (empty later), QC_Flag (one value per period).",
)  # fmt: skip
def irish_buoys():
    c = "AtmosphericPressure,WindDirection,WindSpeed,Gust,WaveHeight,WavePeriod,MeanWaveDirection,Hmax,AirTemperature,SeaTemperature,RelativeHumidity"
    u = f"https://erddap.marine.ie/erddap/tabledap/IWBNetwork.csv?station_id,time,{c}"
    u += "&time%3E={}-01-01T00:00:00Z&time%3C{}-01-01T00:00:00Z&orderBy(%22time%22)"
    P = []
    for y in (2011, 2016, 2022):
        d = read(u.format(y, y + 1), skiprows=[1], encoding="latin-1").sort_values(["time", "station_id"])
        P.append(stretch(d, when(d.time), f"{y}-01-01", f"{y + 1}-01-01", c.split(",")))
    return P, [], "WaveHeight"


@table(
    "weather and ocean", "IMIS snow station Weissfluhjoch WFJ2, 30 minutes", "WSL Institute for Snow and Avalanche Research SLF",
    "https://measurement-data.slf.ch/",
    "CC BY 4.0", "https://www.slf.ch/en/services-and-products/slf-data-service", same_season=True,
    note="Two hydrological years from October 2009, 2015 and 2021.",
)  # fmt: skip
def slf_weissfluhjoch():
    c = "TA_30MIN_MEAN VW_30MIN_MEAN VW_30MIN_MAX DW_30MIN_MEAN RH_30MIN_MEAN HS TS0_30MIN_MEAN TS25_30MIN_MEAN TS50_30MIN_MEAN TS100_30MIN_MEAN"
    c = (c + " RSWR_30MIN_MEAN TSS_30MIN_MEAN").split()
    f, P = fetch("https://measurement-data.slf.ch/imis/data/by_station/WFJ2.csv", ".csv"), []
    for y in (2009, 2015, 2021):
        d = read_part(f, "measure_date", f"{y}-10-01", f"{y + 2}-10-01", usecols=["measure_date", *c])
        P.append(stretch(d, when(d.measure_date), f"{y}-10-01", f"{y + 2}-10-01", c))
    return P, [], None


@table(
    "weather and ocean", "Weather station Mythenquai on Lake Zurich, 10 minutes", "City of Zurich",
    "https://data.stadt-zuerich.ch/dataset/sid_wapo_wetterstationen",
    "CC0", "http://www.opendefinition.org/licenses/cc-zero", same_season=True,
    note="1 January to 8 November of 2010, 2017 and 2024 (the 2010 series stops on 9 November).",
)  # fmt: skip
def zurich_mythenquai():
    c = "air_temperature water_temperature wind_gust_max_10min wind_speed_avg_10min wind_force_avg_10min wind_direction windchill barometric_pressure_qfe"
    c = (c + " precipitation dew_point global_radiation humidity water_level").split()
    u = "https://data.stadt-zuerich.ch/dataset/sid_wapo_wetterstationen/download/messwerte_mythenquai_seit2007-heute.parquet"
    d = pd.read_parquet(fetch(u, ".parquet"), columns=["timestamp_utc", *c])
    t = when(d.timestamp_utc)
    return [stretch(d, t, f"{y}-01-01", f"{y}-11-09", c) for y in (2010, 2017, 2024)], [], "wind_force_avg_10min"


@table(
    "weather and ocean", "Soil Moisture Network, station AEEI4, hourly", "Iowa State University, Iowa Environmental Mesonet",
    "https://mesonet.agron.iastate.edu/agclimate/",
    "public domain", "https://mesonet.agron.iastate.edu/disclaimer.php", same_season=True,
    note="Two years from October 2015, 2018 and 2020: solar radiation and evapotranspiration are recorded in other units before 24 May 2015, and "
    "sensors of the station fail one after the other from October 2022. October 2017 is as near to the midpoint but has a hole of 20 days.",
)  # fmt: skip
def isu_soil():
    c = "tmpf relh solar precip speed drct et soil04t soil12t soil24t soil50t soil12vwc soil24vwc soil50vwc".split()
    u = "https://mesonet.agron.iastate.edu/cgi-bin/request/isusm.py?mode=hourly&station=AEEI4&year1={}&month1=10&day1=1&hour1=0&minute1=0"
    u += "&year2={}&month2=10&day2=1&hour2=0&minute2=0&format=comma&missing=-99&tz=UTC"
    P = []
    for y in (2015, 2018, 2020):
        d = read(u.format(y, y + 2), na_values=["-99", "-99.0", "-99.00"])
        P.append(stretch(d, when(d.valid), f"{y}-10-01", f"{y + 2}-10-01", c))
    return P, [], "soil12vwc"


# air and water quality
@table(
    "air and water quality", "Air quality monitoring, Rocklea, hourly", "Queensland Government",
    "https://www.data.qld.gov.au/dataset/air-quality-monitoring-2013",
    "CC BY 4.0", CC4, same_season=True,
    note="2013-2014, 2018-2019, 2023-2024. The light scattering column was renamed from Bsp to Visibility-reducing Particles (same unit). Dropped: "
    "solar radiation (missing in 2023-2024).",
)  # fmt: skip
def queensland_rocklea():
    old, portal = "https://data.des.qld.gov.au/__data/assets/file", "https://www.data.qld.gov.au/dataset"
    files = {
        2013: [f"{old}/0016/84004/rocklea-aq-2013.csv", f"{old}/0017/84005/rocklea-aq-2014.csv"],
        2018: [
            f"{portal}/489af055-2f85-413d-8543-4b8817d15d93/resource/21cdca42-7b29-467c-a61b-62240f1da9af/download/rocklea-aq-2018.csv",
            f"{portal}/827a95bc-7160-4510-9a75-b4b4d22042a6/resource/a2b3f8f2-665c-413f-96bf-7634017bfe47/download/rocklea-aq-2019.csv",
        ],
        2023: [
            f"{portal}/1e627b1a-5ac4-440e-bb78-7c7f2537b2de/resource/f4144c81-a0a5-4daa-94a9-002db3c76029/download/rocklea-aq-2023.csv",
            "https://files.science-data.qld.gov.au/air_quality/site/rocklea-aq-2024.csv",
        ],
    }
    c = ["Wind Direction (degTN)", "Wind Speed (m/s)", "Wind Sigma Theta (deg)", "Wind Speed Std Dev (m/s)", "Air Temperature (degC)", "Relative Humidity (%)"]
    c += ["Rainfall (mm)", "Barometric Pressure (hPa)", "Ozone (ppm)", "Nitrogen Oxide (ppm)", "Nitrogen Dioxide (ppm)", "Nitrogen Oxides (ppm)"]
    c += ["PM10 (ug/m^3)", "PM2.5 (ug/m^3)", "Visibility-reducing Particles (Mm^-1)"]
    P = []
    for y, urls in files.items():
        d = read(*urls, encoding="latin-1").rename(columns={"Bsp (Mm^-1)": c[-1]})
        P.append(stretch(d, pd.to_datetime(d.Date + " " + d.Time, format="%d/%m/%Y %H:%M"), f"{y}-01-01", f"{y + 2}-01-01", c))
    return P, [], "PM2.5 (ug/m^3)"


@table(
    "air and water quality", "Marine water quality, monthly samples at all stations and depths", "Environmental Protection Department, Hong Kong",
    "https://data.gov.hk/en-data/dataset/hk-epd-marineteam-marine-water-quality-historical-data-en",
    "DATA.GOV.HK terms (free reuse with attribution)", "https://data.gov.hk/en/terms-and-conditions", same_season=True,
    note="2005-2011, 2012-2018, 2019-2025: seven years are needed for 17,000 samples. Values below a detection limit (<x) are x/2. Unionised "
    "ammonia below the limit is written 0.001 until 2011, 0 in 2017 and <0.001 in the other years: all set to 0.001. Dropped: Total Inorganic "
    "Nitrogen (a sum of other columns).",
)  # fmt: skip
def hk_marine_water():
    P = []
    for y in (2005, 2012, 2019):
        u = "https://cd.epic.epd.gov.hk/marinepsi/en/marinehistorical/marine-historical-{}-en.csv"
        d = read(*[u.format(k) for k in range(y, y + 7)], encoding="utf-8-sig", dtype=str)
        d.columns = d.columns.str.replace("\u03bc", "u").str.replace("\u00b5", "u").str.replace("\u00b0", "deg ")
        c = [k for k in d.columns if k not in ("Station", "Dates", "Sample No", "Total Inorganic Nitrogen (mg/L)")]
        d = d.sort_values(["Dates", "Station", "Sample No"], kind="stable")
        for k in c:
            s = d[k].str.strip()
            if k in ("Water Control Zone", "Depth"):
                d[k] = s.str.upper()
            else:
                d[k] = pd.to_numeric(s.str.lstrip("<"), errors="coerce") * np.where(s.str.startswith("<", na=False), 0.5, 1.0)
        d["Unionised Ammonia (mg/L)"] = d["Unionised Ammonia (mg/L)"].clip(lower=0.001)
        P.append(stretch(d, pd.to_datetime(d.Dates), f"{y}-01-01", f"{y + 7}-01-01", c))
    return P, [], "Chlorophyll-a (ug/L)"


# electricity grids
@table(
    "energy", "eCO2mix national, consolidated and definitive data, half-hourly", "RTE (France)",
    "https://odre.opendatasoft.com/explore/dataset/eco2mix-national-cons-def/",
    "Licence Ouverte 2.0", ETALAB, same_season=True,
    note="2013-2014, 2017-2018, 2021-2022. Left out: rows at quarter past and quarter to (forecasts only) and the two filler rows for the hour that "
    "the change to summer time skips. A forecast of 0 MW (9 to 11 April 2021) is missing.",
)  # fmt: skip
def rte_eco2mix():
    c = "consommation,prevision_j1,prevision_j,fioul,charbon,gaz,nucleaire,eolien,solaire,hydraulique,pompage,bioenergies,ech_physiques,taux_co2"
    c += ",ech_comm_angleterre,ech_comm_espagne,ech_comm_italie,ech_comm_suisse,ech_comm_allemagne_belgique,gaz_cogen,gaz_ccg"
    c += ",hydraulique_fil_eau_eclusee,hydraulique_lacs,hydraulique_step_turbinage"
    u = f"https://odre.opendatasoft.com/api/explore/v2.1/catalog/datasets/eco2mix-national-cons-def/exports/csv?select=date_heure,heure,{c}"
    u += "&where=date_heure%3E%3Ddate'{}-01-01'%20and%20date_heure%3Cdate'{}-01-01'%20and%20consommation%20is%20not%20null&order_by=date_heure&timezone=UTC"
    P = []
    for y in (2013, 2017, 2021):
        d = read(u.format(y, y + 2), sep=";", encoding="utf-8-sig").sort_values(["date_heure", "heure"]).drop_duplicates("date_heure", keep="last")
        d["prevision_j"] = d.prevision_j.where(d.prevision_j != 0)
        P.append(stretch(d, when(d.date_heure), f"{y}-01-01", f"{y + 2}-01-01", c.split(",")))
    return P, [], "consommation"


@table(
    "energy", "Production and Consumption - Settlement, hourly, DK1 and DK2", "Energinet (Denmark)",
    "https://www.energidataservice.dk/tso-electricity/ProductionConsumptionSettlement",
    "CC BY 4.0", "https://www.energidataservice.dk/terms-and-conditions", same_season=True,
    note="2021, 2022, 2024. Dropped: ExchangeGB_MWh (no cable in 2021).",
)  # fmt: skip
def energinet_settlement():
    u = "https://api.energidataservice.dk/dataset/ProductionConsumptionSettlement/download?format=CSV"
    u += "&start=2021-01-01T00:00&end=2025-01-01T01:00&sort=HourUTC%20asc"
    d = read(u, sep=";", decimal=",", encoding="utf-8-sig").sort_values(["HourUTC", "PriceArea"])  # one request: the server allows one per five minutes
    c = [k for k in d.columns if k not in ("HourUTC", "HourDK", "ExchangeGB_MWh")]
    t = pd.to_datetime(d.HourUTC)
    return [stretch(d, t, f"{y}-01-01", f"{y + 1}-01-01", c) for y in (2021, 2022, 2024)], [], "GrossConsumptionMWh"


@table(
    "energy", "Historic Demand Data, half-hourly", "National Energy System Operator (Great Britain)",
    "https://www.neso.energy/data-portal/historic-demand-data",
    "NESO Open Data Licence 1.0", "https://www.neso.energy/data-portal/neso-open-licence", same_season=True,
    note="2014-2015, 2018-2019, 2023-2024. Dropped: installed capacities (steps in time), cables and columns that are not in all years or hold one "
    "value. A demand of 0 MW (7 rows) is missing.",
)  # fmt: skip
def neso_demand():
    n = "https://api.neso.energy/dataset/8f2fe0af-871c-488d-8bad-960426f24601/resource"
    files = {
        2014: ("b9005225-49d3-40d1-921c-03ee2d83a2ff", "cc505e45-65ae-4819-9b90-1fbb06880293"),
        2018: ("fcb12133-0db0-4f27-a4a5-1669fd9f6d33", "dd9de980-d724-415a-b344-d8ae11321432"),
        2023: ("bf5ab335-9b40-4ea4-b93a-ab4af7bce003", "f6d02c0f-957b-48cb-82ee-09003f2ba759"),
    }
    c = "ND TSD ENGLAND_WALES_DEMAND EMBEDDED_WIND_GENERATION EMBEDDED_SOLAR_GENERATION PUMP_STORAGE_PUMPING"
    c = (c + " IFA_FLOW BRITNED_FLOW MOYLE_FLOW EAST_WEST_FLOW").split()
    P = []
    for y, ids in files.items():
        d = read(*[f"{n}/{i}/download/demanddata_{y + k}.csv" for k, i in enumerate(ids)], usecols=["SETTLEMENT_DATE", "SETTLEMENT_PERIOD", *c])
        s = d.SETTLEMENT_DATE.str.title()  # 01-JAN-2014 or 01-Jan-23
        day = pd.to_datetime(s.where(s.str.len() == 11, s.str[:7] + "20" + s.str[7:]), format="%d-%b-%Y")
        day = day.dt.tz_localize("Europe/London").dt.tz_convert("UTC").dt.tz_localize(None)  # days of 46 and 50 half hours in the right order
        d["ENGLAND_WALES_DEMAND"] = d.ENGLAND_WALES_DEMAND.where(d.ENGLAND_WALES_DEMAND != 0)
        P.append(stretch(d, day + pd.to_timedelta(30 * (d.SETTLEMENT_PERIOD - 1), unit="min"), f"{y}-01-01", f"{y + 2}-01-01", c))
    return P, [], "ND"


# satellite fire detections
@table(
    "public safety", "CWFIS Fire M3 hotspots with fuel, weather and fire weather index, North America", "Natural Resources Canada",
    "https://cwfis.cfs.nrcan.gc.ca/downloads/hotspots/archive/",
    "Open Government Licence - Canada", "https://cwfis.cfs.nrcan.gc.ca/downloads/licence.txt", same_season=True,
    note="21 March to 12 April of 2012, 2014 and 2016 (the 2016 file has holes of days before 21 March; one more day would pass 48,000 rows). A "
    "radiative power of 0 means not given; ecozones 5a, 6a and 6b are 5 and 6.",
)  # fmt: skip
def cwfis_hotspots():
    c = "satellite sensor frp country ecozone elev slope aspect fuel pconif temp rh ws wd pcp ffmc dmc dc bui isi fwi sfc tfc ros hfi".split()
    P = []
    for y in (2012, 2014, 2016):
        f = fetch(f"https://cwfis.cfs.nrcan.gc.ca/downloads/hotspots/archive/{y}_hotspots.zip", ".zip")
        d = read_part(f, "rep_date", f"{y}-03-21", f"{y}-04-13", usecols=["rep_date", *c], dtype={"ecozone": str})
        t = pd.to_datetime(d.rep_date)
        d = d.assign(hour=t.dt.hour, ecozone="z" + d.ecozone.str.rstrip("ab"), country=d.country.where(d.country != "?"), frp=d.frp.where(d.frp != 0))
        P.append(stretch(d, t, f"{y}-03-21", f"{y}-04-13", ["hour", *c]))
    return P, [], "fuel"


@table(
    "public safety", "Programa Queimadas, fire detections in Brazil, all satellites", "INPE (Brazil)",
    "https://data.inpe.br/queimadas/dados-abertos/",
    "CC BY-SA 4.0", "https://data.inpe.br/queimadas/faq/", same_season=True,
    note="1 to 11 January of 2023, 2024 and 2025. Dropped: municipality, coordinates, identifiers, and days without rain (the publisher's count was "
    "restarted and then grows by one per day, so it encodes the date). A radiative power of 0 means not given.",
)  # fmt: skip
def inpe_queimadas():
    c = "satelite estado bioma precipitacao risco_fogo frp".split()
    u = "https://dataserver-coids.inpe.br/queimadas/queimadas/focos/csv/mensal/Brasil/focos_mensal_br_"
    P = []
    for y, e in ((2023, ".zip"), (2024, ".csv"), (2025, ".csv")):
        d = read(f"{u}{y}01{e}", suffix=e, usecols=["data_hora_gmt", *c], na_values=["-999", "-999.0"])
        t = pd.to_datetime(d.data_hora_gmt)
        for k in ("satelite", "estado", "bioma"):
            d[k] = d[k].str.strip().str.upper()
        P.append(stretch(d.assign(hour=t.dt.hour, frp=d.frp.where(d.frp != 0)), t, f"{y}-01-01", f"{y}-01-12", ["hour", *c]))
    return P, [], "bioma"


@table(
    "public safety", "FIRMS MODIS active fire detections, Mexico", "NASA",
    "https://firms.modaps.eosdis.nasa.gov/country/",
    "CC0 (NASA science data)", "https://science.data.nasa.gov/about/license", same_season=True,
    note="January to April of 2014, 2018 and 2023. Dropped: version of the algorithm, coordinates. A radiative power of 0 (2 rows) means not given.",
)  # fmt: skip
def firms_mexico():
    c = "brightness scan track satellite confidence bright_t31 frp daynight type".split()
    P = []
    for y in (2014, 2018, 2023):
        d = read(f"https://firms.modaps.eosdis.nasa.gov/data/country/modis/{y}/modis_{y}_Mexico.csv", dtype={"acq_time": str})
        t = pd.to_datetime(d.acq_date + d.acq_time.str.zfill(4), format="%Y-%m-%d%H%M")
        P.append(stretch(d.assign(hour=t.dt.hour, frp=d.frp.where(d.frp != 0)), t, f"{y}-01-01", f"{y}-05-01", ["hour", *c]))
    return P, [], "type"
