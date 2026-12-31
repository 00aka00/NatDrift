"""Tables from public portals outside the United States (see periods.py). One loader per table.

P2 is the year nearest to the middle (the earlier one of two equally near years).
Many sources give only the day or the month. Where they have no order of arrival inside that unit (their rows are then sorted by town, plate
or office), `coarse` puts the rows of one day or month in random order with a fixed seed. `_t` is the time of a record and is never used as a column.
Records that exist only when something happens have natural pauses: `_seg` marks pauses longer than 1% of the stretch and longer than five days.
"""

import json
import re
import time
import unicodedata
from urllib.parse import quote

from periods import fetch, np, pd, socrata, table

CC4 = "https://creativecommons.org/licenses/by/4.0/"


def clean(v):
    """Upper case, single blanks, no accents; empty and NULL are missing."""
    v = "".join(c for c in unicodedata.normalize("NFKD", str(v)) if not unicodedata.combining(c))
    v = " ".join(v.upper().split())
    return np.nan if v in ("", "NULL") else v


def tidy(d, codes=()):
    """Clean all text columns. Columns named in `codes` hold numbers that only name classes: they become text."""
    for c in d.columns:
        if c in codes:
            d[c] = d[c].map(lambda v: "c" + str(v).strip().upper().removesuffix(".0"), na_action="ignore")
        elif not (pd.api.types.is_numeric_dtype(d[c]) or pd.api.types.is_datetime64_any_dtype(d[c])):
            d[c] = d[c].map({v: clean(v) for v in d[c].dropna().unique()})
    return d


def coarse(d):
    """Sort by the coarse time _t, random order (fixed seed) inside one value of _t."""
    r = np.random.default_rng(0).permutation(len(d))
    return d.iloc[np.lexsort((r, d["_t"].values))]


def pieces(d, limit):
    """Add _seg: a new number after every gap in time longer than `limit`."""
    return d.assign(_seg=(d["_t"].diff() > pd.Timedelta(limit)).cumsum().values)


# business and finance
@table("business and finance", "SECOP II electronic contracts", "Colombia Compra Eficiente", "https://www.datos.gov.co/d/jbjy-vk9h",
       "CC BY-SA 4.0", "https://creativecommons.org/licenses/by-sa/4.0/", same_season=True,
       note="Contracts by time of signature from 1 January 2021, 2022, 2024. No supplier names or ids requested. The flag 'has been settled' (liquidaci_n) "
            "is left out: it shows the state at the download and so the age of the contract.")  # fmt: skip
def colombia_secop2_contracts():
    cols = ("departamento,orden,sector,rama,entidad_centralizada,codigo_de_categoria_principal,tipo_de_contrato,modalidad_de_contratacion,"
            "justificacion_modalidad_de,tipodocproveedor,es_grupo,es_pyme,habilita_pago_adelantado,obligaci_n_ambiental,"
            "origen_de_los_recursos,destino_gasto,valor_del_contrato,duraci_n_del_contrato")  # fmt: skip
    P = []
    for y in (2021, 2022, 2024):
        w = f"fecha_de_firma >= '{y}-01-01' AND fecha_de_firma < '{y}-02-01'"
        d = tidy(socrata("https://www.datos.gov.co/resource/jbjy-vk9h", "fecha_de_firma," + cols, w, "fecha_de_firma,id_contrato", 48000))
        q = d.pop("duraci_n_del_contrato").astype(str).str.extract(r"([\d.]+) *(HORA|DIA|SEMANA|MES|ANO)")
        d["duration_days"] = pd.to_numeric(q[0], errors="coerce") * q[1].map(dict(HORA=1 / 24, DIA=1, SEMANA=7, MES=30, ANO=365))
        d.insert(0, "_t", pd.to_datetime(d.pop("fecha_de_firma")))
        d["hour"] = d["_t"].dt.hour
        P.append(d)
    return P, ["_t"], "modalidad_de_contratacion"


@table("business and finance", "AusTender contract notices", "Department of Finance (Australia)",
       "https://data.gov.au/data/dataset/historical-australian-government-contract-data", "CC BY 3.0 AU", "https://creativecommons.org/licenses/by/3.0/au/",
       same_season=True,
       note="Notices published from 1 July 2014, 2015, 2017 in order of publication and contract number. Amendments of earlier contracts left out. "
            "A new piece starts after the Christmas closure.")  # fmt: skip
def australia_austender_contracts():
    base = "https://data.gov.au/data/dataset/5c7fa69b-b0e9-4553-b8df-2a022dd2e982/resource/"
    files = {2014: "561a549b-5a65-450e-86cf-81d392d8fef3/download/20142015fy.csv",
             2015: "293b97f5-25f6-4667-aa3e-fd7ddbdec363/download/20152016-fy-austender-cns.zip",
             2017: "bc2097b7-8116-4e9d-9953-98813635892a/download/17-18-fy-dataset.csv"}  # fmt: skip
    keep = ["Agency Name", "Value", "UNSPSC Code", "Procurement Method", "Confidentiality Contract Flag", "Confidentiality Outputs Flag", "Consultancy Flag",
            "Consultancy Reason", "Supplier Postcode", "Supplier Country", "Supplier ABN Exempt", "Division", "Office Postcode"]  # fmt: skip
    new, P = {"UNSPSC": "UNSPSC Code", "Contract Value": "Value"}, []
    for y, f in files.items():
        use = lambda c: new.get(c, c) in keep + ["Parent Contract ID", "Contract ID", "Publish Date"]
        d = pd.read_csv(fetch(base + f, f[-4:]), dtype=str, usecols=use, encoding="utf-8", encoding_errors="replace").rename(columns=new)
        d = d[d["Parent Contract ID"].isna()]
        d["_t"] = pd.to_datetime(d["Publish Date"], format="%d/%m/%Y", errors="coerce")
        d = d[(d["_t"] >= f"{y}-07-01") & (d["_t"] < f"{y + 1}-07-01")]
        d["_n"] = pd.to_numeric(d["Contract ID"].str.extract(r"(\d+)")[0])
        d = d.sort_values(["_t", "_n"], kind="stable")[["_t", *keep]]
        d["Value"] = pd.to_numeric(d["Value"].str.replace(",", ""), errors="coerce")
        d = tidy(d, ["UNSPSC Code", "Supplier Postcode", "Office Postcode"])
        for c in ("Supplier Postcode", "Office Postcode"):  # fillers such as ".", "XXXX", "WITHHELD", "0", "9999" are missing
            d[c] = d[c].where(d[c].str.contains(r"\d", na=False) & ~d[c].str.fullmatch(r"c(?:0+|9{4,})", na=False))
        P.append(pieces(d, "5D"))
    return P, ["_t"], "Procurement Method"


# property and permits
@table("property and permits", "HDB resale flat prices", "Housing & Development Board (Singapore)",
       "https://data.gov.sg/datasets/d_8b84c4ee58e3cfc0ece0d773c8ca6abc/view", "Singapore Open Data Licence 1.0", "https://data.gov.sg/open-data-licence",
       same_season=True, note="January of year one to September of year two, from 2017, 2020, 2023. Time is the month; random order inside a month.")  # fmt: skip
def singapore_hdb_resale():
    P = []
    for y, first, last in ((2017, 0, 30000), (2020, 60000, 100000), (2023, 140000, 190000)):
        pages = []
        for o in range(first, last + 1, 10000):
            url = "https://data.gov.sg/api/action/datastore_search?resource_id=d_8b84c4ee58e3cfc0ece0d773c8ca6abc&limit=10000&sort=month%20asc,_id%20asc"
            pages.append(pd.DataFrame(json.load(open(fetch(f"{url}&offset={o}", ".json"), encoding="utf-8"))["result"]["records"]))
            time.sleep(5)
        d = pd.concat(pages, ignore_index=True).drop_duplicates("_id")
        assert (y == 2017 or d["month"].min() < f"{y}-01") and d["month"].max() > f"{y + 1}-09", "months are not complete"
        d = d[(d["month"] >= f"{y}-01") & (d["month"] <= f"{y + 1}-09")]
        d["_t"] = pd.to_datetime(d["month"])
        d = d[["_t", "town", "flat_type", "storey_range", "floor_area_sqm", "flat_model", "lease_commence_date", "resale_price"]]
        P.append(tidy(coarse(d)))
    return P, ["_t"], "resale_price"


@table("property and permits", "Property sales (DVF), Gironde", "Etalab and DGFiP (France)",
       "https://www.data.gouv.fr/fr/datasets/demandes-de-valeurs-foncieres-geolocalisees/", "Licence Ouverte 2.0",
       "https://www.etalab.gouv.fr/licence-ouverte-open-licence/", same_season=True,
       note="Sales of 2021, 2023, 2025. The first line of every sale (a sale has one line per parcel or building part). Random order inside a day.")  # fmt: skip
def france_dvf_gironde():
    cols = ["nature_mutation", "valeur_fonciere", "nom_commune", "nombre_lots", "type_local", "surface_reelle_bati", "nombre_pieces_principales",
            "nature_culture", "nature_culture_speciale", "surface_terrain", "lot1_surface_carrez"]  # fmt: skip
    P = []
    for y in (2021, 2023, 2025):
        f = fetch(f"https://files.data.gouv.fr/geo-dvf/latest/csv/{y}/departements/33.csv.gz", ".csv.gz")
        d = pd.read_csv(f, usecols=["id_mutation", "date_mutation", *cols], low_memory=False).drop_duplicates("id_mutation")
        d["_t"] = pd.to_datetime(d["date_mutation"])
        P.append(tidy(coarse(d[["_t", *cols]])))
    return P, ["_t"], "valeur_fonciere"


def floors(v):
    """Chinese numeral of a floor count such as 二十三層; anything else is missing."""
    m = re.fullmatch("([一二三四五六七八九]?)(十?)([一二三四五六七八九]?)層", str(v))
    if not m or not any(m.groups()) or (not m[2] and m[1] and m[3]):
        return np.nan
    n = lambda c: "一二三四五六七八九".index(c) + 1 if c else 0
    return (n(m[1]) or 1) * 10 + n(m[3]) if m[2] else n(m[1]) + n(m[3])


@table("property and permits", "Actual price registration, New Taipei City", "Ministry of the Interior (Taiwan)",
       "https://plvr.land.moi.gov.tw/DownloadOpenData", "Open Government Data License 1.0 (Taiwan)", "https://data.gov.tw/en/license", same_season=True,
       note="Sales of January to September 2017, 2020, 2023 (registered in the same year). Random order inside a day.")  # fmt: skip
def taiwan_real_price_new_taipei():
    import zipfile

    cols = ["鄉鎮市區", "交易標的", "土地移轉總面積平方公尺", "都市土地使用分區", "移轉層次", "總樓層數", "建物移轉總面積平方公尺", "建物現況格局-房",
            "建物現況格局-廳", "建物現況格局-衛", "建物現況格局-隔間", "有無管理組織", "總價元", "單價元平方公尺", "車位類別", "車位總價元", "主建物面積",
            "附屬建物面積", "陽台面積"]  # fmt: skip
    P = []
    for y in (2017, 2020, 2023):
        q = []
        for s in (1, 2, 3, 4):
            z = zipfile.ZipFile(fetch(f"https://plvr.land.moi.gov.tw/DownloadSeason?season={y - 1911}S{s}&type=zip&fileName=lvr_landcsv.zip", ".zip"))
            q.append(pd.read_csv(z.open("f_lvr_land_a.csv"), skiprows=[1], dtype=str, usecols=["交易年月日", *cols]))
        d = pd.concat(q, ignore_index=True)
        x = pd.to_numeric(d["交易年月日"], errors="coerce") + 19110000
        d = d.assign(_t=pd.to_datetime(x.astype("Int64").astype(str), format="%Y%m%d", errors="coerce"))
        d = d[(d["_t"] >= f"{y}-01-01") & (d["_t"] < f"{y}-10-01")]
        d["總樓層數"] = d["總樓層數"].map(floors)
        # 2017: 住; later 都市:住 and 都市:其他:(description): the prefix and the description are new, the five classes are the same.
        # A few later rows repeat the class of land outside the urban plan (非都市), which 2017 leaves empty in this column.
        v = d["都市土地使用分區"].str.replace("^都市[:：]", "", regex=True).str.replace("^其他.*", "其他", regex=True)
        d["都市土地使用分區"] = v.where(~v.str.startswith("非都市", na=False))
        P.append(tidy(coarse(d[["_t", *cols]])))
    return P, ["_t"], "單價元平方公尺"


@table("property and permits", "Building permits", "City of Calgary", "https://data.calgary.ca/d/c2es-76ed", "Open Government Licence - City of Calgary 2.1",
       "https://data.calgary.ca/stories/s/Open-Calgary-Terms-of-Use/u45n-7awa", same_season=True,
       note="Permits applied for in 2016-2017, 2019-2020, 2022-2023; inside a day by permit number.")  # fmt: skip
def calgary_building_permits():
    cols = ("permittype,permittypemapped,permitclass,permitclassgroup,permitclassmapped,workclass,workclassgroup,workclassmapped,housingunits,"
            "estprojectcost,totalsqft,communitycode,locationcount,locationtypes")  # fmt: skip
    P = []
    for y in (2016, 2019, 2022):
        w = f"applieddate >= '{y}-01-01' AND applieddate < '{y + 2}-01-01'"
        d = socrata("https://data.calgary.ca/resource/c2es-76ed", "applieddate," + cols, w, "applieddate,permitnum")
        d.insert(0, "_t", pd.to_datetime(d.pop("applieddate")))
        P.append(tidy(d))
    return P, ["_t"], "permitclassgroup"


@table("property and permits", "National planning applications", "Department of Housing, Local Government and Heritage (Ireland)",
       "https://data.gov.ie/dataset/national-planning-applications", "CC BY 4.0", CC4, same_season=True,
       note="Applications received in 2017, 2020, 2023. Status and decision as of the download. Random order inside a day.")  # fmt: skip
def ireland_planning_applications():
    base = "https://services.arcgis.com/NzlPQPKn5QF9v2US/arcgis/rest/services/IrishPlanningApplications/FeatureServer/0/query"
    cols = ["PlanningAuthority", "ApplicationStatus", "ApplicationType", "Decision", "LandUseCode", "AreaofSite", "NumResidentialUnits",
            "OneOffHouse", "FloorArea"]  # fmt: skip
    P = []
    for y in (2017, 2020, 2023):
        w, rows = quote(f"ReceivedDate>=DATE '{y}-01-01' AND ReceivedDate<DATE '{y + 1}-01-01'"), []
        while len(rows) % 2000 == 0:
            url = f"{base}?where={w}&outFields={','.join(cols)},ReceivedDate,DecisionDate&orderByFields=ReceivedDate,OBJECTID"
            page = json.load(open(fetch(f"{url}&resultOffset={len(rows)}&resultRecordCount=2000&returnGeometry=false&f=json", ".json"), encoding="utf-8"))
            rows += [r["attributes"] for r in page["features"]]
            if not page["features"]:
                break
        d = pd.DataFrame(rows)
        d["_t"] = pd.to_datetime(d["ReceivedDate"], unit="ms").dt.normalize()
        d["days_to_decision"] = (pd.to_datetime(d["DecisionDate"], unit="ms", errors="coerce").dt.normalize() - d["_t"]).dt.days
        d["days_to_decision"] = d["days_to_decision"].where(lambda v: v >= 0)  # a decision before the application is a wrong date
        P.append(tidy(coarse(d[["_t", *cols, "days_to_decision"]])))
    return P, ["_t"], "Decision"


# energy
@table("energy", "Energy performance certificates (CENED+2)", "Regione Lombardia (Italy)", "https://www.dati.lombardia.it/d/bbky-sde5", "CC0 1.0",
       "https://creativecommons.org/publicdomain/zero/1.0/", same_season=True,
       note="Certificates filed in March and April 2018, 2021, 2024. Random order inside a day.")  # fmt: skip
def lombardy_energy_certificates():
    cols = ("residenziale,classificazione_dpr,unita_immobiliare,nuova_costruzione,passaggio_proprieta,locazione,zona_climatica,anno_costruzione,"
            "superf_utile_riscaldata,superf_utile_raffrescata,volume_lordo_riscaldato,climatizzazione_estiva,prod_acqua_calda_sanitaria,classe_energetica,"
            "ep_gl_nren,ep_gl_ren,emissioni_co2,consumi_energia_elettrica,consumi_gas_naturale,rapporto_sv,ep_h_nd,ci_tipo_impianto_1,"
            "ci_vettore_energetico_1,ci_efficienza_media,comune")  # fmt: skip
    q = lambda y, m: socrata("https://www.dati.lombardia.it/resource/bbky-sde5", "data_ins," + cols, f"data_ins like '%/{m}/{y}'", "data_ins,cod_ape")
    P = []
    for y in (2018, 2021, 2024):
        d = pd.concat([q(y, "03"), q(y, "04")], ignore_index=True)
        d.insert(0, "_t", pd.to_datetime(d.pop("data_ins"), format="%d/%m/%Y"))
        P.append(tidy(coarse(d)))
    return P, ["_t"], "classe_energetica"


# transport
@table("transport", "Hourly vehicle counts by lane and class", "Kanton Basel-Stadt (Switzerland)", "https://data.bs.ch/explore/dataset/100006/",
       "CC BY 4.0", CC4, same_season=True, note="One row per hour and lane from 1 January 2024, 2025, 2026 (UTC).")  # fmt: skip
def basel_road_traffic_counts():
    cols = "sitename,directionname,lanename,valuesedited,total,mr,pw,pw0,lief,lief0,lief_aufl,lw,lw0,sattelzug,bus,andere"
    P = []
    for y in (2024, 2025, 2026):
        w = quote(f"datetimefrom>=date'{y}-01-01' and datetimefrom<date'{y}-02-01'")
        url = f"https://data.bs.ch/api/explore/v2.1/catalog/datasets/100006/exports/csv?select=datetimefrom,{cols}&where={w}"
        d = pd.read_csv(fetch(url + "&order_by=datetimefrom,sitecode,lanecode&delimiter=%3B", ".csv"), sep=";", encoding="utf-8-sig", nrows=48000)
        d.insert(0, "_t", pd.to_datetime(d.pop("datetimefrom"), utc=True))
        P.append(tidy(pieces(d, "7h")))
    return P, ["_t"], "total"


@table("transport", "Road sensor 1202, one row per vehicle", "Fintraffic / Digitraffic (Finland)", "https://www.digitraffic.fi/en/road-traffic/lam/",
       "CC BY 4.0", "https://www.digitraffic.fi/en/terms-of-service/", same_season=True,
       note="From Monday 17 January 2022, 16 January 2023, 15 January 2024. Derived: hour and seconds since the previous vehicle in the same lane.")  # fmt: skip
def finland_road_sensor_1202():
    names = ["year", "day", "hour", "minute", "second", "ms", "length_m", "lane", "direction", "vehicle_class", "speed_kmh", "faulty"]
    P = []
    for y, first in ((22, 17), (23, 16), (24, 15)):
        f = [fetch(f"https://tie.digitraffic.fi/api/tms/v1/history/raw/lamraw_1202_{y}_{day}.csv", ".csv") for day in range(first, first + 7)]
        d = pd.concat([pd.read_csv(x, sep=";", header=None, usecols=range(1, 13), names=["station", *names, "a", "b", "c"]) for x in f], ignore_index=True)
        s = ((d["day"] * 24 + d["hour"]) * 60 + d["minute"]) * 60 + d["second"] + d["ms"] / 1000
        d["_t"] = pd.Timestamp(2000 + y, 1, 1) + pd.to_timedelta(s - 86400, unit="s")
        d = d.sort_values("_t", kind="stable")
        d["gap_s"] = d.groupby(["direction", "lane"])["_t"].diff().dt.total_seconds()
        P.append(pieces(d[["_t", *names[6:], "hour", "gap_s"]], "2h"))
    return P, ["_t"], "vehicle_class"


@table("transport", "Bus delays", "Toronto Transit Commission", "https://open.toronto.ca/dataset/ttc-bus-delay-data/", "Open Government Licence - Toronto 1.0",
       "https://open.toronto.ca/open-data-licence/", same_season=True,
       note="Incidents of January to June 2024, 2025, 2026 by minute. The cause is left out: it is a text of 12 classes in 2024 and a code from another list "
            "since 2025. Line reduced to the route number, everything else in that field is OTHER.")  # fmt: skip
def toronto_ttc_bus_delays():
    base = "https://ckan0.cf.opendata.inter.prod-toronto.ca/dataset/e271cdae-8788-4980-96ce-6a5c95bc6618/resource/"
    cols = ["Date", "Time", "Line", "Day", "Min Delay", "Min Gap", "Bound"]
    old = {"Route": "Line", "Direction": "Bound"}  # names until 2024
    f = fetch(base + "7823b829-9952-4e4c-ac8f-0fe2ef53901c/download/ttc-bus-delay-data-2024.xlsx", ".xlsx")
    d = pd.read_excel(f, usecols=lambda c: old.get(c, c) in cols, dtype={"Route": str}).rename(columns=old)
    f = fetch(base + "b5725365-9252-4bfe-b6f4-cda7ddf74341/download/ttc-bus-delay-data-since-2025.csv", ".csv")
    d = pd.concat([d[cols], pd.read_csv(f, usecols=cols, low_memory=False)[cols]], ignore_index=True)
    d.insert(0, "_t", pd.to_datetime(d.pop("Date").astype(str).str[:10] + " " + d.pop("Time").astype(str).str[:5], format="%Y-%m-%d %H:%M"))
    d["hour"] = d["_t"].dt.hour
    d = tidy(d.sort_values("_t", kind="stable"))
    route = d["Line"].astype(str).str.extract(r"^0*([1-9]\d{0,2})(?!\d)")[0]
    d["Line"] = ("R" + route).fillna("OTHER").where(d["Line"].notna())
    d["Bound"] = d["Bound"].where(d["Bound"].isin([*"NSEWB"]))  # other signs are typing errors
    return [d[(d["_t"] >= f"{y}-01-01") & (d["_t"] < f"{y}-07-01")] for y in (2024, 2025, 2026)], ["_t"], None


@table("transport", "Registered vehicles by first Dutch registration", "RDW (Netherlands)",
       "https://opendata.rdw.nl/Voertuigen/Open-Data-RDW-Gekentekende_voertuigen/m9d7-ebf2", "public domain",
       "https://opendata.rdw.nl/api/views/m9d7-ebf2.json", same_season=True,
       note="Vehicles first registered from 1 March 2015, 2018, 2022, as in the register at the download. Random order inside a day.")  # fmt: skip
def netherlands_rdw_vehicles():
    t = "datum_eerste_tenaamstelling_in_nederland_dt"
    cols = ("voertuigsoort,merk,inrichting,aantal_zitplaatsen,eerste_kleur,aantal_cilinders,cilinderinhoud,massa_ledig_voertuig,"
            "toegestane_maximum_massa_voertuig,massa_rijklaar,maximum_massa_trekken_ongeremd,maximum_trekken_massa_geremd,catalogusprijs,aantal_deuren,"
            "aantal_wielen,europese_voertuigcategorie,vermogen_massarijklaar,wielbasis,bruto_bpm,zuinigheidsclassificatie")  # fmt: skip
    P = []
    for y in (2015, 2018, 2022):
        w = f"{t} >= '{y}-03-01T00:00:00' AND {t} < '{y}-04-01T00:00:00'"
        d = socrata("https://opendata.rdw.nl/resource/m9d7-ebf2", f"{t},{cols}", w, f"{t},kenteken")
        d.insert(0, "_t", pd.to_datetime(d.pop(t)))
        zero = ["aantal_wielen", "wielbasis", "vermogen_massarijklaar"]  # no wheels, no wheelbase or no power: not recorded
        d[zero] = d[zero].where(d[zero] != 0)
        d["toegestane_maximum_massa_voertuig"] = d["toegestane_maximum_massa_voertuig"].where(lambda v: v != 99999)
        P.append(tidy(coarse(d)))
    return P, ["_t"], "voertuigsoort"


@table("transport", "Train archive, stops at Utrecht Centraal", "Rijden de Treinen (Netherlands)", "https://www.rijdendetreinen.nl/en/open-data/train-archive",
       "CC BY 4.0", CC4, same_season=True,
       note="All stops at Utrecht Centraal in January 2023, 2024, 2025 by planned departure (arrival if the train ends there).")  # fmt: skip
def netherlands_train_stops_utrecht():
    cols = ["Service:Type", "Service:Company", "Service:Completely cancelled", "Service:Partly cancelled", "Service:Maximum delay", "Stop:Arrival delay",
            "Stop:Arrival cancelled", "Stop:Departure delay", "Stop:Departure cancelled", "Stop:Platform change", "Stop:Planned platform",
            "Stop:Actual platform"]  # fmt: skip
    station, dep, arr = "Stop:Station code", "Stop:Departure time", "Stop:Arrival time"
    P = []
    for y in (2023, 2024, 2025):
        f = fetch(f"https://opendata.rijdendetreinen.nl/public/services/services-{y}-01.csv.gz", ".csv.gz")
        parts = pd.read_csv(f, usecols=[*cols, station, dep, arr], chunksize=200000, dtype=str)
        d = pd.concat([c[c[station] == "UT"] for c in parts], ignore_index=True)
        when = d[dep].fillna(d[arr])
        d["_t"], d["hour"] = pd.to_datetime(when, utc=True), pd.to_numeric(when.str[11:13])
        d["Service:Type"] = d["Service:Type"].str.replace("i.p.v.", "ipv", regex=False)
        P.append(tidy(d.sort_values("_t", kind="stable")[["_t", *cols, "hour"]], cols[-2:]))
    return P, ["_t"], "Service:Type"


# public safety and city services
@table("public safety", "Fire brigade incident records", "London Fire Brigade", "https://data.london.gov.uk/dataset/london-fire-brigade-incident-records-em8xy",
       "Open Government Licence 2.0", "https://www.nationalarchives.gov.uk/doc/open-government-licence/version/2/", same_season=True,
       note="Incidents from 1 January to 30 June 2009, 2013, 2017 by time of call.")  # fmt: skip
def london_fire_incidents():
    cols = ["HourOfCall", "IncidentGroup", "StopCodeDescription", "SpecialServiceType", "PropertyCategory", "PropertyType", "AddressQualifier",
            "Postcode_district", "IncGeo_BoroughName", "IncidentStationGround", "FirstPumpArriving_AttendanceTime", "SecondPumpArriving_AttendanceTime",
            "NumStationsWithPumpsAttending", "NumPumpsAttending", "PumpCount", "PumpMinutesRounded", "NumCalls"]  # fmt: skip
    f = fetch("https://data.london.gov.uk/download/em8xy/73728cf4-b70e-48e2-9b97-4e4341a2110d/LFB%20Incident%20data%20from%202009%20-%202017.csv", ".csv")
    q = []
    for c in pd.read_csv(f, usecols=["DateOfCall", "TimeOfCall", *cols], chunksize=50000, encoding="utf-8-sig", encoding_errors="replace", low_memory=False):
        c = c[c["DateOfCall"].str.contains("(?:Jan|Feb|Mar|Apr|May|Jun)-(?:20)?(?:09|13|17)$", na=False)]
        t = c["DateOfCall"].str.replace(r"-20(\d\d)$", r"-\1", regex=True) + " " + c["TimeOfCall"]
        q.append(c.assign(_t=pd.to_datetime(t, format="%d-%b-%y %H:%M:%S")))
    d = tidy(pd.concat(q, ignore_index=True).sort_values("_t", kind="stable")[["_t", *cols]])
    return [d[d["_t"].dt.year == y] for y in (2009, 2013, 2017)], ["_t"], "IncidentGroup"


@table("public safety", "Traffic accidents, main table", "National Police Agency (Japan)",
       "https://www.npa.go.jp/publications/statistics/koutsuu/opendata/index_opendata.html", "Public Data License 1.0",
       "https://www.npa.go.jp/rules/index.html", same_season=True,
       note="Injury accidents from 1 January 2019, 2021, 2024 by minute. All columns except the number of injured are class codes. Codes that the code "
            "book of 2024 splits (bicycles in the use of the vehicle, speed limits above 100 km/h) are put together as in 2019.")  # fmt: skip
def japan_npa_traffic_accidents():
    cols = ["事故内容", "負傷者数", "昼夜", "天候", "地形", "路面状態", "道路形状", "信号機", "車道幅員", "道路線形", "衝突地点", "中央分離帯施設等", "歩車道区分",
            "事故類型", "年齢（当事者A）", "年齢（当事者B）", "当事者種別（当事者A）", "当事者種別（当事者B）", "用途別（当事者A）", "速度規制（指定のみ）（当事者A）",
            "車両の衝突部位（当事者A）", "車両の損壊程度（当事者A）", "エアバッグの装備（当事者A）", "人身損傷程度（当事者A）", "人身損傷程度（当事者B）"]  # fmt: skip
    when = {f"発生日時\u3000\u3000{a}": b for a, b in zip("年月日時分", ("year", "month", "day", "hour", "minute"))}
    P = []
    for y in (2019, 2021, 2024):
        f = fetch(f"https://www.npa.go.jp/publications/statistics/koutsuu/opendata/{y}/honhyo_{y}.csv", ".csv")
        parts = pd.read_csv(f, usecols=[*when, *cols], dtype=str, encoding="cp932", chunksize=50000)
        d = pd.concat([c[(c[[*when][0]] == str(y)) & c[[*when][1]].isin(["01", "02", "03"])] for c in parts], ignore_index=True).rename(columns=when)
        d["_t"] = pd.to_datetime(d[["year", "month", "day", "hour", "minute"]].astype(int))
        d["hour"], d["負傷者数"] = d["hour"].astype(int), d["負傷者数"].astype(int)
        d = tidy(d.sort_values("_t", kind="stable")[["_t", *cols, "hour"]], [c for c in cols if c != "負傷者数"])
        d["用途別（当事者A）"] = d["用途別（当事者A）"].replace("c41", "c00")  # bicycle: a code of its own in 2024, "not applicable" before
        d["速度規制（指定のみ）（当事者A）"] = d["速度規制（指定のみ）（当事者A）"].replace(["c11", "c12"], "c09")  # up to and above 120 km/h
        ages = ["年齢（当事者A）", "年齢（当事者B）"]
        P.append(d.assign(**{c: d[c].where(d[c] != "c00") for c in ages}))  # 00 is "unknown" in the code book
    return P, ["_t"], "事故類型"


@table("public safety", "Traffic accidents in Madrid", "Ayuntamiento de Madrid (Spain)", "https://datos.madrid.es/dataset/300228-0-accidentes-trafico-detalle",
       "CC BY 4.0", "https://creativecommons.org/licenses/by/4.0/legalcode.es", same_season=True,
       note="Years 2011, 2014, 2018 by date and hour band. One row per person involved, without names (sex, age band, injury class).")  # fmt: skip
def madrid_traffic_accidents():
    P = []
    for n in (27, 20, 13):
        base = "https://datos.madrid.es/dataset/300228-0-accidentes-trafico-detalle/resource"
        f = fetch(f"{base}/300228-{n}-accidentes-trafico-detalle-csv/download/300228-{n}-accidentes-trafico-detalle-csv.csv", ".csv")
        d = pd.read_csv(f, sep=";", encoding="cp1252").rename(columns={"* Nº VICTIMAS": "Nº VICTIMAS *"})
        d["hour"] = d.pop("RANGO HORARIO").str.extract(r"DE (\d+):")[0].astype(int)
        d["_t"] = pd.to_datetime(d["FECHA"], format="%d/%m/%Y") + pd.to_timedelta(d["hour"], unit="h")
        P.append(tidy(d.sort_values("_t", kind="stable")))
    return P, ["_t", "FECHA", "LUGAR ACCIDENTE", "Nº", "Nº PARTE"], "LESIVIDAD"


@table("city services", "IRIS incidents, complaints and queries", "Ajuntament de Barcelona (Spain)",
       "https://opendata-ajuntament.barcelona.cat/data/en/dataset/iris", "CC BY 4.0", CC4, same_season=True,
       note="Requests closed from 1 January 2019, 2021, 2024 by day of closing, random order inside a day (the files sort the requests of a day by age). "
            "Derived: days from request to closing.")  # fmt: skip
def barcelona_iris_requests():
    base = "https://opendata-ajuntament.barcelona.cat/data/dataset/15b349cd-3d4d-4a62-9ad3-d67230029a23/resource/"
    files = ("135b0237-53c4-4235-89a5-43f6ac6c5f2e/download/2019_peticions_ciutadanes.csv", "a280585e-30d4-45dc-8324-8fd1d2ac193b/download",
             "3e988471-ee40-4431-9095-8081fdd651ff/download")  # fmt: skip
    cols = ["TIPUS", "AREA", "ELEMENT", "DETALL", "CODI_DISTRICTE", "CODI_BARRI", "TIPUS_VIA", "SUPORT", "CANALS_RESPOSTA"]
    P = []
    for f in files:
        dates = [f"{a}_DATA_{b}" for b in ("ALTA", "TANCAMENT") for a in ("ANY", "MES", "DIA")]
        d = pd.read_csv(fetch(base + f, ".csv", 14_000_000), usecols=[*cols, *dates], nrows=50000)
        day = lambda c: pd.to_datetime(d[c].set_axis(["year", "month", "day"], axis=1), errors="coerce")
        d["_t"] = day(dates[3:])
        d["days_open"] = (d["_t"] - day(dates[:3])).dt.days.where(lambda v: v >= 0)
        d = tidy(coarse(d[["_t", *cols, "days_open"]]), ["CODI_DISTRICTE", "CODI_BARRI"])
        for c in cols[1:4]:  # the same names are written with and without commas
            d[c] = d[c].str.replace(r"[\W_]+", " ", regex=True).str.strip()
        d["AREA"] = d["AREA"].replace({"INFORMACIO TRAMITS I ATENCIO AL CIUTADA": "INFORMACIO TRAMITS I ATENCIO CIUTADANA",
                                       "FEMINISMES DONES LGTBI": "FEMINISMES DONES I LGTBI"})  # fmt: skip
        d["TIPUS_VIA"] = d["TIPUS_VIA"].where(d["TIPUS_VIA"].str.contains(r"\w", na=False))
        P.append(d)
    return P, ["_t"], "TIPUS"
