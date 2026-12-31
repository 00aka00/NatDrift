"""Tables of federal agencies and of a few research and sports archives. Loaded by periods.py.

Periods: the same calendar stretch (or whole years) in three years. P2 lies midway between P1 and P3; when two choices are equally close, the earlier one.
Rows with the same time stamp are ordered by the publisher's record number.
A column with a single value in a whole period counts as not recorded there and is left out.
Lists of answers: renamed or split answers are merged when old and new ones correspond. A column whose list was rearranged so that the same record would
be coded differently is left out. Answers for something new (a programme, a rule) stay. Decided from the dates of first and last use at the source."""

import subprocess
import zipfile
from unittest import mock

from periods import fetch, np, pd, socrata, table

US = "US federal government work"
DOT = "https://data.transportation.gov/resource"


def fetch_with(swap, url, suffix="", **k):
    """periods.fetch with some arguments of curl replaced: one server refuses a browser's User-Agent, one file is needed from its middle."""
    run = subprocess.run
    with mock.patch.object(subprocess, "run", lambda cmd, **kw: run([swap.get(c, c) for c in cmd], **kw)):
        return fetch(url, suffix, **k)


def category(s, missing=()):
    """Text in one spelling: trimmed, upper case, codes without leading zeros or a trailing .0. The mark in front keeps codes from being read as numbers."""
    t = s.astype(str).str.strip().str.upper().str.replace(r"^0+(?=\w)|\.0$", "", regex=True)
    return ("=" + t).where(s.notna() & ~t.isin(["", *missing]))


def number(s, missing=()):
    s = s.where(~s.astype(str).str.strip().isin(["", *map(str, missing)]))
    v = pd.to_numeric(s, errors="coerce")
    if (v.notna() | s.isna()).mean() < 0.99:
        raise ValueError(f"{s.name} is not a number: {s[v.isna() & s.notna()].unique()[:5]}")
    return v.astype(float)


def shape(d, cats, nums=(), missing=(), **derived):
    """The columns of a table: categories, numbers and derived columns."""
    return pd.DataFrame({c: category(d[c], missing) for c in cats} | {c: number(d[c], missing) for c in nums} | derived)


def recode(s, names):
    """Other names for some values, compared in upper case; None means missing."""
    t = s.astype(str).str.strip().str.upper().str.replace(r"\.0$", "", regex=True).where(s.notna())  # codes may have been read as 3.0
    return t.map(names).where(t.isin(list(names)), t)


def clock(s):
    """Hour of day of texts such as '9:05 pm', '9:05 P.M.' or '21:05'."""
    q = s.astype(str).str.lower().str.replace(".", "", regex=False).str.extract(r"^\s*(\d{1,2}):\d\d(?::\d\d)?\s*([ap]m)?")
    h = pd.to_numeric(q[0], errors="coerce")
    return h.where(q[1].isna(), h % 12 + 12 * (q[1] == "pm")).where(h < 24)


def days(a, b):
    return (b - a).dt.total_seconds() / 86400


def between(d, col, spans):
    """One frame per span [first day, day after the last)."""
    return [d[(d[col] >= a) & (d[col] < b)] for a, b in spans]


# business and finance
@table("business and finance", "Consumer Complaint Database", "US Consumer Financial Protection Bureau",
       "https://www.consumerfinance.gov/data-research/consumer-complaints/",
       "CC0", "https://www.consumerfinance.gov/data-research/consumer-complaints/search/api/v1/?size=0&no_aggs=true", same_season=True,
       note="January to March of 2016, 2017 and 2019. Products are merged to the groups that exist before and after the renaming of April 2017, as is the "
       "answer 'Closed', which was given up at that time.")  # fmt: skip
def cfpb_complaints():
    api = "https://www.consumerfinance.gov/data-research/consumer-complaints/search/api/v1/?format=csv&no_aggs=true&sort=created_date_asc"
    merged = {  # the agency renamed its products in April 2017; sub-products and issues have no one-to-one mapping and are not used
        "Credit reporting, credit repair services, or other personal consumer reports": "Credit reporting",
        "Prepaid card": "Credit card", "Credit card or prepaid card": "Credit card",
        "Checking or savings account": "Bank account or service",
        "Payday loan": "Consumer Loan", "Vehicle loan or lease": "Consumer Loan", "Payday loan, title loan, or personal loan": "Consumer Loan",
        "Virtual currency": "Money transfers", "Other financial service": "Money transfers",
            "Money transfer, virtual currency, or money service": "Money transfers",
    }  # fmt: skip
    silent = "Company has responded to the consumer and the CFPB and chooses not to provide a public response"  # two wordings of the same answer
    cats = ["Product", "Company public response", "State", "Tags", "Submitted via", "Company response to consumer", "Timely response?"]

    def q(y):
        urls = [f"{api}&date_received_min={y}-0{m}-01&date_received_max={y}-0{m + 1}-01" for m in (1, 2, 3)]
        use = [*cats, "Date received", "Date sent to company", "Complaint ID"]
        d = pd.concat([pd.read_csv(fetch_with({"Mozilla/5.0": "curl/8"}, u, ".csv"), usecols=use) for u in urls]).drop_duplicates("Complaint ID")
        d["t"], sent = [pd.to_datetime(d[c], utc=True).dt.tz_localize(None) for c in ("Date received", "Date sent to company")]
        d = d.assign(hour=d.t.dt.hour, days_to_company=days(d.t, sent), Product=d.Product.replace(merged), Tags=d.Tags.fillna("no tag"))
        d["Company public response"] = d["Company public response"].replace({silent: "Company chooses not to provide a public response"})
        d["Company response to consumer"] = d["Company response to consumer"].replace(["Closed", "Closed with explanation"], "Closed without relief")
        d = d[(d.t >= f"{y}-01-01") & (d.t < f"{y}-04-01")].sort_values(["t", "Complaint ID"])
        return shape(d, cats, ["hour", "days_to_company"], _time=d.t)

    return [q(2016), q(2017), q(2019)], ["_time"], "Timely response?"


@table("business and finance", "CGB - Consumer Complaints Data", "US Federal Communications Commission", "https://opendata.fcc.gov/d/3xyp-aqkj",
       "Public Domain U.S. Government", "https://opendata.fcc.gov/api/views/metadata/v1/3xyp-aqkj", same_season=True,
       note="January and February of 2015, 2016 and 2018. Issue dates after the complaint or more than ten years before it count as missing. The type of "
       "call is left out because its answers changed in October 2016.")  # fmt: skip
def fcc_complaints():
    merged = {  # the form was changed on 22 October 2016
        "Telemarketing (including do not call and spoofing)": "Unwanted Calls", "Robocalls": "Unwanted Calls",
        "Rural Call Completion": "Availability (including rural call completion)",
    }  # fmt: skip

    def q(y):
        c = "id,ticket_created,date_created,issue_date,issue_time,issue_type,method,issue,state"
        d = socrata("https://opendata.fcc.gov/resource/3xyp-aqkj", c, f"date_created >= '{y}-01-01' AND date_created < '{y}-03-01'", "ticket_created,id")
        t = pd.to_datetime(d.ticket_created, utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None)  # date_created lacks the time in some rows
        waited = days(pd.to_datetime(d.issue_date, errors="coerce"), t.dt.normalize())
        return shape(d.assign(issue=d.issue.replace(merged)), ["issue_type", "method", "issue", "state"], hour_created=t.dt.hour,
                     hour_of_issue=clock(d.issue_time), days_to_complaint=waited.where(waited.between(0, 3650)), _time=t)  # fmt: skip

    return [q(2015), q(2016), q(2018)], ["_time"], "issue_type"


@table("business and finance", "BankFind Suite: quarterly bank financials", "US Federal Deposit Insurance Corporation", "https://api.fdic.gov/banks/docs/",
       "US public domain (entry of the data on data.gov)", "https://catalog.data.gov/dataset/institution-financial-and-regulatory-data", same_season=True,
       note="All banks at the four quarter ends of 2005, 2014 and 2023, in random order within a quarter, one unbroken piece per quarter. "
       "Year-to-date sums are left out.")  # fmt: skip
def fdic_bank_financials():
    cats, nums = ["BKCLASS", "SPECGRP", "STNAME"], "ASSET DEP EQ ROA ROE NIMY EEFFR LNLSNET SC LNATRES NCLNLSR RBC1AAJ LNRE LNCI LNCON LNAG OFFDOM".split()

    def q(y):
        url = f"https://api.fdic.gov/banks/financials?fields=CERT,REPDTE,{','.join(cats + nums)}&sort_by=CERT&sort_order=ASC&limit=10000&offset=0&format=csv"
        d = pd.concat([pd.read_csv(fetch(f"{url}&filters=REPDTE%3A{y}{e}", ".csv")) for e in ("0331", "0630", "0930", "1231")], ignore_index=True)
        d = d.iloc[np.lexsort((np.random.default_rng(0).permutation(len(d)), d.REPDTE.values))]
        return shape(d, cats, nums, _seg=pd.factorize(d.REPDTE)[0], _time=pd.to_datetime(d.REPDTE.astype(str)))

    return [q(2005), q(2014), q(2023)], ["_time"], "SPECGRP"


@table("business and finance", "7(a) loan approvals (FOIA files as of 2026-09-30)", "US Small Business Administration",
       "https://data.sba.gov/dataset/7a-504-foia",
       "U.S. Government Works", "https://data.sba.gov/dataset/7a-504-foia", same_season=True,
       note="Approvals from 1 October to 30 June, beginning in 2009, 2014 and 2019. Industry codes are cut to the sector, which the NAICS revisions left "
       "unchanged. The age of the business is left out because its answers were replaced in 2018.")  # fmt: skip
def sba_7a_loans():
    base = "https://data.sba.gov/sites/default/files/uploaded_resources/FOIA_7a_FY{}_asof_260930.csv"
    cats = ["ProcessingMethod", "FixedorVariableInterestInd", "sector", "ProjectState", "SBADistrictOffice", "BusinessType", "RevolverStatus", "CollateralInd",
        "BankState"]  # fmt: skip
    nums = ["GrossApproval", "SBAGuaranteedApproval", "InitialInterestRate", "TermInMonths", "JobsSupported"]
    joined = {"32": "31", "33": "31", "45": "44", "49": "48"}  # manufacturing, retail and transport have several two-digit codes

    def q(years, first, last, y):
        path = fetch_with({"0-0": f"{first}-{last}"}, base.format(years), f".{y}.csv", first_bytes=1)
        text = open(path, "rb").read().split(b"\n")
        names = pd.read_csv(fetch(base.format(years), ".head.csv", first_bytes=1500), nrows=0).columns
        open(path, "wb").write(b"\n".join(text[1:-1]))  # the first and the last line may be incomplete
        d = pd.read_csv(path, header=None, names=names, usecols=[*(set(cats) - {"sector"}), *nums, "NaicsCode", "ApprovalDate"], dtype=str)
        d["t"] = pd.to_datetime(d.ApprovalDate)
        if not (d.t.is_monotonic_increasing and d.t.iloc[-1] >= pd.Timestamp(y + 1, 7, 1) and (first == 0 or d.t.iloc[0] < pd.Timestamp(y, 10, 1))):
            raise ValueError("the byte range does not cover the period")
        d = d[(d.t >= f"{y}-10-01") & (d.t < f"{y + 1}-07-01")]
        return shape(d.assign(sector=d.NaicsCode.str[:2].replace(joined)), cats, nums, _time=d.t)

    return [q("2010_FY2019", 0, 27999999, 2009), q("2010_FY2019", 111000000, 142999999, 2014), q("2020_Present", 0, 27999999,
        2019)], ["_time"], "FixedorVariableInterestInd"


@table("business and finance", "Independent expenditures, bulk files by election cycle", "US Federal Election Commission",
       "https://www.fec.gov/campaign-finance-data/independent-expenditures-file-description/", US,
       "https://www.fec.gov/campaign-finance-data/independent-expenditures-file-description/", same_season=True,
       note="Filings received from 1 January to 8 September of the election years 2012, 2016 and 2022. Amended filings repeat an expenditure.")  # fmt: skip
def fec_independent_expenditures():
    cats = ["ele_type", "can_office_state", "can_office_dis", "can_office", "cand_pty_aff", "sup_opp", "amndt_ind"]

    def q(y):
        path = fetch(f"https://www.fec.gov/files/bulk-downloads/{y}/independent_expenditure_{y}.csv", ".csv")
        d = pd.read_csv(path, usecols=[*cats, "exp_amo", "exp_date", "receipt_dat"], dtype=str, encoding="latin1")
        d["t"], spent = [pd.to_datetime(d[c], format="%d-%b-%y", errors="coerce") for c in ("receipt_dat", "exp_date")]
        d["days_to_filing"] = days(spent, d.t)
        d["amndt_ind"] = d.amndt_ind.str.strip().str[:1]  # N or A; the number of the amendment (A1, A2, ...) was not always given
        none = dict(can_office_state=["0", "00", "US"], cand_pty_aff=["UNKNOWN"], sup_opp=["0"])  # presidential candidates have no state
        d = d.assign(**{c: recode(d[c], dict.fromkeys(v)) for c, v in none.items()})
        d = d[(d.t >= f"{y}-01-01") & (d.t < f"{y}-09-09")].sort_values("t", kind="stable")
        return shape(d, cats, ["exp_amo", "days_to_filing"], _time=d.t)

    return [q(2012), q(2016), q(2022)], ["_time"], "sup_opp"


# transport
@table("transport", "Rail Equipment Accident/Incident Data (Form 54)", "US Federal Railroad Administration",
       "https://data.transportation.gov/Railroads/Rail-Equipment-Accident-Incident-Data/85tf-25kj",
       "Public Domain U.S. Government", "https://data.transportation.gov/api/views/metadata/v1/85tf-25kj", same_season=True,
       note="Seven whole years each: 1997-2003, 2004-2010 and 2012-2018. Several codes exist only since the form of 1997. Causes are cut to their "
       "group (two characters), because single causes were added in 2003 and 2011.")  # fmt: skip
def fra_rail_accidents():
    cats = (
        "accident_type_code visibility_code weather_condition_code track_type_code trackclass train_direction_code equipment_type_code equipmentattended "
        "recordedestimatedspeed accidentcausecode jointcd reporting_railroad_class"
    ).split()
    nums = (
        "hazmatcars temperature trackdensity trainspeed grosstonnage headendlocomotives loadedfreightcars emptyfreightcars derailedloadedfreightcars "
        "equipmentdamagecost trackdamagecost totaldamagecost totalpersonsinjured"
    ).split()

    recodes = {  # codes added in 2003 and 2011 are merged with the older ones; entries without a meaning in the code list count as missing
        "equipment_type_code": {**dict.fromkeys("3BCDE", "2"), "A": "9", "O": None},  # trains that carry passengers; maintenance equipment
        "train_direction_code": {"0": None, "X": None}, "equipmentattended": {"0": None, "7": None},
        "recordedestimatedspeed": dict.fromkeys("ADFSTX"), "reporting_railroad_class": {"UNASSIGNED": "NOT ASSIGNED"},
    }  # fmt: skip

    def q(a, b):
        d = socrata(f"{DOT}/85tf-25kj", ",".join(["date,time,incidentkey", *cats, *nums]), f"date >= '{a}-01-01' AND date < '{b}-01-01'", "date,incidentkey")
        d["trackdensity"] = d.trackdensity.astype(str).str.extract(r"(\d*\.?\d+)")[0]  # typed by hand, for example "18 ."
        d = d.assign(**{c: recode(d[c], names) for c, names in recodes.items()}, accidentcausecode=d.accidentcausecode.str.strip().str[:2])
        d["hour"], minute = clock(d.time), pd.to_numeric(d.time.astype(str).str.extract(r":(\d\d)")[0])
        d["t"] = pd.to_datetime(d.date) + pd.to_timedelta((d.hour * 60 + minute).fillna(0), unit="min")
        d = d.sort_values(["t", "incidentkey"])
        return shape(d, cats, [*nums, "hour"], _time=d.t)

    return [q(1997, 2004), q(2004, 2011), q(2012, 2019)], ["_time"], "accident_type_code"


@table("transport", "Major Safety and Security Events (National Transit Database)", "US Federal Transit Administration",
       "https://data.transportation.gov/d/9ivb-8ae9",
       "Public Domain U.S. Government", "https://data.transportation.gov/api/views/metadata/v1/9ivb-8ae9", same_season=True,
       note="Three whole years each: 2014-2016, 2018-2020 and 2022-2024. Since 2023 more assaults on transit workers must be reported. Weather, lighting, "
       "location type and vehicle type left out: answers rearranged in 2019, 2020 and 2022, towed because it starts in 2015.")  # fmt: skip
def fta_transit_events():
    cats = (
        "rail_bus_ferry mode_name type_of_service event_type event_category safety_security collision_with evacuation road_configuration path_condition "
        "vehicle_action fuel_type"
    ).split()
    nums = "property_damage total_injuries total_fatalities number_of_transit_vehicles number_of_vehicles_involved vehicle_speed".split()

    renamed = [  # column, old and new pattern: answers that were split or renamed in 2016, 2017, 2020 and 2021 are merged again
        ("event_type", ".*assault.*", "Assault"), ("event_type", ".*homicide.*", "Homicide"),
        ("collision_with", "rail transit vehicle.*", "Rail vehicle"), ("collision_with", "non transit motor vehicle.*", "Motor vehicle"),
        ("collision_with", "non-rail transit vehicle.*", "Non-rail transit vehicle"),
        ("road_configuration", "(intersection|grade crossing).*", "Intersection or grade crossing"),
        ("vehicle_action", "making a (left|right) turn", "Making a turn"), ("fuel_type", "bio-diesel", "Diesel"),
    ]  # fmt: skip

    def q(a, b):
        c = ",".join(["incident_date,incident_time,incident_number", *cats, *nums])
        d = socrata(f"{DOT}/9ivb-8ae9", c, f"incident_date >= '{a}-01-01' AND incident_date < '{b}-01-01'", "incident_date,incident_number")
        for c in ("collision_with", "road_configuration", "path_condition"):  # the first answer where one was given for each vehicle
            d[c] = d[c].str.split(", ").str[0]
        for c, old, new in renamed:
            d[c] = d[c].str.replace("^" + old if ".*" in old else old, new, case=False, regex=True)
        d["property_damage"] = d.property_damage.fillna(0)  # a blank was stored as 0 until 2016
        time = pd.to_datetime(d.incident_date.str[:10] + " " + d.incident_time.fillna("12:00:00 AM"), format="%Y-%m-%d %I:%M:%S %p", errors="coerce")
        d = d.assign(hour=clock(d.incident_time), t=time.fillna(pd.to_datetime(d.incident_date))).sort_values(["t", "incident_number"])
        return shape(d, cats, [*nums, "hour"], [",", "NOT SPECIFIED"], _time=d.t)

    return [q(2014, 2017), q(2018, 2021), q(2022, 2025)], ["_time"], "safety_security"


# health and science
@table("health and science", "Releasable 510(k) premarket notification database", "US Food and Drug Administration",
       "https://www.fda.gov/medical-devices/510k-clearances/downloadable-510k-files", "CC0 1.0 (same records on openFDA)", "https://open.fda.gov/license/",
       same_season=True,
       note="Clearances of medical devices by decision date, six whole years each: 1999-2004, 2007-2012 and 2015-2020.")  # fmt: skip
def fda_510k():
    cats = ["STATE", "COUNTRY_CODE", "DECISION", "REVIEWADVISECOMM", "PRODUCTCODE", "STATEORSUMM", "CLASSADVISECOMM", "TYPE", "THIRDPARTY"]
    z = zipfile.ZipFile(fetch("https://www.accessdata.fda.gov/premarket/ftparea/pmn96cur.zip", ".zip"))
    use = [*cats, "KNUMBER", "DATERECEIVED", "DECISIONDATE"]
    d = pd.read_csv(z.open(z.namelist()[0]), sep="|", quoting=3, encoding="latin1", usecols=use, dtype=str, keep_default_na=False)
    z.close()
    d["t"], got = [pd.to_datetime(d[c], format="%m/%d/%Y", errors="coerce") for c in ("DECISIONDATE", "DATERECEIVED")]
    d["review_days"] = days(got, d.t)
    P = between(d.sort_values(["t", "KNUMBER"]), "t", [("1999", "2005"), ("2007", "2013"), ("2015", "2021")])
    return [shape(p, cats, ["review_days"], _time=p.t) for p in P], ["_time"], "REVIEWADVISECOMM"


@table("health and science", "Kp, ap, Ap and F10.7 daily file since 1932", "GFZ Helmholtz Centre for Geosciences", "https://kp.gfz.de/en/data",
       "CC BY 4.0", "https://kp.gfz.de/app/files/Kp_ap_Ap_SN_F107_since_1932.txt", same_season=True,
       note="One row per day, 26 whole years each: 1948-1973, 1974-1999 and 2000-2025 (the solar flux starts in 1947). The sunspot number (CC BY-NC) is left "
       "out.")  # fmt: skip
def gfz_kp_daily():
    kp, ap = [f"Kp{i}" for i in range(1, 9)], [f"ap{i}" for i in range(1, 9)]
    names = ["Y", "M", "D", "days", "days_m", "Bsr", "dB", *kp, *ap, "Ap", "SN", "F10.7obs", "F10.7adj", "flag"]
    d = pd.read_csv(fetch("https://kp.gfz.de/app/files/Kp_ap_Ap_SN_F107_since_1932.txt", ".txt"), sep=r"\s+", comment="#", header=None, names=names)
    d["t"] = pd.to_datetime(dict(year=d.Y, month=d.M, day=d.D))
    nums = [*kp, "Ap", "F10.7obs", "F10.7adj"]  # ap1 to ap8 are Kp1 to Kp8 on another scale
    d[nums] = d[nums].where(d[nums] >= 0)  # negative values mean missing
    return [shape(p, [], nums, _time=p.t) for p in between(d, "t", [("1948", "1974"), ("1974", "2000"), ("2000", "2026")])], ["_time"], None


@table("health and science", "GeoNet earthquake catalogue", "GeoNet / Earth Sciences New Zealand", "https://quakesearch.geonet.org.nz/",
       "CC BY 3.0 NZ", "https://www.geonet.org.nz/policy", same_season=True, 
       note="Two whole years each: 2013-2014, 2017-2018 and 2022-2023. The magnitude type is left out because its coding changed.")  # fmt: skip
def geonet_quakes():
    cats = ["eventtype", "depthtype", "evaluationmethod", "evaluationstatus", "evaluationmode", "earthmodel"]
    nums = "magnitude depth usedphasecount usedstationcount magnitudestationcount minimumdistance azimuthalgap originerror magnitudeuncertainty".split()

    def q(*dates):  # the service wants large requests in parts and names the dates
        urls = [f"https://quakesearch.geonet.org.nz/csv?startdate={a}T0:00:00&enddate={b}T0:00:00" for a, b in zip(dates, dates[1:])]
        d = pd.concat([pd.read_csv(fetch(u, ".csv"), skipinitialspace=True).rename(columns=str.strip) for u in urls]).drop_duplicates("publicid")
        d["t"] = pd.to_datetime(d.origintime, utc=True, format="ISO8601").dt.tz_localize(None)
        d = d.sort_values(["t", "publicid"]).replace(dict(earthmodel={"iaspei91": "iasp91"}))  # two names of one model
        for c in ("originerror", "magnitudeuncertainty"):  # zero means that none was computed
            d[c] = d[c].where(d[c] != 0)
        located = d.azimuthalgap != 0  # a few events were taken over without a location of their own: counts and distances are 0
        for c in ("usedphasecount", "usedstationcount", "minimumdistance", "azimuthalgap"):
            d[c] = d[c].where(located)
        return shape(d, cats, nums, _time=d.t)

    return [q("2013-01-01", "2013-02-01", "2014-01-01", "2015-01-01"), q("2017-01-01", "2017-03-01", "2018-01-01", "2019-01-01"),
            q("2022-01-01", "2023-01-01", "2024-01-01")], ["_time"], "evaluationmode"  # fmt: skip


# public safety
@table("public safety", "Accident Injuries data set (Part 50 reports)", "US Mine Safety and Health Administration",
       "https://arlweb.msha.gov/OpenGovernmentData/OGIMSHA.asp",
       "US public domain (Department of Labor)", "https://www.dol.gov/general/aboutdol/copyright", same_season=True,
       note="Accidents and injuries at mines, three whole years each: 2000-2002, 2009-2011 and 2018-2020. The occupation is left out because its list of "
       "codes was extended in 2003 and 2014.")  # fmt: skip
def msha_accidents():
    cats = (
        "SUBUNIT_CD DEGREE_INJURY_CD FIPS_STATE_CD UG_LOCATION_CD UG_MINING_METHOD_CD MINING_EQUIP_CD CLASSIFICATION_CD ACCIDENT_TYPE_CD "
        "ACTIVITY_CD INJURY_SOURCE_CD NATURE_INJURY_CD INJ_BODY_PART_CD TRANS_TERM COAL_METAL_IND"
    ).split()
    nums = "SHIFT_BEGIN_TIME NO_INJURIES TOT_EXPER MINE_EXPER JOB_EXPER SCHEDULE_CHARGE DAYS_RESTRICT DAYS_LOST".split()
    spans = [("2000", "2003"), ("2009", "2012"), ("2018", "2021")]
    z = zipfile.ZipFile(fetch("https://arlweb.msha.gov/OpenGovernmentData/DataSets/Accidents.zip", ".zip"))
    keep, use = [], [*cats, *nums, "ACCIDENT_DT", "ACCIDENT_TIME", "DOCUMENT_NO"]
    for d in pd.read_csv(z.open("Accidents.txt"), sep="|", encoding="latin1", usecols=use, dtype=str, chunksize=20000):
        d["t"] = pd.to_datetime(d.ACCIDENT_DT, format="%m/%d/%Y", errors="coerce")
        keep.append(pd.concat(between(d, "t", spans)))
    z.close()
    d = pd.concat(keep)
    d["UG_LOCATION_CD"] = d.UG_LOCATION_CD.where(~d.UG_LOCATION_CD.isin(["98", "99"]))  # other, not marked: no longer in use since 2012
    time, d["SHIFT_BEGIN_TIME"] = [(x // 100 % 24 + x % 100 / 60).where(x <= 2400) for x in (  # hours; 2400 is midnight, 9990 to 9999 mean unknown
        number(d[c], ["?"]) for c in ("ACCIDENT_TIME", "SHIFT_BEGIN_TIME"))]  # fmt: skip
    d["hour"], d["order"] = time // 1, d.t + pd.to_timedelta(time.fillna(0), unit="h")
    P = between(d.sort_values(["order", "DOCUMENT_NO"]), "t", spans)
    return [shape(p, cats, [*nums, "hour"], ["?"], _time=p.t) for p in P], ["_time"], "DEGREE_INJURY_CD"


@table("public safety", "National Response Center incident reports", "US Coast Guard, National Response Center", "https://nrc.uscg.mil/", US,
       "https://nrc.uscg.mil/",
       same_season=True, note="Calendar years 2010, 2014 and 2019. Initial, unverified reports of oil and chemical spills. Wind speed in mph.")  # fmt: skip
def uscg_nrc_incidents():
    import openpyxl

    cats = (
        "RESPONSIBLE_ORG_TYPE RESPONSIBLE_STATE SOURCE TYPE_OF_INCIDENT INCIDENT_CAUSE INCIDENT_DTG LOCATION_STATE POTENTIAL_FLAG FIRE_INVOLVED "
        "FIRE_EXTINGUISHED ANY_EVACUATIONS ANY_INJURIES ANY_FATALITIES ANY_DAMAGES ROAD_CLOSED MAJOR_ARTERY TRACK_CLOSED RELEASE_SECURED "
        "WEATHER_CONDITIONS OFFSHORE"
    ).split()
    nums = "NUMBER_INJURED NUMBER_FATALITIES DAMAGE_AMOUNT AIR_TEMPERATURE WIND_SPEED".split()

    sky = dict(CL="CLEAR", CLEA="CLEAR", OVER="OVERCAST", PA="PARTLY CLOUDY", SNOW="SNOWY") | dict.fromkeys(["UN", "UNK", "UKNOWN", "UNKNON", "UNNKOWN"],
        "UNKNOWN")
    sky |= dict.fromkeys(["N/A", "NOT REPORTED", "NONE REPORTED"])

    def q(y):
        book, d = openpyxl.load_workbook(fetch(f"https://nrc.uscg.mil/FOIAFiles/CY{y % 100}.xlsx", ".xlsx"), read_only=True), None
        for sheet in ("CALLS", "INCIDENT_COMMONS", "INCIDENT_DETAILS"):
            rows = book[sheet].iter_rows(values_only=True)
            head = next(rows)
            at = [i for i, c in enumerate(head) if c in ("SEQNOS", "DATE_TIME_RECEIVED", "INCIDENT_DATE_TIME", "WIND_SPEED_UNIT", *cats,
                *nums) and (c == "SEQNOS" or d is None or c not in d)]
            s = pd.DataFrame([[r[i] if i < len(r) else None for i in at] for r in rows], columns=[head[i] for i in at], dtype=object)
            s = s[s.SEQNOS.notna()].drop_duplicates("SEQNOS")
            d = s if d is None else d.merge(s, on="SEQNOS", how="left")
        book.close()
        got = pd.to_numeric(d.DATE_TIME_RECEIVED, errors="coerce")  # Excel day numbers or dates
        d["t"] = pd.to_datetime(got, unit="D", origin="1899-12-30").dt.round("s") if got.notna().mean() > 0.5 else pd.to_datetime(d.DATE_TIME_RECEIVED,
            errors="coerce")
        d["hour"], d["days_to_report"] = d.t.dt.hour, days(pd.to_datetime(d.INCIDENT_DATE_TIME.astype(str), format="mixed", errors="coerce"), d.t)
        d["days_to_report"] = d.days_to_report.where(d.days_to_report.between(-366, 3650))  # planned releases lie ahead, other dates are typing errors
        d["WEATHER_CONDITIONS"], d["RESPONSIBLE_ORG_TYPE"] = recode(d.WEATHER_CONDITIONS, sky), recode(d.RESPONSIBLE_ORG_TYPE, {"N/A": None})
        d["WIND_SPEED"] = number(d.WIND_SPEED) * np.where(d.WIND_SPEED_UNIT.astype(str).str.strip() == "KNTS", 1.15078, 1)
        d = d[(d.t >= f"{y}-01-01") & (d.t < f"{y + 1}-01-01")].sort_values(["t", "SEQNOS"])
        return shape(d, cats, [*nums, "hour", "days_to_report"], _time=d.t)

    return [q(2010), q(2014), q(2019)], ["_time"], "TYPE_OF_INCIDENT"


@table("public safety", "UCDP Georeferenced Event Dataset (GED) 25.1", "Uppsala Conflict Data Program, Uppsala University", "https://ucdp.uu.se/downloads/",
       "CC BY 4.0", "https://ucdp.uu.se/downloads/", same_season=True,
       note="Events of organised violence by their first day, five whole years each: 1995-1999, 2005-2009 and 2015-2019.")  # fmt: skip
def ucdp_ged_events():
    cats, nums = ["type_of_violence", "where_prec", "event_clarity", "date_prec", "region",
        "country"], "number_of_sources deaths_a deaths_b deaths_civilians deaths_unknown best high low".split()  # fmt: skip
    spans = [("1995", "2000"), ("2005", "2010"), ("2015", "2020")]
    z = zipfile.ZipFile(fetch("https://ucdp.uu.se/downloads/ged/ged251-csv.zip", ".zip"))
    keep, name = [], next(n for n in z.namelist() if n.lower().endswith(".csv"))
    for d in pd.read_csv(z.open(name), usecols=[*cats, *nums, "id", "date_start"], chunksize=20000):
        d["t"] = pd.to_datetime(d.date_start)
        keep.append(pd.concat(between(d, "t", spans)))
    z.close()
    P = between(pd.concat(keep).sort_values(["t", "id"]), "t", spans)
    return [shape(p, cats, nums, [-1], _time=p.t) for p in P], ["_time"], "type_of_violence"


# sport and other
@table("sport and other", "Major League Baseball game logs", "Retrosheet", "https://www.retrosheet.org/gamelogs/index.html",
       "Free for any use with the Retrosheet notice", "https://www.retrosheet.org/notice.txt", same_season=True,
       note="Seasons 1990-1999, 2000-2009 and 2010-2019. The information used here was obtained free of charge from and is copyrighted by Retrosheet. "
       "Interested parties may contact Retrosheet at www.retrosheet.org.")  # fmt: skip
def retrosheet_gamelogs():
    side = {0: "at_bats", 1: "hits", 2: "doubles", 4: "home_runs", 9: "walks", 11: "strikeouts", 16: "left_on_base", 17: "pitchers_used"}
    f = {1: "date", 5: "visitor_league", 8: "home_league", 10: "visitor_score", 11: "home_score", 12: "length_outs", 13: "day_night", 18: "attendance",
        19: "minutes",
         34: "v_stolen_bases", **{22 + k: f"v_{n}" for k, n in side.items()}, **{50 + k: f"h_{n}" for k, n in side.items()}}  # fmt: skip
    cats = ["visitor_league", "home_league", "day_night"]

    def q(decade):
        z, seasons = zipfile.ZipFile(fetch(f"https://www.retrosheet.org/gamelogs/gl{decade}.zip", ".zip")), []
        for i, m in enumerate(sorted(z.namelist())):
            s = pd.read_csv(z.open(m), header=None, usecols=[k - 1 for k in f], encoding="latin1").rename(columns={k - 1: n for k, n in f.items()})
            seasons.append(s.assign(_seg=i))
        z.close()
        d = pd.concat(seasons).sort_values("date", kind="stable")
        d = d.assign(home_win=np.where(d.home_score > d.visitor_score, "yes", "no"), attendance=d.attendance.where(d.attendance != 0))  # 0: not known
        return shape(d, [*cats, "home_win"], [n for n in f.values() if n not in ("date", *cats)], _seg=d._seg, _time=pd.to_datetime(d.date.astype(str)))

    return [q("1990_99"), q("2000_09"), q("2010_19")], ["_time"], "home_win"


@table("sport and other", "Indian Premier League ball-by-ball data", "Cricsheet", "https://cricsheet.org/downloads/", "ODC-By 1.0",
       "https://cricsheet.org/licensing/",
       same_season=True, note="One row per ball. Seasons 2008-2010, 2015-2017 and 2022-2024. Players, teams and venues are left out.")  # fmt: skip
def cricsheet_ipl_balls():
    nums = ["runs_off_bat", "extras", "wides", "noballs", "byes", "legbyes"]
    z = zipfile.ZipFile(fetch("https://cricsheet.org/downloads/ipl_csv2.zip", ".zip"))
    d = pd.read_csv(z.open("all_matches.csv"), usecols=["match_id", "start_date", "innings", "ball", "wicket_type", *nums], dtype=dict(ball=str))
    z.close()
    d["t"] = pd.to_datetime(d.start_date)
    d["over"], d["delivery"] = [d.ball.str.split(".").str[i] for i in (0, 1)]  # 3.10 is the tenth delivery of over 3
    d[nums], d["wicket_type"] = d[nums].fillna(0), d.wicket_type.fillna("none")  # a blank means that there was none
    d["_seg"] = d.t.dt.year
    P = between(d.sort_values(["t", "match_id"], kind="stable"), "t", [("2008", "2011"), ("2015", "2018"), ("2022", "2025")])
    return [shape(p, ["wicket_type"], ["innings", "over", "delivery", *nums], _seg=p._seg, _time=p.t) for p in P], ["_time"], "wicket_type"
