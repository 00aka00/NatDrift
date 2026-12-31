"""Tables of cities, counties and states (area "city"): records of public offices, one row per event, in time order.

Periods   The same calendar stretch in three different years. P2 is the year nearest to the midpoint; of two equally
          near years the earlier one is taken, unless it has fewer than 17,000 rows and the other one does not. A stretch is shortened (or lengthened)
          so that few or no rows lie beyond the 48,000 at which periods.py cuts.
Columns   Text is trimmed and upper-cased. A column whose codes were renamed is mapped when every old code has one new code, otherwise it is dropped.
          Numbers that only name a class (zip code, district, tract) are kept as text. Of two columns that say the same, one is kept.
Order     By time stamp. Where the portal only gives the day, the order within a day is that of the record number."""

import json
import time

import numpy as np
from periods import fetch, pd, table

NYS, KCMO, NOLA, BUF, CT, DE, NJ, CO, SOM, FUL, GNV, CIN = (
    "https://data.ny.gov/resource/3x8r-34rs",
    "https://data.kcmo.org/resource/7at3-sxhp",
    "https://data.nola.gov/resource/",
    "https://data.buffalony.gov/resource/yvvn-sykd",
    "https://data.ct.gov/resource/5mzw-sjtu",
    "https://data.delaware.gov/resource/2655-qn8j",
    "https://data.nj.gov/resource/w9se-dmra",
    "https://data.colorado.gov/resource/",
    "https://data.somervillema.gov/resource/4pyi-uqq6",
    "https://data.fultoncountyga.gov/resource/wjbk-qutn",
    "https://data.cityofgainesville.org/resource/iecn-3sxx",
    "https://data.cincinnati-oh.gov/resource/2a8x-bxjm",
)


# helpers
def coarse(p, date):
    """Random order (fixed seed) of the rows that share a date."""
    r = np.random.default_rng(0).permutation(len(p))
    return p.iloc[np.lexsort((r, pd.to_datetime(p[date]).values))].reset_index(drop=True)


def load(url, parse, tries=5):
    """Download and parse one answer; ask again after a dropped connection or an error page."""
    for i in range(tries):
        n = len(fetch.log)
        try:
            return parse(fetch(url, f".{i}"))
        except Exception:
            del fetch.log[n:]
            if i == tries - 1:
                raise
            time.sleep(10)


def span(base, date, key, cols, stretches, na=(), limit=48000):
    """The records of three stretches [a, b) of a Socrata table (or of one table per stretch) in time order. Only empty cells and `na` are missing."""
    from urllib.parse import quote

    q = lambda s: quote(s, safe="(),:'*")
    bases = [base] * 3 if isinstance(base, str) else base
    read = lambda f: pd.read_csv(f, low_memory=False, keep_default_na=False, na_values=["", *na])
    url = "{}.csv?$select={}&$where={}&$order={}&$limit={}"
    ab = [(b, f"{date} >= '{lo}' AND {date} < '{hi}'") for b, (lo, hi) in zip(bases, stretches)]
    return tidy([load(url.format(b, q(f"{date},{cols}"), q(w), q(f"{date},{key}"), limit), read) for b, w in ab], date)


def tidy(P, date):
    """Trim and upper-case text; number the unbroken pieces: a new one starts after more than 1% of the stretch (and 5 days) without a record."""
    for p in P:
        for c in p.columns.drop(date):
            if not (pd.api.types.is_numeric_dtype(p[c]) or pd.api.types.is_bool_dtype(p[c])):
                p[c] = p[c].astype(str).str.strip().str.upper().where(p[c].notna())
        t = pd.to_datetime(p[date], unit="ms" if pd.api.types.is_numeric_dtype(p[date]) else None)
        p["_seg"] = (t.diff() > max(0.01 * (t.iloc[-1] - t.iloc[0]), pd.Timedelta("5D"))).cumsum()
    return P


def codes(P, *cols):
    """Numbers that only name a class become text, so that they are treated as categories."""
    for p in P:
        for c in cols:
            p[c] = ("#" + p[c].astype(str).str.replace(r"\.0$", "", regex=True)).where(p[c].notna())
    return P


def clock(p, date, h, m):
    """Order by day and time of day when the time is a column of its own; adds the hour. A record without a valid time stays behind its predecessor."""
    t = (h * 60 + m).where(h.between(0, 23) & m.between(0, 59))
    day = pd.to_datetime(p[date]).dt.normalize()
    p = p.assign(hour=t // 60, **{date: day + pd.to_timedelta(t.groupby(day).ffill().fillna(0), unit="min")})
    return p.sort_values(date, kind="stable", ignore_index=True)


years = lambda first, n=1: [(f"{y}-01-01", f"{y + n}-01-01") for y in first]  # n whole years
part = lambda ys, a, b: [(f"{y}-{a}", f"{y}-{b}") for y in ys]  # the same days of each year
hour = lambda s: pd.to_datetime(s).dt.hour
minutes = lambda a, b: (pd.to_datetime(b) - pd.to_datetime(a)).dt.total_seconds() / 60


# energy
@table("energy", "Solar Electric Programs Reported by NYSERDA", "New York State Energy Research and Development Authority", "https://data.ny.gov/d/3x8r-34rs", "OPEN-NY Terms of Use", "https://data.ny.gov/download/77gx-ii52/application/pdf", same_season=True, note="Applications received in 2014-2015, 2018-2019 and 2022-2023. Manufacturer = first word of the name, because names are spelled in many ways.")  # fmt: skip
def ny_solar():
    cols = (
        "county,municipality_type,nys_disadvantaged_community_status,climate_and_economic_justice_screening_tool_status,sector,program_type,"
        "electric_utility,purchase_type,minority_or_women_owned_business_enterprise_mwbe,inverter_manufacturer,inverter_quantity,"
        "pv_module_manufacturer,pv_module_quantity,project_cost,total_nyserda_incentive,affordable_solar_residential_adder,totalnameplatekwdc,"
        "expected_kwh_annual_production,community_distributed_generation,green_jobs_green_new_york_participant"
    )
    P = span(NYS, "date_application_received", "project_number", cols, years((2014, 2018, 2022), 2))
    same = {  # other names and spellings of one maker
        "HANWHA|Q.?CELLS": "HANWHA", "^CSI|^CANADIAN": "CANADIAN", "GINLONG": "GINLONG", "SOLECTRIA": "YASKAWA", "SANYO": "PANASONIC", "TRINA|TRINIA": "TRINA",
        "TALESUN": "TALESUN", "HYUNDA": "HYUNDAI", "RENE ?SOLA": "RENESOLA", "SOLAR ?WORL": "SOLARWORLD", "SUN ?EDIS": "SUNEDISON", "^ALTE": "ALTENERGY",
        "TENS?KSOLAR": "TENKSOLAR", "^THE DOW": "DOW", "JA SOLAR": "JA", "^POWER.ONE": "POWERONE", "^CHINA SUNERGY": "CSUN",
    }  # fmt: skip
    for p in P:
        for c in ("inverter_quantity", "pv_module_quantity", "totalnameplatekwdc", "expected_kwh_annual_production"):
            p[c] = p[c].where(p[c] != 0)  # not recorded: empty in the first two periods, 0 in the third
        for c in ("inverter_manufacturer", "pv_module_manufacturer"):
            for pattern, name in same.items():
                p[c] = p[c].mask(p[c].str.contains(pattern, na=False), name)
            p[c] = p[c].str.extract(r"([A-Z0-9]+)")[0].where(~p[c].str.fullmatch(r"A1G\w{15}", na=False))  # a record number in the place of a name
    return P, ["date_application_received"], "total_nyserda_incentive"


# city services
@table("city services", "Fleet Preventative Maintenance and Repair Work Orders", "City of Cincinnati, Fleet Services", "https://data.cincinnati-oh.gov/d/2a8x-bxjm", "Public Domain", "https://data.cincinnati-oh.gov/api/views/2a8x-bxjm.json", same_season=True, note="Work orders opened in 2009-2010, 2015-2016 and 2021-2022. The two odometer columns are left out.")  # fmt: skip
def cincinnati_fleet():
    cols = (
        "loc_work_order_loc_name,job_type,work_order_status,qty_est_hours,downtime_hrs_user,downtime_hrs_shop,warranty,reas_for_repair_desc,"
        "pri_priority_code,dept_equip_dept_name,delay_hours,labor_hours,labor_cost,parts_cost,comml_cost,total_cost"
    )
    return span(CIN, "datetime_open", "unique_work_order_no", cols, years((2009, 2015, 2021), 2)), ["datetime_open"], "job_type"


@table("city services", "311 Call Center Service Requests", "City of Kansas City, Missouri", "https://data.kcmo.org/d/7at3-sxhp", "Public Domain", "https://data.kcmo.org/api/views/7at3-sxhp.json", same_season=True, note="January-May 2012, 2015 and 2018. category, type, detail and request_type left out: new coding scheme without a one-to-one key.")  # fmt: skip
def kansas_city_311():
    cols = "source,department,work_group,status,exceeded_est_timeframe,days_to_close,zip_code,neighborhood,county,council_district,police_district"
    P = span(KCMO, "creation_date", "case_id", "creation_time," + cols, part((2012, 2015, 2018), "01-01", "06-01"), limit=60000)
    for p in P:
        for c in ("department", "work_group"):  # NCS became NHS, and three spellings
            p[c] = p[c].str.replace("PARKS & REC", "PARKS AND REC").str.replace("ADMINSTR", "ADMINISTR").str.replace("^NCS", "NHS", regex=True).str.rstrip("- ")
        p["neighborhood"] = p.neighborhood.str[:30].str.strip()  # names are cut at 30 characters in part of the records
        p["county"] = p.county.replace("ACKSON", "JACKSON")
    t = [pd.to_datetime(p.creation_time, format="%I:%M %p") for p in P]
    P = [clock(p, "creation_date", x.dt.hour, x.dt.minute) for p, x in zip(P, t)]
    return codes(P, "zip_code"), ["creation_date", "creation_time"], "exceeded_est_timeframe"


@table("city services", "311 Service, Information, and Feedback Requests", "City of Somerville, Massachusetts", "https://data.somervillema.gov/d/4pyi-uqq6", "ODbL 1.0", "http://opendatacommons.org/licenses/odbl/1.0/", same_season=True, note="January-May 2016, 2019 and 2023.")  # fmt: skip
def somerville_311():
    cols = (
        "classification,category,type,origin_of_request,most_recent_status,ward,emergency_readiness_and_response_planning,"
        "green_space_care_and_maintenance,infrastructure_maintenance_and_repairs,noise_and_activity_disturbances,reliable_service_delivery,"
        "navigating_city_services_and_policies,public_space_cleanliness_and_environmental_health,voting_and_election_information"
    )
    P = span(SOM, "date_created", "id", cols, part((2016, 2019, 2023), "01-01", "06-01"), na=["NA"])
    return [p.assign(hour=hour(p.date_created)) for p in P], ["date_created"], "classification"


# public safety


@table("public safety", "Fire Incident Reporting", "City of Boston, Boston Fire Department", "https://data.boston.gov/dataset/fire-incident-reporting", "PDDL", "http://www.opendefinition.org/licenses/odc-pddl", same_season=True, note="January-October 2015, 2018 and 2022. incident_description, city_section and property_description left out: they spell out incident_type, neighborhood and property_use.")  # fmt: skip
def boston_fire():
    from urllib.parse import quote

    cols = "alarm_date,alarm_time,exposure_number,incident_type,estimated_property_loss,estimated_content_loss,district,neighborhood,zip,property_use"
    sql = 'SELECT {} FROM "91a38b1f-8439-46df-ba47-a30c48845e06" WHERE alarm_date >= \'{}\' AND alarm_date < \'{}\' ORDER BY alarm_date,alarm_time,incident_number,exposure_number LIMIT 32000'  # fmt: skip
    read = lambda f: pd.DataFrame(json.load(open(f, encoding="utf-8"))["result"]["records"])[cols.split(",")]
    get = lambda a, b: load("https://data.boston.gov/api/3/action/datastore_search_sql?sql=" + quote(sql.format(cols, a, b)), read)
    P = [pd.concat([get(f"{y}-01-01", f"{y}-07-01"), get(f"{y}-07-01", f"{y}-11-01")], ignore_index=True) for y in (2015, 2018, 2022)]
    P = [p.assign(alarm_date=p.alarm_date.str[:10] + " " + p.alarm_time, hour=pd.to_numeric(p.alarm_time.str[:2])) for p in P]
    P = tidy([p.replace("", float("nan")).assign(zip=p.zip.where(p.zip != "00000")) for p in P], "alarm_date")
    return codes(P, "incident_type", "district", "zip", "property_use"), ["alarm_date", "alarm_time"], "incident_type"


# transport
@table("transport", "Parking Summonses", "City of Buffalo, New York", "https://data.buffalony.gov/d/yvvn-sykd", "Public Domain U.S. Government", "https://www.usa.gov/government-works", same_season=True, note="January-March 2010, 2014 and 2018.")  # fmt: skip
def buffalo_parking():
    cols = "viotime,viodesc,origfine,zip_code,council_district,police_district,neighborhood,census_tract_2010"
    P = span(BUF, "summdt", "summno", cols, part((2010, 2014, 2018), "01-01", "04-01"), na=["UNKNOWN"], limit=60000)
    for i, p in enumerate(P):  # 0225A, 906P, 1301P, 748PM, 14:35, 24:10
        t = p.viotime.astype(str).str.replace(":", "").str.extract(r"^(\d{1,2})(\d\d)([AP])?M?$")
        h = pd.to_numeric(t[0]).where(lambda x: x <= 24)
        P[i] = clock(p, "summdt", (h % 12 + 12 * (t[2] == "P")).where(t[2].notna(), h % 24), pd.to_numeric(t[1]))
    return codes(P, "zip_code", "census_tract_2010"), ["summdt", "viotime"], "viodesc"


@table("transport", "Parking Violations Issued in April 2023, 2024 and 2025", "District of Columbia, District Department of Transportation", "https://catalog.data.gov/dataset/parking-violations-issued-in-april-2023", "CC BY 4.0", "https://creativecommons.org/licenses/by/4.0", same_season=True, note="The first 48,000 tickets of April 2023, 2024 and 2025. These layers were all saved on 16 May of their year, so that payments, penalties and dispositions had the same time to be entered; the layer of April 2018 was saved after 13 months, and the layers of 2020 to 2022 have no time of issue.")  # fmt: skip
def dc_parking():
    cols = "ISSUE_TIME,ISSUING_AGENCY_SHORT,VIOLATION_CODE,DISPOSITION_TYPE,FINE_AMOUNT,TOTAL_PAID,PENALTY_1"  # penalties 2 to 5 are always 0
    url = "https://maps2.dcgis.dc.gov/dcgis/rest/services/DCGIS_DATA/Violations_Parking_{}/MapServer/3/query?where=1%3D1&outFields=ISSUE_DATE,{}&orderByFields=ISSUE_DATE,OBJECTID&resultOffset={}&resultRecordCount=2000&returnGeometry=false&f=json"  # fmt: skip
    read = lambda f: pd.DataFrame([r["attributes"] for r in json.load(open(f, encoding="utf-8"))["features"]])
    P = []
    for y in (2023, 2024, 2025):
        p = pd.concat([load(url.format(y, cols, 2000 * i), read) for i in range(28)], ignore_index=True)
        p = p[p.ISSUE_DATE < p.ISSUE_DATE.max()].reset_index(drop=True)  # the last day is incomplete; more than 48,000 rows remain
        t = pd.to_numeric(p.ISSUE_TIME)  # 2117, 5 for 0:05
        P.append(clock(p.assign(ISSUE_DATE=pd.to_datetime(p.ISSUE_DATE, unit="ms")), "ISSUE_DATE", t // 100, t % 100))
    return tidy(P, "ISSUE_DATE"), ["ISSUE_DATE", "ISSUE_TIME"], "DISPOSITION_TYPE"


@table("transport", "City of Denver Traffic Accidents", "City and County of Denver", "https://data.colorado.gov/d/cpwf-cznk", "Public Domain", "https://data.colorado.gov/api/views/cpwf-cznk.json", same_season=True, note="Crashes reported in 2014-2015, 2018-2019 and 2022-2023. A new crash form came into use in the third period: the columns on harmful events, road description and contour, vehicle type, movement, driver action and driver condition were split into other categories and are left out.")  # fmt: skip
def denver_crashes():
    cols = "top_traffi,district_i,neighborho,bicycle_in,pedestrian,road_locat,road_condi,light_cond,tu1_travel,tu2_travel,seriously_,fatalities"
    ms = lambda y: int(pd.Timestamp(f"{y}-01-01").timestamp() * 1000)
    P = span(CO + "cpwf-cznk", "reported_d", "objectid_1", cols, [(ms(y), ms(y + 2)) for y in (2014, 2018, 2022)])
    for p in P:
        p["light_cond"] = p.light_cond.replace("DAYLIGHT", "DAY LIGHT")
        p["road_condi"] = p.road_condi.str.replace("W/VISIBLE", "WITH VISIBLE")
        p["road_locat"] = p.road_locat.str[:40]  # one long category is written in two ways after the 40th character
        for c in ("tu1_travel", "tu2_travel"):  # not known or no second vehicle: empty in the first and third period, OTHER in the second
            p[c] = p[c].mask(p[c].str.fullmatch(r"OTHER|\d+", na=False))
    return codes(P, "district_i"), ["reported_d"], "top_traffi"


@table("transport", "Traffic Crashes", "City of Gainesville, Florida (Gainesville Police Department)", "https://data.cityofgainesville.org/d/iecn-3sxx", "Public Domain", "https://data.cityofgainesville.org/api/views/iecn-3sxx.json", same_season=True, note="Four years each (2011-2014, 2016-2019, 2021-2024) to reach 17,000 rows.")  # fmt: skip
def gainesville_crashes():
    cols = (
        "accident_hour_of_day,intersecttype,direction,totalpeopleinvolved,numberofbicyclesinvolved,"
        "numberofpedestriansinvolved,totalvehiclesinvolved,numberofmopedsinvolved,numberofmotorcylesinvolved,numberofbusesinvolved,totalfatalities"
    )
    return span(GNV, "accident_date", "case_number", cols, years((2011, 2016, 2021), 4), na=["N/A"]), ["accident_date"], "intersecttype"


# property and permits
@table("property and permits", "Real Estate Sales 2001-2024 GL", "State of Connecticut, Office of Policy and Management", "https://data.ct.gov/d/5mzw-sjtu", "Public Domain", "https://data.ct.gov/api/views/5mzw-sjtu.json", same_season=True, note="Sales recorded in January-October 2010, 2016 and 2022. propertytype left out: it repeated residentialtype until the coding changed.")  # fmt: skip
def connecticut_sales():
    cols = "town,assessedvalue,saleamount,salesratio,residentialtype,nonusecode"
    P = span(CT, "daterecorded", "town,serialnumber", cols, part((2010, 2016, 2022), "01-01", "11-01"))
    P = [coarse(p, "daterecorded") for p in P]  # the serial number starts anew in every town: no order within a day
    for p in P:  # an empty nonusecode means that nothing speaks against the use of the sale; the ratio is published with changing precision
        p["nonusecode"], p["salesratio"] = p.nonusecode.fillna("NONE"), (p.assessedvalue / p.saleamount).round(4)
    return P, ["daterecorded"], "saleamount"


@table("property and permits", "Well Permits", "State of Delaware, Department of Natural Resources and Environmental Control", "https://data.delaware.gov/d/2655-qn8j", "Public Domain", "https://data.delaware.gov/api/views/2655-qn8j.json", same_season=True, note="Permits approved in 2001-2005, 2007-2011 and 2013-2017 (five years each to reach 17,000 rows). What was not measured is written as 0, as Unknown or left empty, in changing proportion; all are missing here.")  # fmt: skip
def delaware_wells():
    cols = (
        "welltype,wellstatus,totaldepthactual,estmaxcapacity,estdailyuse,maxwelldiameter,screentop,screenbase,screenmaterial,innercasingbase,"
        "innercasingmaterial,groutbase,groutmaterial,gravelbase,gravelmaterial,proposeddrillmethod,pumptestrate,pumpingwaterlevel,staticwaterlevel,"
        "county,watershed,basin,potable,replacement,confined,waterleveldate"
    )
    P = span(DE, "permitapprovaldate", "permitnumber", cols, years((2001, 2007, 2013), 5), na=["-", "Unknown"])
    for p in P:  # 0 for "not recorded": no material given, no drilled depth or diameter, no pump test, no date of the water level
        for c in ("innercasing", "gravel"):
            p[c + "base"] = p[c + "base"].where(p[c + "material"].notna())
        for c in ("totaldepthactual", "maxwelldiameter"):
            p[c] = p[c].where(p[c] != 0)
        test = (p.pumptestrate != 0) | (p.pumpingwaterlevel != 0)
        p["pumptestrate"], p["pumpingwaterlevel"] = p.pumptestrate.where(test), p.pumpingwaterlevel.where(test)
        p["staticwaterlevel"] = p.staticwaterlevel.where(p.waterleveldate.notna())
    return P, ["permitapprovaldate", "waterleveldate"], "potable"


@table("property and permits", "NJ Construction Permit Data", "State of New Jersey, Department of Community Affairs", "https://data.nj.gov/d/w9se-dmra", "Public Domain", "https://data.nj.gov/api/views/w9se-dmra.json", same_season=True, note="Permits of March 2022, 2023 and 2025. status and certcount left out: they count the certificates issued up to the day of the download. The portal removes records after 60 months.")  # fmt: skip
def nj_permits():
    cols = (
        "munitype,county,permittypedesc,buildfee,plumbfee,electfee,firefee,dcafee,certfee,elevfee,otherfee,totalfee,cubic,"
        "squarefeet,constcost,salegained,rentgained,usegroup,censusdesc,public,storage,sourcedesc"
    )
    P = span(NJ, "permitdate", "pk", cols, part((2022, 2023, 2025), "03-01", "04-01"))
    return [p.assign(public=p.public.eq("X") * 1, storage=p.storage.eq("X") * 1) for p in P], ["permitdate"], "permittypedesc"


# health and science
@table("health and science", "Food Service Inspection Temperature Observations", "Fulton County Board of Health, Georgia", "https://data.fultoncountyga.gov/d/wjbk-qutn", "CC BY 4.0", "http://creativecommons.org/licenses/by/4.0/legalcode", same_season=True, note="One row per measured item, January-June 2017, 2018 and 2019.")  # fmt: skip
def fulton_food_temps():
    cols = "temperature,city,zipcode,score,grade,purpose,risk_type,last_score,last_grade,prior_score,prior_grade,follow_up_needed"
    P = span(FUL, "date_time_in", "inspection_id,:id", cols, part((2017, 2018, 2019), "01-01", "07-01"))
    number = lambda s: pd.to_numeric(s.astype(str).str.extract(r"(-?\d+\.?\d*)")[0])
    for p in P:
        p["hour"], p["temperature"] = hour(p.date_time_in), number(p.temperature)
        p["last_score"], p["prior_score"] = number(p.last_score), number(p.prior_score)
        p["city"] = p.city.replace({"FARIBURN": "FAIRBURN", "EAST POINT": "EASTPOINT"})
    return codes(P, "zipcode"), ["date_time_in"], "grade"
