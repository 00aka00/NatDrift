"""Sources for the separate event study. P3 starts at a documented event.

P3 starts on the day of the change, P2 ends before it, P1 is the stretch of the same length before P2: neither P1 nor P2 contains the change, so the step from P1 to
P2 shows what time alone does. Administrative changes take effect overnight: no gap. People stayed at home some days before they were ordered to: a gap of
three weeks between P2 and P3, and the same gap between P1 and P2. All stretches start on the same day of the week.
Order as in sources_city.py: by time stamp; where only the day is given, random order inside the day."""

from periods import pd, table
from sources_city import clock, coarse, codes, span

CHI, NYC, SF = [f"https://data.{c}/resource/" for c in ("cityofchicago.org", "cityofnewyork.us", "sfgov.org")]
EVENT = {}  # table -> date, kind, what changed, document


def change(date, kind, what, document):
    def deco(f):
        EVENT[f.__name__] = dict(date=date, kind=kind, what=what, document=document)
        return f

    return deco


def before(date, days, gap=0):
    d, w, g = pd.Timestamp(date), pd.Timedelta(days=days), pd.Timedelta(days=gap)
    return [tuple(x.strftime("%Y-%m-%dT00:00:00") for x in (a, a + w)) for a in (d - 2 * g - 2 * w, d - g - w, d)]


def stamp(P, date):
    """Hour and day of the week from a full time stamp."""
    for p in P:
        t = pd.to_datetime(p[date])
        p["hour"], p["weekday"] = t.dt.hour, t.dt.dayofweek
    return P


def weekday(P, date):
    for p in P:
        p["weekday"] = pd.to_datetime(p[date]).dt.dayofweek
    return P


def days(p, a, b):
    return (pd.to_datetime(p[b], errors="coerce") - pd.to_datetime(p[a], errors="coerce")).dt.total_seconds() / 86400


# administrative changes
@change("2024-03-07", "administrative", "The police moved its reports, division by division, to a new records system; the old one stayed in use for the others.", "https://data.lacity.org/d/2nrs-mtv8 (note on the page of the table)")  # fmt: skip
@table("city services", "Crime Data from 2020 to 2024", "Los Angeles Police Department", "https://data.lacity.org/d/2nrs-mtv8", "CC0 1.0", "https://data.lacity.org/api/views/2nrs-mtv8.json", same_season=False, note="By day of report.")  # fmt: skip
def la_crime_records_system():
    cols = "date_occ,time_occ,area,part_1_2,crm_cd,vict_age,vict_sex,vict_descent,premis_cd,weapon_used_cd,status,lat,lon"
    P = span("https://data.lacity.org/resource/2nrs-mtv8", "date_rptd", "dr_no", cols, before("2024-03-07", 56))
    P = [coarse(p, "date_rptd") for p in P]
    for p in P:
        p["delay"], p["hour"] = days(p, "date_occ", "date_rptd"), pd.to_numeric(p.time_occ, errors="coerce") // 100
    return codes(weekday(P, "date_rptd"), "area", "crm_cd", "premis_cd", "weapon_used_cd", "part_1_2"), ["date_rptd", "date_occ", "time_occ"], "part_1_2"


@change("2018-07-01", "administrative", "New food code: other definitions of violations, another check list.", "https://data.cityofchicago.org/d/4ijn-s7e5 (note on the page of the table)")  # fmt: skip
@table("city services", "Food Inspections", "City of Chicago, Department of Public Health", "https://data.cityofchicago.org/d/4ijn-s7e5", "Terms of the city", "https://www.chicago.gov/city/en/narr/foia/data_disclaimer.html", same_season=False, note="Half years. Derived: number of violations.")  # fmt: skip
def chicago_food_code():
    ab = [(f"{a}T00:00:00", f"{b}T00:00:00") for a, b in (("2017-07-01", "2018-01-01"), ("2018-01-01", "2018-07-01"), ("2018-07-01", "2019-01-01"))]
    P = span(CHI + "4ijn-s7e5", "inspection_date", "inspection_id", "facility_type,risk,zip,inspection_type,results,violations,latitude,longitude", ab)
    P = [coarse(p, "inspection_date") for p in P]
    for p in P:
        p["n_violations"] = p.violations.str.count(r"\|").add(1).fillna(0)
    return codes(weekday(P, "inspection_date"), "zip"), ["inspection_date", "violations"], "results"


@change("2021-03-31", "administrative", "New York State legalised cannabis for adults (Marihuana Regulation and Taxation Act).", "https://cannabis.ny.gov/marihuana-regulation-and-taxation-act-mrta")  # fmt: skip
@table("city services", "NYPD Arrests Data (Historic)", "New York City Police Department", "https://data.cityofnewyork.us/d/8h9b-rp9u", "Terms of the city", "https://opendata.cityofnewyork.us/overview/", same_season=False)  # fmt: skip
def nypd_arrests_cannabis():
    cols = "ofns_desc,law_cat_cd,arrest_boro,arrest_precinct,jurisdiction_code,age_group,perp_sex,perp_race,latitude,longitude"
    P = span(NYC + "8h9b-rp9u", "arrest_date", "arrest_key", cols, before("2021-03-31", 56))
    return codes(weekday([coarse(p, "arrest_date") for p in P], "arrest_date"), "arrest_precinct", "jurisdiction_code"), ["arrest_date"], "law_cat_cd"


def trips(base, start, end, cols, date):
    P = stamp(span(NYC + base, start, end, f"{end},{cols}", before(date, 7)), start)
    for p in P:
        p["minutes"], p["tipped"] = days(p, start, end) * 1440, p.tip_amount > 0
    return codes(P, "vendorid", "ratecodeid", "payment_type", "pulocationid", "dolocationid"), [start, end, "tip_amount"], "tipped"


TRIP = "vendorid,ratecodeid,pulocationid,dolocationid,passenger_count,trip_distance,fare_amount,extra,tip_amount,tolls_amount,total_amount,payment_type"


@change("2019-02-02", "administrative", "A congestion surcharge was added to taxi trips in the south of Manhattan.", "https://www.nyc.gov/site/tlc/about/congestion-surcharge.page (planned for 1 January; by the column congestion_surcharge of the table it was charged from 2 February)")  # fmt: skip
@table("transport", "2019 Green Taxi Trip Data", "New York City Taxi and Limousine Commission", "https://data.cityofnewyork.us/d/q5mz-t52e", "Terms of the city", "https://opendata.cityofnewyork.us/overview/", same_season=False, note="From Saturday on. The column of the surcharge itself is left out.")  # fmt: skip
def nyc_green_taxi_surcharge():
    return trips("q5mz-t52e", "lpep_pickup_datetime", "lpep_dropoff_datetime", TRIP, "2019-02-02")


@change("2022-12-19", "administrative", "First rise of the taxi fare in ten years.", "https://www.nyc.gov/assets/tlc/downloads/pdf/industry-notices/industry_notice_22_02_english.pdf")  # fmt: skip
@table("transport", "2022 Yellow Taxi Trip Data", "New York City Taxi and Limousine Commission", "https://data.cityofnewyork.us/d/qp3b-zxtp", "Terms of the city", "https://opendata.cityofnewyork.us/overview/", same_season=False, note="From Monday on.")  # fmt: skip
def nyc_yellow_taxi_fares():
    return trips("qp3b-zxtp", "tpep_pickup_datetime", "tpep_dropoff_datetime", TRIP, "2022-12-19")


# orders to stay at home, spring 2020
HOME = "Order to stay at home"


@change("2020-03-21", "stay at home", HOME, "https://www.illinois.gov/government/executive-orders/executive-order.executive-order-number-10.2020.html")
@table("city services", "Crimes - 2001 to Present", "Chicago Police Department", "https://data.cityofchicago.org/d/ijzp-q8t2", "Terms of the city", "https://www.chicago.gov/city/en/narr/foia/data_disclaimer.html", same_season=False)  # fmt: skip
def chicago_crimes_home():
    cols = "primary_type,location_description,arrest,domestic,district,ward,community_area,latitude,longitude"
    P = span(CHI + "ijzp-q8t2", "date", "id", cols, before("2020-03-21", 56, 21))
    return codes(stamp(P, "date"), "district", "ward", "community_area"), ["date"], "arrest"


@change("2020-03-21", "stay at home", HOME, "https://www.illinois.gov/government/executive-orders/executive-order.executive-order-number-10.2020.html")
@table("transport", "Traffic Crashes - Crashes", "City of Chicago", "https://data.cityofchicago.org/d/85ca-t3if", "Terms of the city", "https://www.chicago.gov/city/en/narr/foia/data_disclaimer.html", same_season=False)  # fmt: skip
def chicago_crashes_home():
    cols = (
        "posted_speed_limit,traffic_control_device,device_condition,weather_condition,lighting_condition,first_crash_type,trafficway_type,alignment,roadway_surface_cond,road_defect,"
        "report_type,crash_type,damage,prim_contributory_cause,num_units,street_direction,injuries_total,latitude,longitude"
    )
    return stamp(span(CHI + "85ca-t3if", "crash_date", "crash_record_id", cols, before("2020-03-21", 56, 21)), "crash_date"), ["crash_date"], "crash_type"


@change("2020-03-17", "stay at home", HOME, "https://en.wikipedia.org/wiki/COVID-19_pandemic_in_the_San_Francisco_Bay_Area")
@table("city services", "Police Department Incident Reports: 2018 to Present", "San Francisco Police Department", "https://data.sfgov.org/d/wg3w-h783", "PDDL", "https://data.sfgov.org/api/views/wg3w-h783.json", same_season=False)  # fmt: skip
def sf_police_home():
    cols = "report_datetime,report_type_code,filed_online,incident_category,resolution,police_district,supervisor_district,latitude,longitude"
    P = stamp(span(SF + "wg3w-h783", "incident_datetime", "row_id", cols, before("2020-03-17", 56, 21)), "incident_datetime")
    for p in P:
        p["delay"], p["filed_online"] = days(p, "incident_datetime", "report_datetime"), p.filed_online.notna()
    return codes(P, "supervisor_district"), ["incident_datetime", "report_datetime"], "resolution"


@change("2020-03-17", "stay at home", HOME, "https://en.wikipedia.org/wiki/COVID-19_pandemic_in_the_San_Francisco_Bay_Area")
@table("city services", "Fire Department and Emergency Medical Services Dispatched Calls for Service", "San Francisco Fire Department", "https://data.sfgov.org/d/nuek-vuh3", "PDDL", "https://data.sfgov.org/api/views/nuek-vuh3.json", same_season=False, note="One row per vehicle sent.")  # fmt: skip
def sf_fire_home():
    cols = "on_scene_dttm,call_type,call_final_disposition,battalion,station_area,original_priority,final_priority,als_unit,call_type_group,number_of_alarms,unit_type,unit_sequence_in_call_dispatch,supervisor_district"
    P = stamp(span(SF + "nuek-vuh3", "received_dttm", "rowid", cols, before("2020-03-17", 56, 21)), "received_dttm")
    for p in P:
        p["minutes"] = days(p, "received_dttm", "on_scene_dttm") * 1440
    return codes(P, "station_area", "original_priority", "final_priority", "supervisor_district"), ["received_dttm", "on_scene_dttm"], "call_type_group"


@change("2020-03-17", "stay at home", HOME, "https://en.wikipedia.org/wiki/COVID-19_pandemic_in_the_San_Francisco_Bay_Area")
@table("city services", "311 Cases", "City and County of San Francisco, 311", "https://data.sfgov.org/d/vw6y-z8j6", "PDDL", "https://data.sfgov.org/api/views/vw6y-z8j6.json", same_season=False)  # fmt: skip
def sf_311_home():
    cols = "closed_date,agency_responsible,service_name,supervisor_district,police_district,lat,long,source"
    P = stamp(span(SF + "vw6y-z8j6", "requested_datetime", "service_request_id", cols, before("2020-03-17", 28, 21)), "requested_datetime")
    for p in P:
        p["quick"] = days(p, "requested_datetime", "closed_date") < 3
    return codes(P, "supervisor_district"), ["requested_datetime", "closed_date"], "quick"


@change("2020-03-30", "stay at home", HOME, "https://en.wikipedia.org/wiki/COVID-19_pandemic_in_Maryland")
@table("transport", "Traffic Violations", "Montgomery County, Maryland, Police", "https://data.montgomerycountymd.gov/d/4mse-ku6q", "Terms of the county", "https://data.montgomerycountymd.gov/terms-of-use", same_season=False, note="One row per violation.")  # fmt: skip
def montgomery_stops_home():
    cols = "time_of_stop,subagency,accident,belts,personal_injury,property_damage,commercial_license,commercial_vehicle,alcohol,state,vehicle_type,year,color,violation_type,contributed_to_accident,race,gender,driver_state,arrest_type,latitude,longitude"
    P = span("https://data.montgomerycountymd.gov/resource/4mse-ku6q", "date_of_stop", "time_of_stop,seq_id", cols, before("2020-03-30", 56, 21))
    t = [p.time_of_stop.str.replace(".", ":", regex=False).str.split(":", expand=True).astype(float) for p in P]
    return weekday([clock(p, "date_of_stop", x[0], x[1]) for p, x in zip(P, t)], "date_of_stop"), ["date_of_stop", "time_of_stop"], "violation_type"


@change("2020-03-24", "stay at home", HOME, "https://en.wikipedia.org/wiki/COVID-19_pandemic_in_Texas")
@table("city services", "Austin 311 Public Data", "City of Austin, Texas", "https://data.austintexas.gov/d/xwdj-i9he", "Public Domain", "https://data.austintexas.gov/api/views/xwdj-i9he.json", same_season=False)  # fmt: skip
def austin_311_home():
    cols = "sr_type_desc,sr_department_desc,sr_method_received_desc,sr_closed_date,sr_location_zip_code,sr_location_council_district,sr_location_lat,sr_location_long"
    P = stamp(span("https://data.austintexas.gov/resource/xwdj-i9he", "sr_created_date", "sr_number", cols, before("2020-03-24", 56, 21)), "sr_created_date")
    for p in P:
        p["quick"] = days(p, "sr_created_date", "sr_closed_date") < 3
    return codes(P, "sr_location_zip_code", "sr_location_council_district"), ["sr_created_date", "sr_closed_date"], "quick"


@change("2020-03-24", "stay at home", HOME, "https://en.wikipedia.org/wiki/COVID-19_pandemic_in_Texas (from 11:59 p.m. of the day before)")
@table("city services", "Police Incidents", "Dallas Police Department", "https://www.dallasopendata.com/d/qv6i-rri7", "ODC-BY", "https://www.dallasopendata.com/api/views/qv6i-rri7.json", same_season=False)  # fmt: skip
def dallas_police_home():
    cols = "time1,watch,premise,division,district,involvement,victimtype,comprace,compsex,status,family,gang,drug,nibrs_crime_category,nibrs_crimeagainst,zip_code"
    P = span("https://www.dallasopendata.com/resource/qv6i-rri7", "date1", "time1,incidentnum", cols, before("2020-03-24", 56, 21))
    t = [p.time1.astype(str).str.split(":", expand=True).apply(pd.to_numeric, errors="coerce") for p in P]
    return codes(weekday([clock(p, "date1", x[0], x[1]) for p, x in zip(P, t)], "date1"), "watch", "district", "zip_code"), ["date1", "time1"], "nibrs_crimeagainst"


@change("2020-03-22", "stay at home", HOME, "https://en.wikipedia.org/wiki/COVID-19_pandemic_in_New_York_(state)")
@table("city services", "311 Service Requests from 2020 to Present", "New York City, 311", "https://data.cityofnewyork.us/d/erm2-nwe9", "Terms of the city", "https://opendata.cityofnewyork.us/overview/", same_season=False)  # fmt: skip
def nyc_311_home():
    cols = "agency,complaint_type,location_type,incident_zip,borough,open_data_channel_type,community_board,latitude,longitude"
    P = span(NYC + "erm2-nwe9", "created_date", "unique_key", cols, before("2020-03-22", 7, 21))
    return codes(stamp(P, "created_date"), "incident_zip"), ["created_date"], "agency"


@change("2020-03-23", "stay at home", HOME, "https://en.wikipedia.org/wiki/U.S._state_and_local_government_responses_to_the_COVID-19_pandemic")
@table("city services", "Legacy Baton Rouge Police Crime Incidents", "Baton Rouge Police Department", "https://data.brla.gov/d/fabb-cnnu", "Public Domain", "https://data.brla.gov/api/views/fabb-cnnu.json", same_season=False)  # fmt: skip
def baton_rouge_crime_home():
    cols = "offense_time,crime,a_c,st_type,new_zip,district,zone,subzone,council"
    P = span("https://data.brla.gov/resource/fabb-cnnu", "offense_date", "offense_time,file_number", cols, before("2020-03-23", 70, 21))
    t = [pd.to_numeric(p.offense_time, errors="coerce") for p in P]
    return codes(weekday([clock(p, "offense_date", x // 100, x % 100) for p, x in zip(P, t)], "offense_date"), "new_zip", "council", "subzone", "district"), ["offense_date", "offense_time"], "crime"
