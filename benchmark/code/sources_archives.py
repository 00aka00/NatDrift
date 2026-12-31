"""Open research archives (Zenodo, OpenML, UCI): machines, plants, buildings, weather stations and logs (see periods.py).

Most of these files are large and sorted by time, so only the byte ranges that hold the three periods are read, directly into memory. The byte
positions were found by bisection on the time stamps and lie just before each limit; the exact limits are then applied to the time stamps.
Sources of three or more years: the same calendar stretch in three years, P2 in the middle year
(ties: the earlier year). Shorter sources: P2 starts at the midpoint of the starts of P1 and P3."""

import hashlib
import io
import time
import urllib.request
import zipfile

from periods import MAX_ROWS, fetch, pd, np, table

CC4, CC0 = "https://creativecommons.org/licenses/by/4.0/", "https://creativecommons.org/publicdomain/zero/1.0/"
ZENODO, OPENML = "https://zenodo.org/api/records", "https://openml.org/data/v1/download"


# helpers
class Remote(io.RawIOBase):
    """A public file read through HTTP ranges. Nothing is written to disk; the ranges and their checksum are noted like a download."""

    def __init__(self, url):
        self.url, self.at, self.sha = url, 0, hashlib.sha256()
        self.size = int(self.get(0, 1)[1].split("/")[-1])
        self.log = dict(url=url, bytes=0, sha256="", ranges=[], date=time.strftime("%Y-%m-%d"))
        fetch.log.append(self.log)

    def get(self, a, b):
        for wait in (5, 20, 60, 90, None):
            try:
                with urllib.request.urlopen(urllib.request.Request(self.url, headers={"Range": f"bytes={a}-{b - 1}"}), timeout=180) as r:
                    raw, where = r.read(), r.headers["Content-Range"]
                time.sleep(0.5)  # stay below the request limit of the archive
                if where and len(raw) == b - a:
                    return raw, where
                raise OSError("range not served completely")
            except OSError as e:
                if wait is None or getattr(e, "code", 0) in (401, 403):  # a refusal is final: do not ask again
                    raise
                time.sleep(wait)

    readable = seekable = lambda self: True
    tell = lambda self: self.at

    def seek(self, offset, whence=0):
        self.at = (0, self.at, self.size)[whence] + offset
        return self.at

    def readinto(self, buffer):
        n = min(len(buffer), self.size - self.at, 1 << 22)
        if n <= 0:
            return 0
        buffer[:n] = self.get(self.at, self.at + n)[0]
        self.sha.update(buffer[:n])
        r = self.log["ranges"]
        r[-1:] = [[r[-1][0], self.at + n]] if r and r[-1][1] == self.at else [*r[-1:], [self.at, self.at + n]]
        self.log.update(bytes=self.log["bytes"] + n, sha256=self.sha.hexdigest())
        self.at += n
        return n


def content(url, a=0, b=None):
    """Bytes a to b of a public file."""
    f = io.BufferedReader(Remote(url), 1 << 22)
    f.seek(a)
    return f.read((b or f.raw.size) - a)


def archive(url):
    """A public zip file of which only the members that are opened are transferred."""
    return zipfile.ZipFile(io.BufferedReader(Remote(url), 1 << 20))


def lines(url, a, b, names, **kw):
    """The complete lines between two byte positions of a delimited file; the line in which `a` lies is skipped."""
    raw = content(url, a, b)
    return pd.read_csv(io.BytesIO(raw[raw.find(b"\n") + 1 : raw.rfind(b"\n") + 1]), names=names, header=None, low_memory=False, **kw)


def stretch(d, when, a, b, cols, holes=True):
    """Rows with a <= time < b in time order, without rows in which nothing was recorded. _seg goes up after every hole longer than 1% of the
    stretch (holes=False: the source gives only the day)."""
    t, a, b = np.asarray(when, "datetime64[s]"), np.datetime64(a, "s"), np.datetime64(b, "s")
    k = np.flatnonzero((t >= a) & (t < b) & d[cols].notna().any(axis=1).values)
    k = k[np.argsort(t[k], kind="stable")]
    p = d.iloc[k][cols]
    return p.assign(_seg=np.r_[0, np.cumsum(np.diff(t[k]) > (b - a) // 100)]) if holes else p


def code(s):
    """Numeric codes as text, so that they are treated as categories."""
    return ("c" + s.astype("Int64").astype(str)).where(s.notna())


# energy


# water and weather


@table("weather and ocean", "Roof weather station Beutenberg, Jena, 10-minute values", "Max Planck Institute for Biogeochemistry (OpenML 46219)", "https://www.openml.org/d/46219", "CC BY 4.0 (as stated on OpenML)", CC4, same_season=True, note="January to November of 2010, 2015 and 2020. The archive renamed the columns to value_0 ... value_20 and filled absent time stamps with empty rows, which are left out.")  # fmt: skip
def beutenberg_weather_jena():
    v = [f"value_{i}" for i in range(21)]
    P = []
    for y, a, b in (2010, 46_089_998, 53_290_000), (2015, 84_822_258, 91_980_000), (2020, 123_477_515, 130_680_000):
        d = lines(f"{OPENML}/22120683/Weather-Beutenberg.arff", a, b, ["id", "t", *v, "step"], quotechar="'", na_values=["?"])
        P.append(stretch(d, pd.to_datetime(d.t), f"{y}-01-01", f"{y}-12-01", v))
    return P, [], "value_20"


# industrial sensors
@table("industrial sensors", "Quality prediction in a mining process: iron ore flotation plant", "OpenML 43311", "https://www.openml.org/d/43311", "CC0 (as stated on OpenML)", CC0, same_season=False, note="13 days and 6 hours from 10 March, 3 June and 27 August 2017, 20-second values. The time stamp gives only the hour; rows inside an hour keep the order of the file. The log is empty from 16 to 29 March.")  # fmt: skip
def flotation_plant():
    k = [f"Flotation_Column_0{i}_{x}" for x in ("Air_Flow", "Level") for i in range(1, 8)]
    c = ["%_Iron_Feed", "%_Silica_Feed", "Starch_Flow", "Amina_Flow", "Ore_Pulp_Flow", "Ore_Pulp_pH", "Ore_Pulp_Density"]
    c, P = [*c, *k, "%_Iron_Concentrate", "%_Silica_Concentrate"], []
    parts = [(2914, 6_500_000, "2017-03-10T01:00", "2017-03-23T07:00"), (77_789_513, 91_890_000, "2017-06-03T09:00", "2017-06-16T15:00")]
    for a, b, x, y in [*parts, (170_364_614, None, "2017-08-27T17:00", "2017-09-09T23:00")]:
        d = lines(f"{OPENML}/22102136/Quality-Prediction-in-a-Mining-Process.arff", a, b, ["t", *c], quotechar="'", decimal=",", na_values=["?"])
        P.append(stretch(d, pd.to_datetime(d.t), x, y, c))
    return P, [], "%_Silica_Concentrate"


@table("industrial sensors", "Methane concentration and machine data in a coal mine longwall", "Sikora and Wrobel (OpenML 42701)", "https://www.openml.org/d/42701", "CC0 (as stated on OpenML)", CC0, same_season=False, note="First 48,000 seconds of 2 March, 28 March and 23 April 2014. Only seven weeks: the archive did not serve the later half of the file.")  # fmt: skip
def coal_mine_methane():
    c = "AN311 AN422 AN423 TP1721 RH1722 BA1723 TP1711 RH1712 BA1713 MM252 MM261 MM262 MM263 MM264 MM256 MM211 CM861 CR863 P_864 TC862 WM868".split()
    c += ["AMP1_IR", "AMP2_IR", "DMP3_IR", "DMP4_IR", "AMP5_IR", "F_SIDE", "V"]
    use, clock, P = [x for x in c if x not in ("DMP3_IR", "DMP4_IR", "AMP5_IR")], ["year", "month", "day", "hour", "minute", "second"], []
    for a, b, x in (893, 5_400_000, "2014-03-02"), (259_578_254, 265_500_000, "2014-03-28"), (537_796_875, 543_920_000, "2014-04-23"):
        d = lines(f"{OPENML}/22044589/Methane.arff", a, b, [*clock, *c], quotechar="'", na_values=["?"])
        P.append(stretch(d, pd.to_datetime(d[clock]), x, np.datetime64(x, "s") + MAX_ROWS, use))
    return P, [], "MM263"


# records of events


@table("business and finance", "Clickstream of an online clothing shop, 2008", "Lapczynski and Bialowas (UCI 553)", "https://archive.ics.uci.edu/dataset/553/clickstream+data+for+online+shopping", "CC BY 4.0", CC4, same_season=False, note="30 days from 1 April, 23 May and 15 July 2008. Only the day is given; rows inside a day keep the order of the file. Session number left out.")  # fmt: skip
def clickstream_clothing_shop():
    z = zipfile.ZipFile(fetch("https://archive.ics.uci.edu/static/public/553/clickstream+data+for+online+shopping.zip", ".zip"))
    with z, z.open("e-shop clothing 2008.csv") as f:
        d = pd.read_csv(f, sep=";")
    d["country"], d["colour"] = code(d.country), code(d.colour)
    c = ["order", "country", "page 1 (main category)", "page 2 (clothing model)", "colour", "location", "model photography", "price", "price 2", "page"]
    t = pd.to_datetime(d[["year", "month", "day"]])
    return [stretch(d, t, a, np.datetime64(a) + 30, c, holes=False) for a in ("2008-04-01", "2008-05-23", "2008-07-15")], [], "price 2"
