"""
Tool: earthquake database (Project 1 ka data) pe SQL.

Router decide karta hai: sawaal "data" ka hai (kitne, sabse bada, last week) ya
"knowledge" ka (kya hota hai, kyun). Data waale sawaal pe LLM se SQL generate
karwane ki jagah humne safe, parameterised SQL templates rakhe: galat / khatarnak
SQL (DROP TABLE) ka chance zero, aur jawab hamesha sahi numbers se aata hai.
"""

from __future__ import annotations

import glob
import io
import os
import re
from dataclasses import dataclass

import duckdb
import pandas as pd
import requests

# Deploy pe local files nahi hoti: tab data seedha quake-pipeline repo (GitHub) se padho.
QUAKE_REPO = os.getenv("GEOASK_QUAKE_REPO", "Vaishu2524/quake-pipeline")

REGIONS = {  # (lat_min, lat_max, lon_min, lon_max)
    "india": (5, 38, 65, 98), "nepal": (26, 31, 80, 89), "japan": (24, 46, 122, 150),
    "indonesia": (-11, 6, 95, 141), "himalaya": (26, 37, 72, 97), "world": (-90, 90, -180, 180),
}
PERIODS = {"today": 1, "day": 1, "week": 7, "month": 30, "year": 365}

DATA_WORDS = re.compile(r"\b(how many|count|number of|kitne|largest|biggest|strongest|latest|recent|last)\b")
QUAKE_WORDS = re.compile(r"\b(earthquakes?|quakes?|events?)\b")


@dataclass
class ToolResult:
    answer: str
    sql: str
    rows: list


def is_data_question(q: str) -> bool:
    q = q.lower()
    return bool(DATA_WORDS.search(q) and QUAKE_WORDS.search(q)) and any(p in q for p in PERIODS)


def _parse(q: str):
    q = q.lower()
    region = next((r for r in REGIONS if r in q), "world")
    days = next((d for p, d in PERIODS.items() if re.search(rf"\b{p}\b", q)), 7)
    n = re.search(r"last (\d+) days?", q)
    days = int(n.group(1)) if n else days
    m = re.search(r"\b(?:m|magnitude\s*)(\d(?:\.\d)?)\b", q)
    min_mag = float(m.group(1)) if m else 2.5
    kind = "max" if re.search(r"largest|biggest|strongest", q) else "count"
    return region, days, min_mag, kind


def _remote_frame(days: int) -> pd.DataFrame:
    """GitHub se sirf zaroori mahino ki Parquet files laao (jo file nahi hai, use skip)."""
    today = pd.Timestamp.now(tz="UTC")
    months = pd.period_range((today - pd.Timedelta(days=days + 31)).strftime("%Y-%m"), today.strftime("%Y-%m"), freq="M")
    parts = []
    for m in months:
        url = f"https://raw.githubusercontent.com/{QUAKE_REPO}/main/data/events/{m}.parquet"
        r = requests.get(url, timeout=20)
        if r.ok:
            parts.append(pd.read_parquet(io.BytesIO(r.content)))
    if not parts:
        raise RuntimeError("earthquake data not reachable")
    return pd.concat(parts, ignore_index=True)


def run_quake_tool(question: str, data_glob: str | None = None) -> ToolResult:
    data_glob = data_glob or os.getenv("QUAKE_DATA", "../quake-pipeline/data/events/*.parquet")
    region, days, min_mag, kind = _parse(question)
    la0, la1, lo0, lo1 = REGIONS[region]
    con = duckdb.connect()
    con.execute("SET TimeZone = 'UTC'")
    if glob.glob(data_glob):
        con.execute(f"CREATE VIEW q AS SELECT * FROM read_parquet('{data_glob}')")
    else:
        con.register("remote", _remote_frame(days))
        con.execute("CREATE VIEW q AS SELECT * FROM remote")
    base = ("FROM q WHERE latitude BETWEEN ? AND ? AND longitude BETWEEN ? AND ? "
            "AND mag >= ? AND time >= (SELECT MAX(time) FROM q) - to_days(?)")
    params = [la0, la1, lo0, lo1, min_mag, days]
    where = f"{region}, M{min_mag}+, last {days} days (up to the latest data)"
    if kind == "count":
        sql = f"SELECT COUNT(*) {base}"
        n = con.execute(sql, params).fetchall()[0][0]
        return ToolResult(f"{n} earthquakes in {where}.", sql, [[n]])
    sql = f"SELECT time, mag, depth, place {base} ORDER BY mag DESC LIMIT 1"
    rows = con.execute(sql, params).fetchall()
    if not rows:
        return ToolResult(f"No earthquakes found in {where}.", sql, [])
    t, mag, depth, place = rows[0]
    return ToolResult(f"The strongest was M{mag:.1f} at {depth:.0f} km depth ({place}) on {t:%d %b %Y %H:%M} UTC, "
                      f"in {where}.", sql, [list(rows[0])])
