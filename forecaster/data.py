"""Data the forecasters can ask for: prices, economic series and weather, each with what usually happens."""

import io
from zipfile import BadZipFile

import numpy as np
import pandas as pd
import requests

from .markets import markets
from .pages import table

LEVELS = (1, 5, 10, 20, 40, 50, 60, 80, 90, 95, 99)
AGENT = {"User-Agent": "Mozilla/5.0"}


def history(source, symbol):
    """
    Daily values of the past.

    :param source: yahoo or fred
    :param symbol: symbol there
    :return: series with dates
    """
    if source == "fred":
        raw = requests.get("https://fred.stlouisfed.org/graph/fredgraph.csv", params={"id": symbol}, timeout=30)
        raw.raise_for_status()
        df = pd.read_csv(io.StringIO(raw.text), na_values=".")
        return pd.Series(df.iloc[:, 1].to_numpy(float), pd.to_datetime(df.iloc[:, 0])).dropna()
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
    raw = requests.get(url, params={"range": "5y", "interval": "1d"}, headers=AGENT, timeout=30)
    raw.raise_for_status()
    data = raw.json()["chart"]["result"][0]
    days = pd.to_datetime(data["timestamp"], unit="s").normalize()
    return pd.Series(data["indicators"]["quote"][0]["close"], days, dtype=float).dropna()


def spread(past, end):
    """
    Percentiles of the value on a future day. Past moves over the same time are scaled to the swings of the last weeks.

    :param past: daily values
    :param end: day of the answer
    :return: dict from percent to value, and the number of steps
    """
    gap = np.median(np.diff(past.index.to_numpy()).astype("timedelta64[D]").astype(int))
    if gap <= 1:
        steps = (
            len(pd.date_range(past.index[-1], end)) - 1
            if past.index[-300:].day_of_week.max() > 4
            else len(pd.bdate_range(past.index[-1], end)) - 1
        )
    else:
        steps = round((end - past.index[-1]).days / gap)
    steps = max(1, steps)
    logs = (past > 0).all()
    value = np.log(past.to_numpy()) if logs else past.to_numpy()
    daily = pd.Series(np.diff(value))
    if len(daily) < 30:
        raise ValueError("too little history")
    recent = daily.pow(2).ewm(halflife=15).mean().to_numpy() ** 0.5
    usual = daily.std()
    now = 0.7 * recent[-1] + 0.3 * usual  # swings return to their usual size
    then = np.maximum(0.7 * recent + 0.3 * usual, usual / 10)
    moves = value[steps:] - value[:-steps]
    scale = np.r_[usual, then][: len(moves)]
    scaled = (moves / scale)[20:] if len(moves) > 60 else moves / scale
    scaled = np.r_[scaled, -scaled]  # no opinion about the direction
    out = value[-1] + np.percentile(scaled, LEVELS) * now
    return dict(zip(LEVELS, np.exp(out) if logs else out)), steps


def series(source, symbol, end):
    """
    Recent values of a series and the percentiles for a future day.

    :param source: yahoo or fred
    :param symbol: symbol there
    :param end: day of the answer as YYYY-MM-DD
    :return: text
    """
    past, end = history(source, symbol), pd.Timestamp(end)
    text = f"{symbol} from {source}, {len(past)} values since {past.index[0]:%Y-%m-%d}. Last 250 values:\n"
    text += "\n".join(f"{day:%Y-%m-%d},{value:.6g}" for day, value in past.tail(250).items())
    if end <= past.index[-1]:
        return text
    levels, steps = spread(past, end)
    rows = ", ".join(f"{k}%: {v:.6g}" for k, v in levels.items())
    return f"""{text}

If nothing special happens, the value on {end:%Y-%m-%d} ({steps} steps ahead) has these percentiles:
{rows}
They come from past moves over the same time, scaled to the swings of the last weeks, with no opinion about the
direction. In a test on four markets, 82 to 89% of the values were inside the 10% to 90% range. Markets are hard to
beat, so leave these numbers only for a concrete reason, such as an event before that day."""


def weather(place, variable, start, end):
    """
    Weather of a place: measured days, forecast with about 30 members, and the same days of earlier years.

    :param place: name of a town, with the country if there are several
    :param variable: daily value of Open-Meteo, for example temperature_2m_max
    :param start: first day as YYYY-MM-DD
    :param end: last day as YYYY-MM-DD
    :return: text
    """

    def ask(address, **query):
        answer = requests.get(address, params=query, timeout=40)
        answer.raise_for_status()
        return answer.json()

    town, _, country = (part.strip() for part in place.partition(","))
    found = ask("https://geocoding-api.open-meteo.com/v1/search", name=town, count=10).get("results") or []
    found = [
        f for f in found if country.lower() in f"{f.get('country')} {f.get('admin1')} {f.get('country_code')}".lower()
    ]
    if not found:
        return f"No place called {place} was found."
    spot = found[0]
    where = {"latitude": spot["latitude"], "longitude": spot["longitude"], "timezone": "auto", "daily": variable}
    first, last, now = pd.Timestamp(start), pd.Timestamp(end), pd.Timestamp.now().normalize()
    text = [f"{variable} in {spot['name']}, {spot.get('admin1')}, {spot.get('country')}"]

    archive = "https://archive-api.open-meteo.com/v1/archive"
    if first < now:
        until = min(last, now - pd.Timedelta(days=1))
        days = ask(archive, **where, start_date=f"{first:%Y-%m-%d}", end_date=f"{until:%Y-%m-%d}")["daily"]
        text.append("Already measured (from a weather model, stations can differ):")
        text += [f"{day}: {value}" for day, value in zip(days["time"], days[variable])]
    if last >= now:
        days = ask("https://ensemble-api.open-meteo.com/v1/ensemble", **where, models="gfs05", forecast_days=16)[
            "daily"
        ]
        rows = (
            pd.DataFrame(days)
            .set_index("time")
            .loc[f"{max(first, now):%Y-%m-%d}" : f"{last:%Y-%m-%d}"]
            .dropna(how="all")
        )
        if len(rows):
            text.append("Forecast, one line for each day with all members sorted (real weather varies a little more):")
            text += [f"{day}: {', '.join(f'{v:g}' for v in sorted(row.dropna()))}" for day, row in rows.iterrows()]
            text.append("Sum over these days for each member: " + ", ".join(f"{v:.1f}" for v in sorted(rows.sum())))
            text.append("Highest day for each member: " + ", ".join(f"{v:g}" for v in sorted(rows.max())))
            text.append("Lowest day for each member: " + ", ".join(f"{v:g}" for v in sorted(rows.min())))
    text.append("The same days in the last ten years, as sum, highest and lowest day:")
    old = ask(archive, **where, start_date=f"{first.year - 11}-01-01", end_date=f"{first.year - 1}-12-31")["daily"]
    old = pd.Series(old[variable], pd.to_datetime(old["time"]), dtype=float)
    for back in range(1, 11):
        shift = pd.DateOffset(years=back)
        part = old[first - shift : last - shift]
        if len(part):
            text.append(f"{first.year - back}: {part.sum():.1f}, {part.max():g}, {part.min():g}")
    return "\n".join(text)


DAY = {"type": "string", "description": "YYYY-MM-DD"}
TOOLS = {
    "get_series": (
        series,
        {
            "description": "Daily values of a market price (yahoo) or an economic series (fred), and how far it usually "
            "moves until a future day. Use it for every question about a price, a rate or an official statistic.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "source": {"type": "string", "enum": ["yahoo", "fred"]},
                    "symbol": {
                        "type": "string",
                        "description": "for example NVDA, ^GSPC, CL=F, EURUSD=X, BTC-USD or DGS10",
                    },
                    "end": {**DAY, "description": "day of the value that decides the question, as YYYY-MM-DD"},
                },
                "required": ["source", "symbol", "end"],
            },
        },
    ),
    "get_weather": (
        weather,
        {
            "description": "Daily weather of a place: measured days, a forecast with about 30 members for up to 16 days, "
            "and the same days in the last ten years. Use it for every question about weather.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "place": {"type": "string", "description": "town, country"},
                    "variable": {
                        "type": "string",
                        "enum": [
                            "temperature_2m_max",
                            "temperature_2m_min",
                            "temperature_2m_mean",
                            "precipitation_sum",
                            "snowfall_sum",
                            "wind_speed_10m_max",
                            "wind_gusts_10m_max",
                        ],
                    },
                    "start": DAY,
                    "end": DAY,
                },
                "required": ["place", "variable", "start", "end"],
            },
        },
    ),
    "get_table": (
        table,
        {
            "description": "Read the tables of a web page, or a CSV, JSON or Excel file, completely and without mistakes "
            "from copying. Without a number it lists the tables of the page. With column and steps it also counts how far "
            "the numbers moved over that many rows. Use it whenever a source shows its data as a table or offers a "
            "download, for example Wikipedia, box office, polls, sports or statistics offices.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "url": {"type": "string"},
                    "number": {"type": "integer", "description": "which table, from the list"},
                    "find": {"type": "string", "description": "only show rows that contain this text"},
                    "column": {"type": "string", "description": "exact name of a column with numbers"},
                    "steps": {"type": "integer", "description": "rows between the last known value and the answer"},
                },
                "required": ["url"],
            },
        },
    ),
    "get_markets": (
        markets,
        {
            "description": "Prices of open prediction markets (Polymarket, Kalshi, Manifold) about an event. Use it for "
            "elections, politics, central banks, sports, awards, company news and other public events.",
            "input_schema": {
                "type": "object",
                "properties": {"words": {"type": "string", "description": "two to four words about the event"}},
                "required": ["words"],
            },
        },
    ),
}


def run(name, values):
    """
    Answer a tool call of a forecaster.

    :param name: name of the tool
    :param values: dict of arguments
    :return: text, also when something went wrong
    """
    try:
        return TOOLS[name][0](**values)
    except (OSError, LookupError, ValueError, TypeError, AttributeError, BadZipFile) as error:
        return f"This did not work ({type(error).__name__}: {str(error)[:200]}). Check the arguments or search the web."
