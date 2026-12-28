"""Data the forecasters can ask for: prices, economic series and weather, each with what usually happens."""

import io
import json

import numpy as np
import pandas as pd
import requests

from . import news
from .markets import markets
from .pages import load, table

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
    if len(past) < 40:
        return f"{text}\n\nToo new for percentiles. Compare it with similar companies and give a wide range."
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
    until = min(pd.Timestamp(first.year - 1, 12, 31), now - pd.Timedelta(days=2))
    old = ask(archive, **where, start_date=f"{first.year - 11}-01-01", end_date=f"{until:%Y-%m-%d}")["daily"]
    old = pd.Series(old[variable], pd.to_datetime(old["time"]), dtype=float)
    for back in range(1, 11):
        shift = pd.DateOffset(years=back)
        part = old[first - shift : last - shift]
        if len(part):
            text.append(f"{first.year - back}: {part.sum():.1f}, {part.max():g}, {part.min():g}")
    return "\n".join(text)


def station(code, start, end):
    """
    Values that a weather station reported, and the same days of earlier years.

    :param code: ICAO code of the airport, for example KMSP
    :param start: first day as YYYY-MM-DD
    :param end: last day as YYYY-MM-DD
    :return: text
    """
    first, last, now = pd.Timestamp(start), pd.Timestamp(end), pd.Timestamp.now().normalize()
    if code[0] == "K":
        query = {"sid": code, "sdate": f"{now.year - 31}-01-01", "edate": f"{now:%Y-%m-%d}"}
        query["elems"] = "maxt,mint,pcpn,snow,snwd"
        rows = json.loads(load(f"https://data.rcc-acis.org/StnData?params={json.dumps(query)}")[0])["data"]
        df = pd.DataFrame(rows, columns=["day", "high F", "low F", "rain in", "snow in", "snow depth in"])
    else:
        home = "https://mesonet.agron.iastate.edu"
        net = json.loads(load(f"{home}/api/1/station/{code}.json")[0])["data"][0]["network"]
        address = f"{home}/cgi-bin/request/daily.py?network={net}&stations={code}&sts={now.year - 15}-01-01"
        body = load(f"{address}&ets={now:%Y-%m-%d}&var=max_temp_f&var=min_temp_f&var=precip_in&format=json")[0]
        df = pd.DataFrame(json.loads(body))[["day", "max_temp_f", "min_temp_f", "precip_in"]]
    df = df.set_index(pd.to_datetime(df.pop("day")))
    text = [f"{code}, T is a trace, M is missing. Last 15 days:", df.tail(15).to_csv(), "The same days before:"]
    for back in range(1, now.year - df.index[0].year + 1):
        shift = pd.DateOffset(years=back)
        text.append(df[first - shift : last - shift].to_csv(header=False).strip())
    return "\n".join(text)[:12000]


TESTED = """Tested addresses, change the ids and dates:
Deribit settlement: https://www.deribit.com/api/v2/public/get_delivery_prices?index_name=btc_usd&count=100
Coinbase (time, low, high, open, close): https://api.exchange.coinbase.com/products/BTC-USD/candles?granularity=86400
Bitcoin ETF flows: https://farside.co.uk/bitcoin-etf-flow-all-data/
Crypto fear and greed: https://api.alternative.me/fng/?limit=400
Argentina: https://api.argentinadatos.com/v1/cotizaciones/dolares/blue and /v1/finanzas/indices/riesgo-pais
Brazil IPCA (433), IPCA-15 (7478): https://api.bcb.gov.br/dados/serie/bcdata.sgs.433/dados/ultimos/20?formato=json
UK monthly GDP: https://www.ons.gov.uk/generator?format=csv&uri=/economy/grossdomesticproductgdp/timeseries/ecyx/mgdp
US 30 year auctions: https://www.treasurydirect.gov/TA_WS/securities/search?type=Bond&format=json
Buoys: https://www.ndbc.noaa.gov/data/realtime2/46026.txt
Earthquakes: https://earthquake.usgs.gov/fdsnws/event/1/query?format=csv&minmagnitude=4&starttime=2026-01-01 (also latitude, longitude, maxradiuskm)
Kp index with forecast: https://services.swpc.noaa.gov/products/noaa-planetary-k-index-forecast.json
Sunspots: https://www.sidc.be/SILSO/DATA/EISN/EISN_current.csv
Rocket launches: https://ll.thespacedevs.com/2.2.0/launch/previous/?limit=100
Ship traffic in Hormuz: https://hormuz.now/api/daily.csv
Public Telegram channels with search: https://t.me/s/GeneralStaffZSU?q=word, also kpszsu (air force) and Ukrenergo"""

DAY = {"type": "string", "description": "YYYY-MM-DD"}
TOOLS = {
    "get_station": (
        station,
        {
            "description": "Daily values that a weather station really reported, with the same days of many earlier years. "
            "Use it together with get_weather when a question names an airport or a station. In the United States with rain "
            "and snow, elsewhere only temperature. For temperature the source of the question may use Celsius.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "ICAO code, for example KMSP, MPTO or KNYC (Central Park)",
                    },
                    "start": DAY,
                    "end": DAY,
                },
                "required": ["code", "start", "end"],
            },
        },
    ),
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
            "download, for example Wikipedia, box office, polls, sports or statistics offices. A PDF or a page without a "
            "table is returned as text, and find then shows the lines around a word.\n" + TESTED,
            "input_schema": {
                "type": "object",
                "properties": {
                    "url": {"type": "string"},
                    "number": {"type": "integer", "description": "which table, from the list"},
                    "find": {"type": "string", "description": "only show rows that contain this text"},
                    "column": {"type": "string", "description": "exact name of a column with numbers"},
                    "steps": {"type": "integer", "description": "rows between the last known value and the answer"},
                    "browser": {
                        "type": "boolean",
                        "description": "open the page in a real browser, only when numbers are missing without it",
                    },
                },
                "required": ["url"],
            },
        },
    ),
    "get_markets": (
        markets,
        {
            "description": "Prices of open prediction markets (Polymarket, Kalshi, Manifold) about an event. Use it for "
            "elections, politics, central banks, sports (search for both teams), awards, company news and other public events.",
            "input_schema": {
                "type": "object",
                "properties": {"words": {"type": "string", "description": "two to four words about the event"}},
                "required": ["words"],
            },
        },
    ),
}

if news.ready():
    TOOLS["get_news"] = (
        news.news,
        {
            "description": "A second search engine with its own index. Use it once or twice for each question, after your own "
            "web search, to find recent articles that you missed. Never more than five times. Open the page itself "
            "before you rely on a number.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "words": {"type": "string", "description": "a short query, like for a search engine"},
                    "days": {"type": "integer", "description": "how old the pages may be, 30 without it"},
                    "topic": {"type": "string", "enum": ["news", "general"], "description": "news without it"},
                },
                "required": ["words"],
            },
        },
    )


def run(name, values):
    """
    Answer a tool call of a forecaster.

    :param name: name of the tool
    :param values: dict of arguments
    :return: text, also when something went wrong
    """
    try:
        return TOOLS[name][0](**values)
    except Exception as error:  # noqa: BLE001, nothing may stop the run
        return f"This did not work ({type(error).__name__}: {str(error)[:200]}). Check the arguments or search the web."
