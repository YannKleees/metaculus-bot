"""Statistics for questions about prices and economic series: what usually happens over the same number of days."""

import io

import anthropic
import numpy as np
import pandas as pd
import requests

LEVELS = (1, 5, 10, 20, 40, 50, 60, 80, 90, 95, 99)
AGENT = {"User-Agent": "Mozilla/5.0"}
SCHEMA = {
    "type": "object",
    "properties": {
        "source": {"type": "string", "enum": ["yahoo", "fred", "none"]},
        "symbol": {"type": "string"},
        "end": {"type": "string"},
    },
    "required": ["source", "symbol", "end"],
    "additionalProperties": False,
}
FIND = """Today is {today}. Does the answer to this question depend directly on the future value of one market price or one
FRED series?
If so, give the source (yahoo or fred), its exact symbol (for example NVDA, ^GSPC, CL=F, EURUSD=X, BTC-USD, DGS10)
and the date of the value that decides the question as YYYY-MM-DD. If not, or if you are unsure, answer none.

{text}"""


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
            if past.index[-300:].dayofweek.max() > 4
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


def anchor(mind, text):
    """
    Statistical starting point for a question.

    :param mind: Mind
    :param text: full text of the question
    :return: text for the prompt, empty when no series fits
    """
    try:
        plan = mind.ask(
            "claude-haiku-5-5",
            FIND.format(text=text, today=f"{pd.Timestamp.now():%Y-%m-%d}"),
            SCHEMA,
            effort="low",
            tokens=3000,
        )
        if plan["source"] == "none":
            return ""
        past, end = history(plan["source"], plan["symbol"]), pd.Timestamp(plan["end"])
        if end <= past.index[-1]:
            return ""
        levels, steps = spread(past, end)
    except (requests.RequestException, KeyError, ValueError, TypeError, IndexError, anthropic.APIError) as error:
        print("no statistics:", type(error).__name__)
        return ""  # the forecasters can work without it
    print("statistics found")
    last = "\n".join(f"{day:%Y-%m-%d}: {v:.6g}" for day, v in past.tail(8).items())
    rows = "\n".join(f"{k}%: {v:.6g}" for k, v in levels.items())
    return f"""

STATISTICS for {plan["symbol"]} from {plan["source"]}, computed by a program and not by a language model.
Last values:
{last}
If nothing special happens, the value on {end:%Y-%m-%d} ({steps} steps ahead) has these percentiles:
{rows}
They come from past moves over the same time, scaled to the recent swings. Check that this is the right series.
Markets are hard to beat: leave these numbers only for a concrete reason, such as a scheduled event before the end."""
