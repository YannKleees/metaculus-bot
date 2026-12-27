"""Learn from resolved questions, slowly enough that luck in one round changes little."""

import json
from pathlib import Path
from statistics import NormalDist

import numpy as np

from . import shape

FILE = Path(__file__).parent.parent / "results" / "results.json"
START = 1.15  # language models give ranges that are too narrow, so they are widened from the beginning
WEIGHT = 60  # the start counts as much as this many resolved questions


def past():
    """
    :return: list of resolved questions, as score.py saved them
    """
    try:
        return json.loads(FILE.read_text())["questions"]
    except (OSError, ValueError, KeyError):
        return []


def surprise(question):
    """
    How far the result was from the middle of the own range, in standard steps. Zero is the middle, 1.6 the edge of 5%.

    :param question: resolved numeric, discrete or date question with the forecast of the bot
    :return: number between -2.4 and 2.4, or None for other questions
    """
    if question["type"] not in ("numeric", "discrete", "date"):
        return None
    cdf, x, result = question["my_forecasts"]["latest"]["forecast_values"], shape.grid(question), question["resolution"]
    if result == "below_lower_bound":
        share = cdf[0] / 2
    elif result == "above_upper_bound":
        share = (1 + cdf[-1]) / 2
    elif question["type"] == "date":
        share = np.interp(np.datetime64(str(result)[:19]).astype("datetime64[s]").astype(float) / 86400, x, cdf)
    else:
        share = np.interp(float(result), x, cdf)
    return round(NormalDist().inv_cdf(float(np.clip(share, 0.008, 0.992))), 3)


def width(rows=None):
    """
    How much ranges are widened. Results that were often far outside make it larger, results always near the middle smaller.

    :param rows: resolved questions, the saved ones when missing
    :return: factor between 1 and 1.5
    """
    steps = [r["surprise"] for r in (past() if rows is None else rows) if r.get("surprise") is not None]
    square = (sum(s * s for s in steps) + WEIGHT) / (len(steps) + WEIGHT)
    return float(np.clip(START * square**0.5, 1, 1.5))
