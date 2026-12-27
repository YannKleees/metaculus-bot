"""Turn percentiles into the distribution that Metaculus accepts."""

import numpy as np

SPREAD = 0.03  # share of probability spread evenly over the whole range, so a surprise is never fatal


def grid(question):
    """
    Values that belong to the points of the distribution. Dates are days since 1970.

    :param question: question from the API
    :return: array of n + 1 values, n is 200 for numeric questions
    """
    scale = question["scaling"]
    if question.get("type") == "date":
        size = scale.get("inbound_outcome_count") or 200
        return np.linspace(scale["range_min"], scale["range_max"], size + 1) / 86400
    if scale.get("continuous_range"):
        return np.array(scale["continuous_range"], float)
    n = scale.get("inbound_outcome_count") or 200
    low, high, zero = scale["range_min"], scale["range_max"], scale.get("zero_point")
    share = np.arange(n + 1) / n
    if zero is None:
        return low + (high - low) * share
    ratio = (high - zero) / (low - zero)
    return low + (high - low) * (ratio**share - 1) / (ratio - 1)


def curve(percentiles, x):
    """
    Chance to stay at or below each value.

    :param percentiles: dict from percent to value, for example {10: 3.2, 50: 4.0, 90: 5.1}
    :param x: values of the grid
    :return: array between 0 and 1
    """
    p = np.array(sorted(percentiles), float) / 100
    v = np.maximum.accumulate([float(percentiles[k]) for k in sorted(percentiles)])
    width = max(v[-1] - v[0], 1e-9 * max(1, abs(v[-1])))
    v = v + np.arange(len(v)) * width * 1e-7
    below, above = v[0] - max(v[1] - v[0], width / 20) * 2, v[-1] + max(v[-1] - v[-2], width / 20) * 2
    return np.interp(x, np.r_[below, v, above], np.r_[0, p, 1])


def valid(cdf, open_low, open_high):
    """
    Respect the limits of the server: a minimum and a maximum step, fixed ends at closed bounds.

    :param cdf: chance to stay at or below each point of the grid
    :param open_low: whether the answer can be below the range
    :param open_high: whether the answer can be above the range
    :return: list ready to send
    """
    n = len(cdf) - 1
    first = np.clip(cdf[0], 0.002, 0.9) if open_low else 0.0
    last = np.clip(cdf[-1], first + 0.05, 0.998) if open_high else 1.0
    steps = np.diff(np.r_[first, np.clip(cdf[1:-1], first, last), last])
    room = last - first
    share = max(SPREAD, 0.012 / room)  # the server wants at least 0.01 spread evenly
    steps = (1 - share) * steps + share * room / n
    top = 0.19 * 200 / n
    for _ in range(100):
        over = steps > top
        if not over.any():
            break
        extra = (steps[over] - top).sum()
        steps[over] = top
        free = steps < top
        steps[free] += extra * steps[free] / steps[free].sum()
    out = first + np.r_[0, np.cumsum(steps)]
    out[-1] = last
    return [round(float(v), 10) for v in out]


def numeric(question, answers):
    """
    Average the distributions of several forecasters.

    :param question: question from the API
    :param answers: list of percentiles, one dict for each forecaster
    :return: list for the field continuous_cdf
    """
    x = grid(question)
    mean = np.mean([curve(a, x) for a in answers], axis=0)
    return valid(mean, question["open_lower_bound"], question["open_upper_bound"])


def counts(question, answers):
    """
    Same for a discrete question with few outcomes, where every outcome gets its own chance.

    :param question: question from the API
    :param answers: list of chances in the order of ``outcomes``
    :return: list for the field continuous_cdf
    """
    mean = np.mean([np.array(a) / sum(a) for a in answers], axis=0)
    total = np.cumsum(mean)
    if not question["open_lower_bound"]:
        total = np.r_[0, total]
    if question["open_upper_bound"]:
        total = total[:-1]
    return valid(total, question["open_lower_bound"], question["open_upper_bound"])


def outcomes(question):
    """
    Names of all outcomes of a discrete question, with one for each open end.

    :param question: question from the API
    :return: list of names
    """
    x = grid(question)
    names = [f"{v:g}" for v in (x[:-1] + x[1:]) / 2]
    if question["open_lower_bound"]:
        names = [f"less than {names[0]}"] + names
    if question["open_upper_bound"]:
        names += [f"more than {names[-1]}"]
    return names


def binary(chances):
    """
    Combine chances by their average log odds.

    :param chances: list between 0 and 1
    :return: chance between 0.02 and 0.98
    """
    p = np.clip(chances, 0.01, 0.99)
    odds = np.mean(np.log(p / (1 - p)))
    return round(float(np.clip(1 / (1 + np.exp(-odds)), 0.02, 0.98)), 4)


def options(answers):
    """
    Combine the chances of a multiple choice question.

    :param answers: list of lists, one chance for each option
    :return: list that adds up to 1, no option below 1%
    """
    p = np.mean([np.array(a) / sum(a) for a in answers], axis=0)
    low = min(0.01, 0.5 / len(p))
    p = low + (1 - low * len(p)) * p
    p = np.round(p / p.sum(), 6)
    p[p.argmax()] += 1 - p.sum()
    return [round(float(v), 6) for v in p]


def told(question):
    """
    The latest forecast of the bot in words.

    :param question: question from the API with the forecast of the bot
    :return: text
    """
    values = question["my_forecasts"]["latest"]["forecast_values"]
    if question["type"] == "binary":
        return f"{values[1]:.0%} yes"
    if question["type"] == "multiple_choice":
        return ", ".join(f"{name} {v:.0%}" for name, v in zip(question["options"], values) if v is not None)
    x = grid(question)
    points = {k: x[min(np.searchsorted(values, k / 100), len(x) - 1)] for k in (10, 50, 90)}
    if question["type"] == "date":
        points = {k: np.datetime64("1970-01-01") + np.timedelta64(int(v), "D") for k, v in points.items()}
    else:
        points = {k: f"{v:.5g}" for k, v in points.items()}
    return f"10%: {points[10]}, 50%: {points[50]}, 90%: {points[90]} {question.get('unit') or ''}".strip()
