"""Find prediction markets about an event."""

import json
import re
import time

import requests

SKIP = {
    "a",
    "an",
    "and",
    "any",
    "at",
    "be",
    "before",
    "by",
    "does",
    "for",
    "from",
    "how",
    "in",
    "is",
    "it",
    "many",
    "much",
    "of",
    "on",
    "or",
    "than",
    "that",
    "the",
    "this",
    "to",
    "what",
    "when",
    "which",
    "who",
    "will",
    "with",
}


def ask(url, **query):
    """
    :param url: address
    :param query: parameters
    :return: decoded answer
    """
    for wait in (1, 3, 8, 0):
        answer = requests.get(url, params=query, timeout=20, headers={"User-Agent": "metaculus-bot"})
        if answer.status_code != 429 or not wait:
            break
        time.sleep(wait)
    answer.raise_for_status()
    return answer.json()


def polymarket(words):
    """
    :param words: search text
    :return: list of lines
    """
    lines = []
    for event in ask("https://gamma-api.polymarket.com/public-search", q=words, limit_per_type=8).get("events") or []:
        if event.get("closed"):
            continue
        rows = []
        for m in event.get("markets") or []:
            if m.get("closed") or not m.get("outcomePrices") or float(m.get("volume") or 0) < 100:
                continue
            names, prices = json.loads(m["outcomes"]), json.loads(m["outcomePrices"])
            name = m.get("groupItemTitle") or m["question"]
            rows.append((float(prices[0]), f"  {name}: {names[0]} {float(prices[0]):.1%}"))
        rows.sort(reverse=True)
        if rows:
            lines.append(
                f"Polymarket: {event['title']} (until {str(event.get('endDate'))[:10]}, "
                f"{float(event.get('volume') or 0):,.0f} dollars traded)\n" + "\n".join(r for _, r in rows[:12])
            )
    return lines


def manifold(words):
    """
    :param words: search text
    :return: list of lines
    """
    found = ask("https://api.manifold.markets/v0/search-markets", term=words, filter="open", limit=8)
    return [
        f"Manifold (play money): {m['question']} {m['probability']:.0%}, {m.get('uniqueBettorCount', 0)} people"
        for m in found
        if m.get("probability") is not None and m.get("uniqueBettorCount", 0) >= 10
    ]


def kalshi(words, events=[]):  # noqa: B006, the list is kept on purpose so that it is only loaded once
    """
    Kalshi has no search, so all open events are loaded once and compared by their words.

    :param words: search text
    :param events: open events, filled by the first call
    :return: list of lines
    """
    address = "https://api.elections.kalshi.com/trade-api/v2/events"
    if not events:
        found, cursor = [], ""
        for _ in range(60):
            page = ask(address, status="open", limit=200, **({"cursor": cursor} if cursor else {}))
            found += page["events"]
            cursor = page.get("cursor")
            time.sleep(0.3)
            if not cursor:
                break
        events += found
    want = set(re.findall(r"\w+", words.lower())) - SKIP

    def score(event):
        return len(want & set(re.findall(r"\w+", f"{event['title']} {event.get('sub_title')}".lower())))

    best = [e for e in sorted(events, key=score, reverse=True)[:3] if score(e) >= max(2, len(want) / 2)]
    lines = []
    for event in best:
        rows = []
        for m in ask(f"{address}/{event['event_ticker']}").get("markets") or []:
            low, high = float(m.get("yes_bid_dollars") or 0), float(m.get("yes_ask_dollars") or 0)
            if high > 0 and high - low < 0.2:
                name = m.get("yes_sub_title") or m.get("title")
                rows.append(((low + high) / 2, f"  {name}: {(low + high) / 2:.1%} (until {m['close_time'][:10]})"))
        rows.sort(reverse=True)
        if rows:
            lines.append(
                f"Kalshi: {event['title']} {event.get('sub_title') or ''}\n" + "\n".join(r for _, r in rows[:12])
            )
    return lines


def markets(words):
    """
    Markets of three sites. One that does not answer is only named.

    :param words: a few words about the event
    :return: text
    """
    lines = []
    for site in (polymarket, kalshi, manifold):
        try:
            lines += site(words)
        except (requests.RequestException, KeyError, ValueError, TypeError) as error:
            lines.append(
                f"{site.__name__} did not answer ({type(error).__name__} {getattr(getattr(error, 'response', None), 'status_code', '')})."
            )
    head = (
        "Check whether a market has the same rules and the same day as the question before you use it. Real money and "
        "much trade make a price strong evidence, play money and little trade make it weak.\n"
    )
    return (head + "\n".join(lines))[:9000] if lines else "No market found. Try fewer or other words."
