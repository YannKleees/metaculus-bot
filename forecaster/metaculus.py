"""Read questions from Metaculus and send forecasts."""

import math
import os
import re
import time
from datetime import UTC, datetime

import requests

API = "https://www.metaculus.com/api"
KINDS = ("binary", "multiple_choice", "numeric", "discrete", "date")


def call(method, path, **more):
    """
    Call the API with the token of the bot.

    :param method: GET or POST
    :param path: address after /api
    :param more: arguments for requests
    :return: decoded answer
    """
    head = {"Authorization": f"Token {os.environ['METACULUS_TOKEN']}"}
    for again in (5, 20, 0) if method == "GET" else (0,):
        answer = requests.request(method, API + path, headers=head, timeout=60, **more)
        if answer.status_code not in (429, 502, 503, 504) or not again:
            break
        time.sleep(again)
    if not answer.ok:
        raise RuntimeError(f"{path} answered {answer.status_code}: {answer.text[:300]}")
    return answer.json() if answer.text else {}


def waiting(tournament):
    """
    Open questions that have no forecast yet, the most urgent first.

    :param tournament: id or name in the address
    :return: list of posts
    """
    posts, offset = [], 0
    while True:
        page = call(
            "GET",
            "/posts/",
            params={
                "tournaments": tournament,
                "statuses": "open",
                "limit": 100,
                "offset": offset,
                "include_descriptions": "true",
            },
        )
        posts += page["results"]
        if len(page["results"]) < 100:  # "next" is filled in even after the last page
            break
        offset += 100
    now = datetime.now(UTC).isoformat()
    todo = [
        p
        for p in posts
        if p.get("question")
        and p["question"]["type"] in KINDS
        and (p["question"].get("spot_scoring_time") or "9") > now  # later forecasts do not count
    ]
    # The list does not show the forecasts of the bot, only the page of each post does.
    todo = [p for p in todo if not done(call("GET", f"/posts/{p['id']}/")["question"])]
    return sorted(todo, key=lambda p: p["question"].get("scheduled_close_time") or "")


def done(question):
    """
    :param question: question from the API
    :return: whether the bot has already answered
    """
    return bool((question.get("my_forecasts") or {}).get("latest"))


def send(post, forecast, comment):
    """
    Send forecast and private comment in one step, but never a second time.

    :param post: post of the question
    :param forecast: dict with the field of the question type
    :param comment: reasoning
    :return: whether something was sent
    """
    body = {
        "forecasts": [{"question": post["question"]["id"], **forecast}],
        "comments": [{"on_post": post["id"], "text": comment, "is_private": True, "included_forecast": True}],
    }
    for wait in (10, 30, 60, 0):
        try:
            if done(call("GET", f"/posts/{post['id']}/")["question"]):
                return wait != 10  # after a failed try, the first one did arrive
            call("POST", "/questions/bulk-forecast-comment/", json=body)
            return True
        except (RuntimeError, OSError):
            if not wait:
                raise
            time.sleep(wait)


def words(title):
    """
    :param title: title of a question
    :return: set of its longer words and numbers
    """
    return {w for w in re.findall(r"\w+", title.lower()) if len(w) > 3} - {
        *(
            [
                "will",
                "have",
                "been",
                "what",
                "many",
                "much",
                "than",
                "more",
                "less",
                "that",
                "this",
                "with",
                "from",
                "before",
                "after",
                "between",
                "least",
                "most",
            ]
        ),
        *(
            [
                "january",
                "december",
                "2026",
                "2027",
                "according",
                "value",
                "reported",
                "number",
                "total",
                "highest",
                "lowest",
                "close",
                "according",
            ]
        ),
    }


def similar(title, rows, most=3):
    """
    Rows whose titles share the most and the rarest words with a title.

    :param title: title of the new question
    :param rows: dicts with a title
    :param most: highest number of rows
    :return: the closest rows, or none
    """
    seen, want = [words(r["title"]) for r in rows], words(title)
    rare = {w: math.log((len(rows) + 1) / sum(w in s for s in [*seen, want])) for w in set(want).union(*seen)}
    near = [(sum(rare[w] for w in want & s), r) for s, r in zip(seen, rows)]
    limit = max(4, 0.35 * sum(rare[w] for w in want))
    return [r for score, r in sorted(near, key=lambda n: -n[0]) if score > limit][:most]


def related(post, tournament, most=3):
    """
    Questions of the same tournament about the same thing that the bot has already answered.

    :param post: post of the new question
    :param tournament: id or name
    :param most: highest number of questions
    :return: list of posts with the forecast of the bot
    """
    posts = call(
        "GET", "/posts/", params={"tournaments": tournament, "statuses": ["open", "closed", "resolved"], "limit": 100}
    )["results"]
    near = similar(post["title"], [p for p in posts if p["id"] != post["id"]], most)
    return [p for p in (call("GET", f"/posts/{p['id']}/") for p in near) if p.get("question") and done(p["question"])]
