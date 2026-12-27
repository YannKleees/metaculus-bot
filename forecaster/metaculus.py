"""Read questions from Metaculus and send forecasts."""

import os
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
