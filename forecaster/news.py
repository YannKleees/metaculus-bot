"""A second search engine beside the one of Claude, so that one missed article does not mislead both forecasters."""

import datetime
import os

import requests

ROOM = 10_000  # characters of an answer


def ready():
    """
    :return: whether there is a key for Tavily
    """
    return bool(os.environ.get("TAVILY_API_KEY", "").strip())


def news(words, days=30, topic="news"):
    """
    Search with Tavily. One search costs one credit, 1000 are free every month.

    :param words: what to search for
    :param days: how old the pages may be
    :param topic: news or general
    :return: text with date, title, address and the best passages of each page
    """
    start = datetime.datetime.now(datetime.UTC).date() - datetime.timedelta(days=days)
    answer = requests.post(
        "https://api.tavily.com/search",
        headers={"Authorization": f"Bearer {os.environ['TAVILY_API_KEY'].strip()}"},
        json={"query": words, "topic": topic, "start_date": str(start), "max_results": 8},
        timeout=30,
    )
    if answer.status_code in (401, 432, 433):
        return "This search engine is not available now. Do not try it again, search the web instead."
    answer.raise_for_status()
    found = [
        f"{page.get('published_date') or 'no date'} | {page['title']}\n{page['url']}\n{page['content']}"
        for page in answer.json()["results"]
    ]
    return "\n\n".join(found)[:ROOM] or "Nothing found. Try other words or more days."
