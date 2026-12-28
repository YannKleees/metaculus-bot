from types import SimpleNamespace

import pytest
import requests

from forecaster import data, news


def reply(monkeypatch, status, results=()):
    asked = {}

    def post(url, **more):
        asked.update(more, url=url)
        answer = requests.Response()
        answer.status_code = status
        answer.json = lambda: {"results": list(results)}
        return answer

    monkeypatch.setattr(news, "requests", SimpleNamespace(post=post))
    monkeypatch.setenv("TAVILY_API_KEY", "secret\n")
    return asked


def test_shows_date_title_and_address(monkeypatch):
    page = {"title": "Strike ends", "url": "https://a.org", "content": "It is over.", "published_date": "2026-12-27"}
    asked = reply(monkeypatch, 200, [page, {**page, "published_date": None}])
    text = news.news("strike", days=7)
    assert "2026-12-27 | Strike ends\nhttps://a.org\nIt is over." in text
    assert "no date" in text
    assert asked["headers"]["Authorization"] == "Bearer secret"


@pytest.mark.parametrize("status", [401, 432, 433])
def test_stops_when_credits_or_key_are_gone(monkeypatch, status):
    reply(monkeypatch, status)
    assert "Do not try it again" in news.news("strike")


def test_an_outage_does_not_stop_the_run(monkeypatch):
    reply(monkeypatch, 500)
    monkeypatch.setitem(data.TOOLS, "get_news", (news.news, {}))
    text = data.run("get_news", {"words": "strike"})
    assert "did not work" in text and "secret" not in text


def test_no_key_no_tool(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "")
    assert not news.ready()
