import json
import sys
import threading
from types import SimpleNamespace as Box

import numpy as np
import pandas as pd
import pytest
import requests

from forecaster import bot, data, learn, markets, metaculus, mind, pages, plan, score, shape, tools


def ask(kind="numeric", low=0.0, high=100.0, n=200, open_low=False, open_high=True, **more):
    scaling = {
        "range_min": low,
        "range_max": high,
        "zero_point": None,
        "inbound_outcome_count": n,
        "continuous_range": None,
    }
    return {
        "id": 7,
        "title": "Test?",
        "type": kind,
        "scaling": scaling,
        "open_lower_bound": open_low,
        "open_upper_bound": open_high,
        **more,
    }


def allowed(cdf, question):
    """The checks of the server."""
    n = question["scaling"]["inbound_outcome_count"]
    steps = np.diff(cdf)
    assert len(cdf) == n + 1
    assert steps.min() >= 0.01 / n - 1e-9
    assert steps.max() <= 0.2 * 200 / n + 1e-9
    assert cdf[0] >= 0.001 if question["open_lower_bound"] else cdf[0] == 0
    assert cdf[-1] <= 0.999 if question["open_upper_bound"] else cdf[-1] == 1


@pytest.mark.parametrize("open_low", [True, False])
@pytest.mark.parametrize("open_high", [True, False])
@pytest.mark.parametrize("middle,width", [(50, 10), (0.2, 0.1), (99.9, 3), (-40, 5), (400, 20), (50, 0), (50, 1e-6)])
def test_every_distribution_is_valid(open_low, open_high, middle, width):
    question = ask(open_low=open_low, open_high=open_high)
    levels = {k: middle + width * (k - 50) / 50 for k in data.LEVELS}
    allowed(shape.numeric(question, [levels, levels]), question)


def test_mass_near_a_closed_bound_stays():
    question = ask()
    cdf = shape.numeric(question, [dict(zip(data.LEVELS, np.linspace(0.1, 2.5, 11)))])
    assert cdf[5] > 0.8


def test_median_is_kept():
    question = ask()
    cdf = shape.numeric(question, [dict(zip(data.LEVELS, np.linspace(20, 60, 11)))])
    assert np.interp(0.5, cdf, shape.grid(question)) == pytest.approx(40, abs=1)


def test_logarithmic_grid():
    question = ask(low=1, high=1000)
    question["scaling"]["zero_point"] = 0
    x = shape.grid(question)
    assert (x[0], x[-1]) == pytest.approx((1, 1000))
    assert x[100] == pytest.approx(1000**0.5)


@pytest.mark.parametrize("open_low", [True, False])
@pytest.mark.parametrize("open_high", [True, False])
def test_discrete(open_low, open_high):
    question = ask("discrete", -0.5, 9.5, 10, open_low, open_high)
    names = shape.outcomes(question)
    assert len(names) == 10 + open_low + open_high
    assert names[open_low] == "0"
    chances = [1.0] * len(names)
    chances[3] = 89.0
    cdf = shape.counts(question, [chances])
    allowed(cdf, question)
    whole = np.diff(np.r_[0 if open_low else [], cdf, 1 if open_high else []])
    assert whole.argmax() == 3


def test_binary_and_options():
    assert shape.binary([0.5, 0.5]) == 0.5
    assert shape.binary([1, 1]) == 0.98
    assert shape.binary([0.1, 0.3]) == pytest.approx(0.1791, abs=1e-3)
    p = shape.options([[100, 0, 0], [80, 10, 10]])
    assert sum(p) == pytest.approx(1, abs=1e-9)
    assert min(p) >= 0.0099


def test_spread_is_honest():
    rng, inside = np.random.default_rng(1), []
    for _ in range(300):
        values = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, 510)))
        days = pd.bdate_range("2024-01-01", periods=510)
        levels, steps = data.spread(pd.Series(values[:500], days[:500]), days[-1])
        assert steps == 10
        inside.append(levels[10] < values[-1] < levels[90])
    assert 0.74 < np.mean(inside) < 0.86


class Fake:
    """A mind that always gives the same answers."""

    def __init__(self, *answers, cost=0.1):
        self.answers, self.spent, self.cost, self.calls = list(answers), 0, cost, 0

    def part(self):
        return self

    def ask(self, model, prompt, schema=None, **more):
        self.spent += self.cost
        self.calls += 1
        self.prompt = prompt
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return {"reasoning": "Because.", **answer}


def test_review_only_when_needed():
    question = ask("binary")
    fake = Fake({"percent": 40}, {"percent": 45}, {"percent": 99})
    result, comment = bot.forecast(fake, question)
    assert fake.calls == 2 and 0.40 < result["probability_yes"] < 0.45
    assert comment.count("Because.") == 2
    fake = Fake({"percent": 20}, {"percent": 60}, {"percent": 50})
    bot.forecast(fake, question)
    assert fake.calls == 3
    assert "You are the reviewer" in fake.prompt and "percent 60" in fake.prompt


def test_expensive_question_stops():
    fake = Fake({"percent": 20}, {"percent": 60}, {"percent": 40}, cost=2)
    bot.forecast(fake, ask("binary"))
    assert fake.calls == 1


def test_one_failure_is_survived():
    fake = Fake(ValueError("cut off"), *[{"percent": 30}] * 3)
    assert bot.forecast(fake, ask("binary"))[0]["probability_yes"] == pytest.approx(0.3)


def test_multiple_choice_and_numeric():
    question = ask("multiple_choice", options=["A", "B", "C"])
    result, _ = bot.forecast(Fake(*[{"o0": 70, "o1": 20, "o2": 10}] * 3), question)
    assert list(result["probability_yes_per_category"]) == ["A", "B", "C"]
    question = ask()
    answer = {f"p{k}": k / 2 + 10 for k in data.LEVELS}
    result, _ = bot.forecast(Fake(answer, answer, answer), question)
    allowed(result["continuous_cdf"], question)


def test_bad_numbers_are_refused():
    with pytest.raises(ValueError):
        bot.read(ask("binary"), {"reasoning": "", "percent": 140})
    with pytest.raises(ValueError):
        bot.read(ask(), {"reasoning": "", **{f"p{k}": -k for k in data.LEVELS}})


def post(number, answered=False, kind="binary"):
    return {
        "id": number,
        "question": {**ask(kind), "id": number * 10, "my_forecasts": {"latest": {} if not answered else {"x": 1}}},
    }


def test_answers_once(monkeypatch):
    sent, posts = [], {1: post(1), 2: post(2, True), 3: post(3, kind="conditional")}

    def call(method, path, **more):
        if path == "/posts/":
            hidden = [{**p, "question": {**p["question"], "my_forecasts": None}} for p in posts.values()]
            return {"results": hidden, "next": "always there"}  # like the real list
        if method == "GET":
            return posts[int(path.split("/")[2])]
        sent.append(more["json"])
        posts[1] = post(1, True)
        return {}

    monkeypatch.setattr(metaculus, "call", call)
    fake = Fake(*[{"percent": 30}] * 9)
    bot.once(fake, ["minibench"], False, {})
    bot.once(fake, ["minibench"], False, {})
    assert len(sent) == 1
    assert sent[0]["forecasts"][0]["question"] == 10
    assert sent[0]["comments"][0] == {
        "on_post": 1,
        "text": sent[0]["comments"][0]["text"],
        "is_private": True,
        "included_forecast": True,
    }


def test_too_late_is_skipped(monkeypatch):
    late, soon = post(1), post(2)
    late["question"]["spot_scoring_time"] = "2020-01-01T00:00:00Z"
    soon["question"]["spot_scoring_time"] = "2999-01-01T00:00:00Z"
    monkeypatch.setattr(metaculus, "call", lambda way, path, **k: soon if "2" in path else {"results": [late, soon]})
    assert [p["id"] for p in metaculus.waiting("minibench")] == [2]


def test_parts_count_for_the_whole_run(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    whole = mind.Mind(1)
    usage = Box(
        input_tokens=0,
        output_tokens=50000,
        cache_creation_input_tokens=0,
        cache_read_input_tokens=0,
        server_tool_use=None,
    )
    whole.part().pay("claude-opus-5-6", usage)
    assert whole.spent == pytest.approx(1)
    with pytest.raises(mind.Broke):
        whole.part().ask("claude-opus-5-6", "Hello")


def test_failed_question_is_not_paid_forever(monkeypatch):
    monkeypatch.setattr(metaculus, "waiting", lambda name: [post(1)])
    fake, failed = Fake(*[ValueError("no")] * 30), {}
    for _ in range(5):
        bot.once(fake, ["minibench"], False, failed)
    assert fake.calls == 6


def test_cost_and_limit(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    one = mind.Mind(0.05)
    usage = Box(
        input_tokens=1000,
        output_tokens=1000,
        cache_creation_input_tokens=0,
        cache_read_input_tokens=10000,
        server_tool_use=Box(web_search_requests=3),
    )
    one.pay("claude-opus-5-6", usage)
    assert one.spent == pytest.approx(0.004 + 0.02 + 0.002 + 0.03)
    with pytest.raises(mind.Broke):
        one.ask("claude-opus-5-6", "Hello")


def test_tools_never_break(monkeypatch):
    assert "did not work" in data.run("get_series", {"source": "yahoo"})
    assert "did not work" in data.run("nothing", {})
    days = pd.bdate_range("2025-01-01", periods=400)
    monkeypatch.setattr(data, "history", lambda *a: pd.Series(np.linspace(90, 110, 400), days))
    text = data.run(
        "get_series", {"source": "yahoo", "symbol": "X", "end": f"{days[-1] + pd.Timedelta(days=14):%Y-%m-%d}"}
    )
    assert "50%: 110" in text and "10 steps ahead" in text


def test_tool_calls_are_answered(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    usage = Box(
        input_tokens=1, output_tokens=1, cache_creation_input_tokens=0, cache_read_input_tokens=0, server_tool_use=None
    )
    call = Box(type="tool_use", id="a", name="get_series", input={"source": "yahoo"})
    done = Box(type="text", text='{"percent": 5}')
    replies = [
        Box(stop_reason="tool_use", content=[call], container=None, usage=usage),
        Box(stop_reason="end_turn", content=[done], container=None, usage=usage),
    ]
    seen = []

    class Stream:
        def __init__(self, **more):
            seen.append(list(more["messages"]))

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def __iter__(self):
            return iter([1, 2])

        def get_final_message(self):
            return replies.pop(0)

    one = mind.Mind(1)
    monkeypatch.setattr(one.client.messages, "stream", lambda **more: Stream(**more))
    assert one.ask("claude-opus-5-6", "Hi", {"type": "object"}, searches=2) == {"percent": 5}
    assert seen[1][2]["content"][0]["tool_use_id"] == "a"


def test_waiting_ends_after_the_last_page(monkeypatch):
    pages = []

    def call(method, path, params):
        pages.append(params["offset"])
        return {"results": [{"id": 1}] * (100 if params["offset"] == 0 else 3), "next": "always there"}

    monkeypatch.setattr(metaculus, "call", call)
    assert metaculus.waiting("minibench") == []
    assert pages == [0, 100]


def test_plan_and_credit_work_together(monkeypatch):
    first, second = Fake({"percent": 20}), Fake({"percent": 24}, {"percent": 90})
    monkeypatch.setattr(plan, "ready", lambda: True)
    monkeypatch.setattr(plan, "Plan", lambda: first)
    result, _ = bot.forecast(second, ask("binary"))
    assert 0.2 < result["probability_yes"] < 0.24
    assert (first.calls, second.calls) == (1, 1)


def test_plan_may_fail(monkeypatch):
    monkeypatch.setattr(plan, "ready", lambda: True)
    monkeypatch.setattr(plan, "Plan", lambda: Fake(ValueError("limit reached")))
    fake = Fake({"percent": 20}, {"percent": 22})
    bot.forecast(fake, ask("binary"))
    assert fake.calls == 2


def test_tools_for_claude_code():
    names = [t["name"] for t in tools.answer({"method": "tools/list"})["tools"]]
    assert names == ["python", "get_station", "get_series", "get_weather", "get_table", "get_markets"]
    ask = {"method": "tools/call", "params": {"name": "get_series", "arguments": {}}}
    assert "did not work" in tools.answer(ask)["content"][0]["text"]


def test_plan_goes_on_without_credit(monkeypatch):
    monkeypatch.setattr(plan, "ready", lambda: True)
    monkeypatch.setattr(plan, "Plan", lambda: Fake({"percent": 20}))
    result, _ = bot.forecast(Fake(*[mind.Broke("empty")] * 3, cost=0), ask("binary"))
    assert result["probability_yes"] == pytest.approx(0.2)


def test_date():
    question = ask("date", low=1653782400, high=1811462400)  # 29 May 2022 to 28 May 2027
    text = bot.describe(question)
    assert "2022-05-29 to 2027-05-28" in text
    days = ["2027-01-05", "2027-01-20", "2027-02-01", "2027-02-20", "2027-04-01", "2027-05-01", "2027-06-10"]
    days += ["2028-01-01", "2029-01-01", "2032-01-01", "2060-01-01"]
    answer = dict(zip([f"p{k}" for k in data.LEVELS], days))
    assert bot.schema(question)["properties"]["p50"] == {"type": "string"}
    result, _ = bot.forecast(Fake(answer, answer), question)
    cdf = result["continuous_cdf"]
    allowed(cdf, question)
    assert 0.5 < cdf[-1] < 0.6  # about 55% before the end of the range
    now = np.searchsorted(shape.grid(question), 20814)  # 27 December 2026
    assert cdf[now] < 0.03
    with pytest.raises(ValueError):
        bot.read(question, {**answer, "p1": "2030-01-01"})


def test_table_counts_moves(monkeypatch):
    rows = "\n".join(f"2020-01-{31 - i:02d},${1000 + 10 * (31 - i):,}".replace(",", ";", 1) for i in range(31))
    monkeypatch.setattr(pages, "load", lambda url: (f"Day;Sales\n{rows}".encode(), "text/csv"))
    text = data.run("get_table", {"url": "https://x.org/a.csv", "column": "Sales", "steps": 7})
    assert "31 rows" in text and "oldest first by Day" in text and "50%: 70" in text


def test_table_overview_and_size(monkeypatch):
    page = "<table><tr><th>A</th></tr><tr><td>1</td></tr></table>" * 2
    monkeypatch.setattr(pages, "load", lambda url: (page.encode(), "text/html"))
    assert "number of a table" in pages.table("https://x.org")
    many = json.dumps({"rows": [{"day": i, "value": i * i} for i in range(9000)]}).encode()
    monkeypatch.setattr(pages, "load", lambda url: (many, "application/json"))
    text = pages.table("https://x.org")
    assert len(text) <= pages.ROOM + 500 and "rows left out" in text and "8999,80982001" in text


def test_own_network_is_refused():
    for url in ("http://127.0.0.1/", "http://169.254.169.254/", "file:///etc/passwd"):
        assert "did not work" in data.run("get_table", {"url": url})


def test_market_that_fails_is_named(monkeypatch):
    def ask(url, **query):
        if "polymarket" not in url:
            raise requests.ConnectionError
        m = {"outcomes": '["Yes", "No"]', "outcomePrices": '["0.25", "0.75"]', "question": "Cut?", "volume": "5000"}
        return {"events": [{"title": "Fed", "endDate": "2027-01-29T00", "volume": 5000, "markets": [m]}]}

    monkeypatch.setattr(markets, "ask", ask)
    text = markets.markets("Fed cut")
    assert "Cut?: Yes 25.0%" in text and "manifold did not answer" in text


def claude(place, *messages):
    script = place / "claude"
    script.write_text(
        "import sys\nsys.stdin.read()\n" + "".join(f"print({json.dumps(m)!r}, flush=True)\n" for m in messages)
    )
    return [sys.executable, str(script)]


def test_plan_reads_the_answer(tmp_path):
    command = claude(tmp_path, {"type": "system"}, {"type": "result", "structured_output": {"percent": 5}})
    assert plan.follow(command, "Hello", tmp_path, {})["structured_output"] == {"percent": 5}


def test_plan_never_costs_extra(tmp_path, monkeypatch):
    monkeypatch.setattr(plan, "PAID", threading.Event())
    paid = {"type": "rate_limit_event", "rate_limit_info": {"status": "allowed", "isUsingOverage": True}}
    command = claude(tmp_path, paid, {"type": "result", "structured_output": {"percent": 5}})
    with pytest.raises(ValueError, match="extra money"):
        plan.follow(command, "Hello", tmp_path, {})
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "x")
    assert not plan.ready()


def test_page_without_a_table_is_no_problem(monkeypatch):
    monkeypatch.setattr(pages, "load", lambda url: (b"<html><p>No numbers here</p></html>", "text/html"))
    text = data.run("get_table", {"url": "https://x.org"})
    assert "No table" in text and "No numbers here" in text


def test_seconds_since_1970_are_dates(monkeypatch):
    rows = [[1798329600 - 86400 * i, 100 - i] for i in range(40)]  # newest first, rising
    monkeypatch.setattr(pages, "load", lambda url: (json.dumps(rows).encode(), "application/json"))
    assert "went up in 100%" in pages.table("https://x.org", column="1", steps=1)


def test_nothing_unexpected_stops_the_run(monkeypatch):
    monkeypatch.setattr(metaculus, "waiting", lambda name: [post(1), post(2)])
    failed = {}
    bot.once(Fake(*[ImportError("missing")] * 9), ["minibench"], False, failed)
    assert failed == {1: 1, 2: 1}


def test_forecast_survives_a_broken_connection(monkeypatch):
    sent, broken = [], [requests.ConnectionError("reset"), RuntimeError("answered 504")]

    def call(method, path, **more):
        if method == "GET":
            return post(1, answered=bool(sent))
        if broken:
            error = broken.pop(0)
            if not broken:
                sent.append(1)  # the second one arrives although the server answers with an error
            raise error
        raise AssertionError("sent twice")

    monkeypatch.setattr(metaculus, "call", call)
    monkeypatch.setattr(metaculus.time, "sleep", lambda s: None)
    assert metaculus.send(post(1), {"probability_yes": 0.3}, "Because.")
    assert len(sent) == 1


def test_too_little_time_left(monkeypatch):
    soon = post(1)
    soon["question"]["scheduled_close_time"] = "2020-01-01T00:00:00Z"
    fake = Fake({"percent": 30})
    bot.answer(fake, "minibench", soon, False, {})
    assert fake.calls == 0


def test_options_in_another_order():
    question = ask("multiple_choice", options=["A", "B", "C"])
    assert bot.read(question, {"reasoning": "", "o2": 70, "o0": 10, "o1": 20}) == [10, 20, 70]


def test_paid_answer_is_sent_when_the_money_is_gone():
    fake = Fake({"percent": 30}, mind.Broke("spent"))
    assert bot.forecast(fake, ask("binary"))[0]["probability_yes"] == pytest.approx(0.3)


def test_browser_only_when_asked(monkeypatch):
    monkeypatch.setattr(pages, "load", lambda url: (b"<p>empty</p>", "text/html"))
    monkeypatch.setattr(pages, "browse", lambda url: b"<table><tr><th>A</th></tr><tr><td>7</td></tr></table>")
    assert "7" not in pages.table("https://x.org")
    assert "7" in pages.table("https://x.org", browser=True)


def told(kind, values, **more):
    return shape.told({**ask(kind, **more), "my_forecasts": {"latest": {"forecast_values": values}}})


def test_forecasts_in_words():
    assert told("binary", [0.28, 0.72]) == "72% yes"
    assert told("multiple_choice", [0.7, 0.3], options=["A", "B"]) == "A 70%, B 30%"
    assert told("numeric", list(np.linspace(0, 1, 201))) == "10%: 10, 50%: 50, 90%: 90"


def test_related_questions_reach_the_agents(monkeypatch):
    titles = [
        "Snow depth at Minneapolis airport on Friday?",
        "Snowfall at Minneapolis airport on Friday?",
        "Gold price?",
    ]
    titles += [f"Something else number{i} entirely{i}?" for i in range(9)]
    posts = [{**post(i, True), "title": title} for i, title in enumerate(titles)]
    for p in posts:
        p["question"]["my_forecasts"]["latest"] = {"forecast_values": [0.2, 0.8]}

    def call(method, path, params=None):
        return {"results": posts} if path == "/posts/" else posts[int(path.split("/")[2])]

    monkeypatch.setattr(metaculus, "call", call)
    text = bot.memory("minibench", posts[0])
    assert "Snowfall at Minneapolis" in text and "80% yes" in text and "Gold" not in text
    fake = Fake({"percent": 30}, {"percent": 30})
    bot.forecast(fake, posts[0]["question"], text)
    assert "Snowfall at Minneapolis" in fake.prompt
    monkeypatch.setattr(metaculus, "call", lambda *a, **k: 1 / 0)
    assert bot.memory("minibench", posts[0]) == ""


def test_results_only_show_resolved_questions(monkeypatch, tmp_path):
    q = {**ask("binary"), "resolution": "yes", "my_forecasts": {"latest": {"forecast_values": [0.2, 0.8]}}}
    q["my_forecasts"]["score_data"] = {"spot_peer_score": 12.34}
    asked = []

    def call(method, path, params=None):
        asked.append(params)
        if path == "/posts/":
            return {"results": [{"id": 5, "title": "Snow?"}] if params["tournaments"] == 33234 else []}
        if path.startswith("/leaderboards"):
            return {"entries": [{"user": {"username": score.BOT}, "rank": 3, "score": 12.3}], "finalized": False}
        return {"id": 33234} if "projects" in path else {"question": q}

    monkeypatch.setattr(metaculus, "call", call)
    monkeypatch.setattr(score, "PLACE", tmp_path / "results")
    score.main()
    text = (tmp_path / "results/README.md").read_text()
    assert "| 12.3 | Snow? | 80% yes | yes |" in text and "rank 3 of 1, 12 points, not final" in text
    assert {a["statuses"] for a in asked if a} == {"resolved"}


def test_width_learns_slowly():
    assert learn.width([]) == pytest.approx(1.15)
    assert learn.width([{"surprise": None}] * 50) == pytest.approx(1.15)
    rng = np.random.default_rng(0)
    good = [{"surprise": s} for s in rng.normal(size=400)]
    narrow = [{"surprise": s} for s in np.clip(1.5 * rng.normal(size=400), -2.4, 2.4)]
    assert 1.05 < learn.width(good) < 1.25
    assert learn.width(narrow) > 1.35
    assert learn.width(narrow[:5]) < 1.25  # a few bad results change little


def test_surprise():
    def resolved(result, kind="numeric", **more):
        q = {**ask(kind, **more), "resolution": result}
        return learn.surprise({**q, "my_forecasts": {"latest": {"forecast_values": list(np.linspace(0, 0.9, 201))}}})

    assert resolved("0") == pytest.approx(-2.409, abs=0.01)
    assert abs(resolved("55.5")) < 0.01
    assert resolved("above_upper_bound") > 1.6
    assert resolved("yes", kind="binary") is None
    assert resolved("2026-06-01T00:00:00Z", kind="date", low=1653782400, high=1811462400) > 0


def test_results_of_earlier_rounds_are_remembered(monkeypatch):
    monkeypatch.setattr(metaculus, "related", lambda *a: [])
    row = {"title": "Snow depth at Minneapolis airport?", "forecast": "80% yes", "result": "no", "points": -40.0}
    rest = [{**row, "title": f"Entirely different{i} thing{i}?"} for i in range(60)]
    monkeypatch.setattr(learn, "past", lambda: [row, *rest])
    text = bot.memory("minibench", {**post(1), "title": "Snowfall at Minneapolis airport?"})
    assert "Result: no, -40 points" in text and "different" not in text


def test_time_is_up_adds_no_text_block(monkeypatch):
    usage = Box(
        input_tokens=1, output_tokens=1, cache_creation_input_tokens=0, cache_read_input_tokens=0, server_tool_use=None
    )
    call = Box(type="tool_use", id="a", name="nothing", input={})
    waiting = Box(type="server_tool_use", id="s", name="code_execution", input={})
    finished = Box(type="code_execution_tool_result", tool_use_id="s")
    answer = Box(stop_reason="end_turn", content=[Box(type="text", text="7")], container=None, usage=usage)
    seen = []

    class Stream:
        def __init__(self, reply):
            self.reply = reply

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def __iter__(self):
            return iter([1])

        def get_final_message(self):
            return self.reply

    monkeypatch.setattr(mind, "DEAR", -1)
    for content, forced in (([waiting, call], False), ([waiting, finished, call], True)):
        replies = [Box(stop_reason="tool_use", content=content, container=None, usage=usage), answer]
        seen.clear()
        one = mind.Mind(1)
        monkeypatch.setattr(one.client.messages, "stream", lambda r=replies, **m: seen.append(m) or Stream(r.pop(0)))
        assert one.ask("claude-opus-5-6", "Hi", searches=2) == "7"
        assert {b["type"] for b in seen[1]["messages"][2]["content"]} == {"tool_result"}
        assert "Time is up" in seen[1]["messages"][2]["content"][0]["content"]
        assert ("tool_choice" in seen[1]) == forced
