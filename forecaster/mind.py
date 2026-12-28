"""Ask Claude for research and for forecasts, and keep track of the cost."""

import json
import threading
import time

import anthropic

from . import data

PRICES = {  # dollars for a million tokens: input, output, cache write, cache read
    "claude-opus-5-6": (4, 20, 5, 0.2),
    "claude-sonnet-5-6": (2, 10, 2.5, 0.1),
    "claude-haiku-5-5": (0.1, 0.5, 0.125, 0.01),
}
SEARCH = 0.01  # dollars for one web search
SOON, LATE = 900, 1800  # seconds until a forecaster must answer, and until it is stopped
DEAR = 0.8  # dollars until a forecaster must answer


class Broke(Exception):
    """The spending limit is reached."""


class Mind:
    def __init__(self, limit, whole=None):
        """
        :param limit: dollars this run may spend
        :param whole: Mind of the whole run when this one only belongs to a single question
        """
        self.client = whole.client if whole else anthropic.Anthropic(max_retries=3, timeout=600)
        self.limit, self.spent, self.whole = limit, 0.0, whole

    def part(self):
        """
        :return: Mind for a single question that also counts for the whole run
        """
        return Mind(self.limit, self)

    def ask(self, model, prompt, schema=None, searches=0, effort="high", tokens=32000):
        """
        One question to a model.

        :param model: name of the model
        :param prompt: text
        :param schema: JSON schema when the answer must be structured
        :param searches: how many web searches are allowed, and as many pages may be opened. Python and the data tools come with them.
        :param effort: how long the model may think
        :param tokens: upper limit for thinking and answer
        :return: text, or a dict when there is a schema
        """
        config = {"effort": effort}
        if schema:
            config["format"] = {"type": "json_schema", "schema": schema}
        more = {}
        if searches:
            more["tools"] = [
                {"type": "web_search_20260318", "name": "web_search", "max_uses": searches},
                {"type": "web_fetch_20260318", "name": "web_fetch", "max_uses": searches, "max_content_tokens": 12000},
                *({"name": name, **about} for name, (_, about) in data.TOOLS.items()),
            ]
        talk = [{"role": "user", "content": prompt}]
        start, cost = time.monotonic(), 0
        for _ in range(30):
            total = (self.whole or self).spent
            if total >= self.limit:
                raise Broke(f"{total:.2f} dollars spent")
            with self.client.messages.stream(
                model=model,
                max_tokens=tokens,
                messages=talk,
                output_config=config,
                thinking={"type": "adaptive"},
                cache_control={"type": "ephemeral"},
                **more,
            ) as stream:
                late = threading.Timer(
                    max(0, LATE - (time.monotonic() - start)), lambda: stream.close()
                )  # pings are not events
                late.start()
                try:
                    for _ in stream:
                        if time.monotonic() - start > LATE:
                            raise TimeoutError("too slow")
                    reply = stream.get_final_message()
                finally:
                    late.cancel()
            cost += self.pay(model, reply.usage)
            took = time.monotonic() - start
            print(f"  {took:.0f} s, {cost:.2f} dollars, {reply.stop_reason}", flush=True)
            if reply.stop_reason not in ("pause_turn", "tool_use"):
                break
            if reply.container:
                more["container"] = reply.container.id
            talk.append({"role": "assistant", "content": reply.content})
            calls = [b for b in reply.content if b.type == "tool_use"]
            if calls:
                results = [
                    {"type": "tool_result", "tool_use_id": c.id, "content": data.run(c.name, c.input)} for c in calls
                ]
                if took > SOON or cost > DEAR:
                    # No block of text here: the API refuses it while Python code of the agent is still waiting.
                    results[-1]["content"] += "\n\nTime is up. Use no more tools and answer now with what you have."
                    done = {b.tool_use_id for b in reply.content if b.type.endswith("_tool_result")}
                    if all(b.id in done for b in reply.content if b.type == "server_tool_use"):
                        more["tool_choice"] = {"type": "none"}
                talk.append({"role": "user", "content": results})
        if reply.stop_reason != "end_turn":
            raise ValueError(f"{model} stopped with {reply.stop_reason}")
        texts = [b.text for b in reply.content if b.type == "text"]
        return json.loads(texts[-1]) if schema else "".join(texts)

    def pay(self, model, usage):
        """
        Add the cost of an answer.

        :param model: name of the model
        :param usage: usage of the answer
        :return: dollars
        """
        put, out, write, read = PRICES[model]
        cost = (
            usage.input_tokens * put
            + usage.output_tokens * out
            + (usage.cache_creation_input_tokens or 0) * write
            + (usage.cache_read_input_tokens or 0) * read
        ) / 1e6
        if usage.server_tool_use:
            cost += usage.server_tool_use.web_search_requests * SEARCH
        self.spent += cost
        if self.whole:
            self.whole.spent += cost
        return cost
