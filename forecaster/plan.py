"""Ask Claude Code on the Claude plan of the owner. It uses the limits of the plan and no credit."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

MODEL = os.environ.get("PLAN_MODEL") or "claude-fable-5-2"
EFFORT = os.environ.get("PLAN_EFFORT") or "xhigh"
LATE = 1500  # seconds
PAID = threading.Event()  # set when more use of the plan would cost extra money
HOME = Path(__file__).parent.parent
SYSTEM = "You are a careful researcher and forecaster. Nobody can answer questions, so work alone until you are done."


def ready():
    """
    :return: whether a plan can be used
    """
    return not PAID.is_set() and bool(os.environ.get("CLAUDE_CODE_OAUTH_TOKEN") and shutil.which("claude"))


def follow(command, prompt, place, env):
    """
    Run Claude Code and stop it at once when the limits of the plan are used up and it would cost extra money.

    :param command: list of arguments
    :param prompt: text
    :param place: empty folder to work in
    :param env: variables
    :return: last message, a dict
    """
    reply = {}
    pipes = {"stdin": subprocess.PIPE, "stdout": subprocess.PIPE, "stderr": subprocess.DEVNULL}
    with subprocess.Popen(command, text=True, cwd=place, env=env, **pipes) as run:
        late = threading.Timer(LATE, run.kill)
        late.start()
        try:
            run.stdin.write(prompt)
            run.stdin.close()
            for line in run.stdout:
                message = json.loads(line)
                about = message.get("rate_limit_info") or {}
                if about.get("isUsingOverage"):
                    PAID.set()
                    raise ValueError("the plan is used up, so it stops before it costs extra money")
                if message.get("type") == "result":
                    reply = message
        finally:
            late.cancel()
            run.kill()
    if not reply:
        raise ValueError("Claude Code stopped without an answer")
    return reply


class Plan:
    def ask(self, model, prompt, schema=None, **more):
        """
        One question to Claude Code, which only gets the web and the tools of this bot.

        :param model: not used, the plan has its own model
        :param prompt: text
        :param schema: JSON schema of the answer
        :param more: settings of the API, not used
        :return: dict
        """
        server = {"command": sys.executable, "args": ["-m", "forecaster.tools"], "env": {"PYTHONPATH": str(HOME)}}
        # Claude Code never sees the token of Metaculus.
        keep = {
            k: os.environ[k]
            for k in ("PATH", "CLAUDE_CODE_OAUTH_TOKEN", "ANTHROPIC_API_KEY", "TAVILY_API_KEY")
            if k in os.environ
        }
        if "CLAUDE_CODE_OAUTH_TOKEN" in keep:
            keep.pop("ANTHROPIC_API_KEY", None)  # it would be used first
        command = ["claude", "-p", "--model", MODEL, "--effort", EFFORT, "--output-format", "stream-json", "--verbose"]
        command += ["--json-schema", json.dumps(schema), "--system-prompt", SYSTEM, "--no-session-persistence"]
        command += ["--tools", "WebSearch,WebFetch", "--allowedTools", "WebSearch,WebFetch,mcp__data"]
        command += ["--strict-mcp-config", "--mcp-config", json.dumps({"mcpServers": {"data": server}})]
        with tempfile.TemporaryDirectory() as place:
            reply = follow([*command, "--setting-sources", ""], prompt, place, {**keep, "HOME": place})
        if reply.get("is_error") or not reply.get("structured_output"):
            raise ValueError(f"Claude Code: {reply.get('subtype')}, {str(reply.get('result'))[:100]}")
        print(
            f"  plan: {reply['duration_ms'] / 1000:.0f} s, {reply['num_turns']} turns, "
            f"worth {reply['total_cost_usd']:.2f} dollars, {', '.join(reply.get('modelUsage', {}))}",
            flush=True,
        )
        return reply["structured_output"]
