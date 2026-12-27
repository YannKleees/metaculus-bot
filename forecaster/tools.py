"""Give Claude Code the data tools and Python through the Model Context Protocol (one JSON message for each line)."""

import json
import subprocess
import sys

from . import data

PYTHON = {
    "description": "Run Python 3 with numpy and pandas and return what it prints. No internet, nothing is kept.",
    "input_schema": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]},
}
# Another user without internet and without the variables of this process, so that code cannot read or send a key.
CAGE = [
    "sudo",
    "-n",
    "unshare",
    "--net",
    "--",
    "sudo",
    "-n",
    "-u",
    "nobody",
    "env",
    "-i",
    "PATH=/usr/bin:/bin",
    "timeout",
    "-s",
    "KILL",
    "110",
]


def python(code):
    """
    :param code: Python code
    :return: what it printed
    """
    try:
        done = subprocess.run(
            [*CAGE, sys.executable, "-I", "-"],
            input=code,
            capture_output=True,
            text=True,
            timeout=120,
            cwd="/tmp",
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        return f"This did not work ({type(error).__name__})."
    return (done.stdout + done.stderr[-3000:])[-15000:] or "Nothing was printed."


def answer(message):
    """
    :param message: request from Claude Code
    :return: result for it
    """
    method, about = message["method"], message.get("params", {})
    if method == "initialize":
        return {
            "protocolVersion": about["protocolVersion"],
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "data", "version": "1"},
        }
    if method == "tools/list":
        tools = {"python": PYTHON, **{name: about for name, (_, about) in data.TOOLS.items()}}
        return {
            "tools": [
                {"name": name, "description": t["description"], "inputSchema": t["input_schema"]}
                for name, t in tools.items()
            ]
        }
    if method == "tools/call":
        name, values = about["name"], about.get("arguments", {})
        text = python(values.get("code", "")) if name == "python" else data.run(name, values)
        return {"content": [{"type": "text", "text": text}]}
    return {}


def main():
    """Answer until Claude Code closes the line."""
    for line in sys.stdin:
        message = json.loads(line)
        if "id" in message:  # the rest are only notices
            print(json.dumps({"jsonrpc": "2.0", "id": message["id"], "result": answer(message)}), flush=True)


if __name__ == "__main__":
    main()
