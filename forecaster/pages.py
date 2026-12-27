"""Read whole tables and data files from the web, so that nobody has to copy numbers by hand."""

import io
import ipaddress
import json
import os
import re
import shutil
import socket
import subprocess
import tempfile
from urllib.parse import urljoin, urlsplit

import lxml.html
import pandas as pd
import requests
from pypdf import PdfReader

AGENT = {"User-Agent": "Mozilla/5.0 (compatible; metaculus-bot; +https://github.com/YannKleees/metaculus-bot)"}
SIZE = 25_000_000  # bytes
ROOM = 12_000  # characters of an answer


def load(url):
    """
    Download a public address. Addresses inside the own network are refused, also after a redirect.

    :param url: address
    :return: bytes and the type that the server names
    """
    for _ in range(5):
        public(url)
        with requests.get(url, headers=AGENT, timeout=30, stream=True, allow_redirects=False) as answer:
            if answer.is_redirect:
                url = urljoin(url, answer.headers["location"])
                continue
            answer.raise_for_status()
            body = b""
            for piece in answer.iter_content(1 << 16):
                body += piece
                if len(body) > SIZE:
                    raise ValueError("file too large")
            return body, answer.headers.get("content-type", "").lower()
    raise ValueError("too many redirects")


def public(url):
    """
    Refuse addresses inside the own network.

    :param url: address
    """
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError("only http and https")
    for found in socket.getaddrinfo(parts.hostname, None):
        if not ipaddress.ip_address(found[4][0]).is_global:
            raise ValueError("not a public address")


def browse(url):
    """
    Open a page in a real browser, for pages that only fill in their numbers with a script.

    :param url: address
    :return: bytes of the finished page
    """
    public(url)
    chrome = shutil.which("google-chrome") or shutil.which("chromium")
    if not chrome:
        raise ValueError("there is no browser here")
    with tempfile.TemporaryDirectory() as home:
        command = [chrome, "--headless=new", "--disable-gpu", f"--user-data-dir={home}", "--timeout=25000"]
        command += ["--virtual-time-budget=15000", f"--user-agent={AGENT['User-Agent']}", "--dump-dom", url]
        done = subprocess.run(  # the browser gets no keys
            command, capture_output=True, timeout=60, check=False, env={"PATH": os.environ["PATH"], "HOME": home}
        )
    if len(done.stdout) < 200:
        raise ValueError("the browser showed nothing")
    return done.stdout[:SIZE]


def lists(thing):
    """
    :param thing: decoded JSON
    :return: every list with at least two entries inside, the longest first
    """
    found, todo = [], [thing]
    while todo:
        now = todo.pop()
        if isinstance(now, list) and len(now) > 1:
            found.append(now)
        if isinstance(now, dict):
            todo += now.values()
        elif isinstance(now, list) and len(now) < 50:  # rows that are lists of plain values are no tables
            todo += [
                x for x in now if isinstance(x, dict) or (isinstance(x, list) and x and isinstance(x[0], (dict, list)))
            ]
    return sorted(found, key=len, reverse=True)[:20]


def tables(body, kind, url):
    """
    :param body: bytes of a page or a file
    :param kind: type that the server names
    :param url: address
    :return: list of DataFrames
    """
    end = urlsplit(url).path.lower()
    if body[:4] == b"PK\x03\x04" or end.endswith((".xls", ".xlsx")):
        return list(pd.read_excel(io.BytesIO(body), sheet_name=None).values())
    text = body.decode("utf-8", "replace")
    if "json" in kind or text.lstrip()[:1] in ("{", "["):
        return [pd.json_normalize(x) if isinstance(x[0], dict) else pd.DataFrame(x) for x in lists(json.loads(text))]
    if "html" in kind or "<table" in text[:200_000].lower():
        return pd.read_html(io.StringIO(text))
    gap = None if re.search(r"[,;\t|]", text[:300]) else r"\s+"  # some files only have spaces
    return [pd.read_csv(io.StringIO(text), sep=gap, engine="python", on_bad_lines="skip")]


def plain(body, find=""):
    """
    Words of a page or a PDF, for sources without a table.

    :param body: bytes of the page or the file
    :param find: only show the lines around this text
    :return: text
    """
    if body[:4] == b"%PDF":
        text = "\n".join(page.extract_text() for page in PdfReader(io.BytesIO(body)).pages[:40])
    else:
        page = lxml.html.fromstring(body)
        for part in page.xpath("//script|//style|//noscript"):
            part.drop_tree()
        for part in page.xpath("//time[@datetime]"):  # Telegram only shows the hour
            part.text = part.get("datetime")
        text = "\n".join(page.itertext())
    lines = [line for line in (re.sub(r"\s+", " ", raw).strip() for raw in text.splitlines()) if line]
    if find:
        hits = [i for i, line in enumerate(lines) if find.lower() in line.lower()]
        lines = [lines[i] for i in sorted({j for i in hits for j in range(max(0, i - 3), min(len(lines), i + 4))})]
    text = "\n".join(lines) or "Nothing found."
    return text if len(text) <= ROOM else f"{text[: ROOM // 2]}\n... left out, use find ...\n{text[-ROOM // 2 :]}"


def numbers(column):
    """
    :param column: column of a table, also with signs such as $, % or footnotes
    :return: the same as numbers
    """
    text = column.astype(str).str.replace(r"\[.*?\]|[$€£%,\s]", "", regex=True).str.replace("−", "-")
    return pd.to_numeric(text.str.extract(r"^\(?(-?\d+\.?\d*(?:[eE][+-]?\d+)?)")[0], errors="coerce")


def moves(df, column, steps):
    """
    How far a column moved over a number of rows.

    :param df: table
    :param column: name of the column
    :param steps: rows between the last known value and the answer
    :return: text
    """
    values, order = numbers(df[column]), "in the order of the table"
    for name in df.columns[:3]:
        text = df[name].astype(str)
        days = pd.to_datetime(text.where(text.str.contains(r"\d{4}|[-/]\d")), errors="coerce", format="mixed")
        if numbers(df[name]).between(1e9, 2e9).all():  # seconds since 1970
            days = pd.to_datetime(numbers(df[name]), unit="s")
        if name != column and days.notna().mean() > 0.8:
            values, order = values[days.sort_values().index][days.notna()], f"oldest first by {name}"
            break
    values = values.dropna()
    change = values.diff(steps).dropna()
    if len(change) < 5:
        return "Too few numbers in this column to count moves."
    marks = [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]
    line = ", ".join(f"{q:.0%}: {v:.5g}" for q, v in change.quantile(marks).items())
    tail = ", ".join(f"{v:g}" for v in values.tail(30))
    return (
        f"{column}: {len(values)} numbers, {order}. Last 30: {tail}\n"
        f"Change over {steps} rows, {len(change)} cases that overlap: {line}. Largest fall {change.min():g}, "
        f"largest rise {change.max():g}, went up in {(change > 0).mean():.0%}."
    )


def table(url, number=None, find="", column="", steps=1, browser=False):
    """
    Show the tables of a page or one of them. Without a table it shows the text.

    :param url: address of a page, CSV, JSON or Excel file
    :param number: which table, None for an overview
    :param find: only rows that contain this text
    :param column: column to count moves in
    :param steps: rows between the last known value and the answer
    :param browser: open the page in a real browser first
    :return: text
    """
    body, kind = (browse(url), "text/html") if browser else load(url)
    if body[:4] == b"%PDF":
        return plain(body, find)
    try:
        found = tables(body, kind, url)
    except (ImportError, ValueError):
        return "No table, this is the text of the page.\n" + plain(body, find)
    for df in found:
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [" ".join(dict.fromkeys(str(p) for p in c)) for c in df.columns]
        df.columns = [str(c) for c in df.columns]
    if number is None and len(found) > 1:
        rows = [f"{i}: {len(d)} rows, columns {', '.join(d.columns)[:200]}" for i, d in enumerate(found)]
        return "Call again with the number of a table.\n" + "\n".join(rows)[:ROOM]
    df = found[number or 0]
    text = f"{len(df)} rows, columns {', '.join(df.columns)[:1500]}\n"
    if column:
        text += moves(df, column, max(1, int(steps))) + "\n"
    if find:
        df = df[df.astype(str).apply(lambda c: c.str.contains(find, case=False, regex=False)).any(axis=1)]
        text += f"{len(df)} rows contain {find}\n"
    lines = [re.sub(r"\s+", " ", line)[:600] for line in df.to_csv(index=False).splitlines()]
    keep = max(1, int((ROOM - len(text)) / (sum(map(len, lines)) / len(lines) + 1)))
    if len(lines) > keep:  # both ends, because the newest rows can be at the top or at the bottom
        lines = [*lines[: keep // 2], f"... {len(lines) - 2 * (keep // 2)} rows left out ...", *lines[-(keep // 2) :]]
    return (text + "\n".join(lines))[: ROOM + 500]
