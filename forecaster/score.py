"""Collect the results of resolved questions. Open questions never appear, because the repository is public."""

import json
from pathlib import Path

import pandas as pd

from . import learn, metaculus, shape

PLACE = Path("results")
BOT = "Yannkleees-bot"


def rows(tournament):
    """
    :param tournament: id
    :return: list of dicts, one for each resolved question that the bot has answered
    """
    found, offset = [], 0
    while True:
        page = metaculus.call(
            "GET", "/posts/", params={"tournaments": tournament, "statuses": "resolved", "limit": 100, "offset": offset}
        )["results"]
        for post in page:
            q = metaculus.call("GET", f"/posts/{post['id']}/").get("question") or {}
            if q.get("resolution") in (None, "annulled", "ambiguous") or not metaculus.done(q):
                continue
            points = q["my_forecasts"].get("score_data", {}).get("spot_peer_score")
            if points is not None:
                found.append(
                    {
                        "tournament": tournament,
                        "id": post["id"],
                        "type": q["type"],
                        "title": post["title"],
                        "forecast": shape.told(q),
                        "result": str(q["resolution"]),
                        "points": round(points, 1),
                        "surprise": learn.surprise(q),
                    }
                )
        if len(page) < 100:
            return found
        offset += 100


def place(tournament):
    """
    :param tournament: id
    :return: text with the rank
    """
    board = metaculus.call("GET", f"/leaderboards/project/{tournament}/")
    board = board[0] if isinstance(board, list) else board
    for entry in board.get("entries") or []:
        if (entry.get("user") or {}).get("username", "").lower() == BOT.lower():
            state = "final" if board.get("finalized") else "not final"
            prize = f", prize {entry['prize']:.0f} dollars" if entry.get("prize") else ""
            return f"rank {entry.get('rank')} of {len(board['entries'])}, {entry['score']:.0f} points, {state}{prize}"
    return "not on the board yet"


def main():
    """Write results/results.json and results/README.md."""
    file = PLACE / "results.json"
    old = json.loads(file.read_text()) if file.exists() else {"tournaments": [33232]}
    now = metaculus.call("GET", "/projects/tournaments/minibench/")["id"]
    ids = sorted({*old["tournaments"], now})
    df = pd.DataFrame([row for t in ids for row in rows(t)])
    text = ["# Results", "", "Points are the spot peer score of Metaculus. Zero is as good as the average bot.", ""]
    text += [f"- Tournament {t}: {place(t)}" for t in ids]
    text.append(
        f"- Ranges are widened by the factor {learn.width(df.to_dict('records')):.2f}, learned from these results"
    )
    if len(df):
        kinds = df.groupby("type").points.agg(["count", "mean", "sum", "min"]).round(1).reset_index()
        text += ["", "| type | questions | mean | sum | worst |", "|---|---|---|---|---|"]
        text += [f"| {' | '.join(str(v) for v in row)} |" for row in kinds.itertuples(index=False)]
        text += ["", "| points | question | forecast | result |", "|---|---|---|---|"]
        for row in df.sort_values("points").itertuples():
            cells = [str(row.points), row.title, row.forecast, row.result]
            text.append(f"| {' | '.join(c.replace('|', '/') for c in cells)} |")
    PLACE.mkdir(exist_ok=True)
    file.write_text(json.dumps({"tournaments": ids, "questions": df.to_dict("records")}, indent=1, ensure_ascii=False))
    (PLACE / "README.md").write_text("\n".join(text) + "\n")
    print(f"{len(df)} resolved questions")


if __name__ == "__main__":
    main()
