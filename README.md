# Metaculus bot

A bot that forecasts real events for the [Metaculus FutureEval tournament](https://www.metaculus.com/futureeval/).

1. **Look.** Find open questions that have no forecast yet.
2. **Think.** A Claude agent works at very high effort. It searches the web, opens the page that decides the question, collects the history and calculates in Python. It can ask for prices, economic series and weather, each with what usually happens, read whole tables from any page and look up prediction markets. The method follows what [takeoff.watch](https://takeoff.watch/methodology) describes. Some rules in the instructions come from mistakes that [nostreambot](https://github.com/No-Stream/nostreambot-metaculus-bot) measured.
3. **Check.** When the budget of the question allows it, a second agent starts from zero. If the two disagree, a third one reads both answers and checks the facts on which they differ.
4. **Combine.** Average the answers, widen narrow ranges a little and never go below 2% or above 98%.
5. **Send.** One forecast and one private comment for each question. Nobody changes a forecast by hand.

The bot also shows its agents what it said about related questions of the same tournament, so that its answers fit together. Results of resolved questions are saved in [results](results) once a day. The bot learns from them by itself: it sees how similar questions ended, and it makes its ranges wider or narrower. One round changes little, because luck is large.

## Set up

1. Add the secrets `METACULUS_TOKEN` and `ANTHROPIC_API_KEY` under Settings, Secrets and variables, Actions. `TAVILY_API_KEY` is optional and adds a second search engine.
2. Start the workflow "Forecast" by hand. With `example` it only asks Claude, with `bot-testing-area` it answers one question that is not scored.
3. The bot now runs by itself. The tournaments are in `.github/workflows/run.yml`. To stop it, disable the workflow "Forecast" under Actions.

`SPEND` is an optional variable with the dollars one run may spend. The default is 15.

```
pip install -r requirements.txt
python -m forecaster.bot bot-testing-area --limit 1 --dry   # shows a forecast, sends nothing
python -m pytest
```

Prices come from Yahoo Finance, economic series from FRED, weather from [Open-Meteo](https://open-meteo.com/). This product uses FRED data but is not endorsed or certified by the Federal Reserve Bank of St. Louis.

MIT licence. Made by Yann Klees with the help of an AI coding assistant (Claude).
