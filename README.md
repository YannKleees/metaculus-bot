# Metaculus bot

A bot that forecasts real events for the [Metaculus FutureEval tournament](https://www.metaculus.com/futureeval/).

1. **Look.** Find open questions that have no forecast yet.
2. **Think.** Three independent Claude agents search the web, open the page that decides the question and calculate in Python. They can ask for prices, economic series and weather, each with what usually happens.
3. **Review.** When they disagree, a fourth agent reads their answers and checks the facts on which they differ.
4. **Combine.** Average the answers, widen narrow ranges a little and never go below 2% or above 98%.
5. **Send.** One forecast and one private comment for each question. Nobody changes a forecast by hand.

## Set up

1. Add the secrets `METACULUS_TOKEN` and `ANTHROPIC_API_KEY` under Settings, Secrets and variables, Actions.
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
