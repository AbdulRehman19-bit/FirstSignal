# FirstSignal

**Could the complaints have warned us before the car recall, and at what cost in false alarms?**

US drivers file public complaints about car defects. FirstSignal has an AI model read them, groups them by what actually failed, and looks for a failure that is growing. It then replays history to check those alerts against the recalls that really happened.

The question it has to answer first: **does reading complaints beat simply counting them?**

## Status

**No verdict yet.** The data, the baselines and the go/no-go test are built. The AI has not read the complaints, so there is no AI result to report.

## Results so far

3,584 groups (one make, model, model year and vehicle system) from 2022 to 2024. About 7% were recalled within two years.

| Ranking method, no AI | Average precision | Correct in top 100 |
|---|---|---|
| Chance | 0.069 | 7 |
| Number of complaints | 0.084 | 11 |
| **Growth in complaints (the one to beat)** | **0.161** | **25** |
| Statistical model on the numbers | 0.170 | 29 |

- **Counting is a weak signal.** Even the best simple method is wrong about seven times in ten.
- **Grouping by similar words does not help.** On 2016-19 it scored 0.104, the same as growth. If the AI wins, it will be because it understands the text.
- **The first test design was too small.** A simulation showed that 200 groups would often miss a real improvement, so the test uses 400. This was changed before any AI result existed ([details](docs/PLAN.md)).

## The go/no-go test

The AI must score at least 25% above complaint growth, and be ahead in at least 90% of resamples. The rule and the 400 groups ([gate_sample.csv](results/gate_sample.csv)) were fixed before the AI read anything.

## How it avoids fooling itself

- **No peeking ahead.** Each group sees only complaints received before its cutoff date. Tests check this.
- **The AI is never asked about recalls.** It only sorts complaints by what failed. Makes, models, years and recall numbers are masked, and code measures the growth.
- **Quotes are checked.** Every quote is compared word for word with the complaint it came from.
- **One recall is not counted as many wins.** Resampling is by vehicle, because one recall often covers several model years.
- **2025 is held back** for one final check.

## Run it

Needs [uv](https://docs.astral.sh/uv/) and about 1 GB of disk. No GPU.

```
uv sync
uv run python -m firstsignal data        # download and tidy NHTSA's files (about 400 MB)
uv run python -m firstsignal baselines   # score the no-AI methods
uv run python -m firstsignal power       # check the test is large enough
uv run python -m firstsignal read        # show how long the AI step would take, sends nothing
uv run python -m firstsignal gate        # run the go/no-go test
```

The AI step uses `gemini-3.5-flash-lite` on Google's free tier. Create a key in [Google AI Studio](https://aistudio.google.com/apikey), copy `.env.example` to `.env` and add it. Google may use free-tier inputs to improve its products. Only public complaints are sent.

```
uv run python -m firstsignal read --pilot   # try 14 groups from the older years
uv run python -m firstsignal read --send    # read all 400 groups, about an hour, safe to stop
```

NHTSA updates its files daily, so your numbers may differ slightly.

## Limits

- Recalls are matched to complaints by exact make, model and year. Different spellings are missed, so some groups marked "not recalled" may have been.
- Masking is not perfect. Nicknames can slip through.
- An alert with no recall may still be a real defect.
- This is research, not safety advice. To report or check a problem with a car, use [nhtsa.gov](https://www.nhtsa.gov/recalls).

## Data

Public complaint and recall files from the US [National Highway Traffic Safety Administration](https://www.nhtsa.gov/nhtsa-datasets-and-apis).
