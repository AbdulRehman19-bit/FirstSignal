# FirstSignal

**Could the complaints have warned us before the car recall, and at what cost in false alarms?**

US drivers file public complaints about car defects. FirstSignal uses an AI model to read what each complaint says, groups complaints by the actual failure, and raises an alert when one failure is growing. It then replays history to score those alerts against the recalls that really happened.

**User:** a safety analyst who can review only a fixed number of alerts and can't read every complaint.

## Why reading should beat counting

Before the 2020 Hyundai Palisade wiper-motor recall there were 105 earlier complaints filed under "visibility". Only 17 mentioned wipers, and the ones sampled were about cracked windshields. A counting system would claim a win it hadn't earned.

This is one example, not proof. Nobody on the committee tested an AI model on the full problem.

## What the committee measured

Ranking vehicle/component groups with 8 or more complaints a year (trained on 2016-19, tested on 2022-24):

| Method | Average precision | Correct in top 100 |
|---|---|---|
| Chance | 0.059 | 6% |
| Complaint count | 0.076 | 11% |
| **Complaint growth (the one to beat)** | **0.138** | **24%** |
| Numeric features | 0.129 | 26% |
| Numeric features + simple word statistics | 0.151 | 24% |

Only 10-11% of vehicle recalls in 2016-25 had 10 or more earlier matching complaints. So don't claim "AI predicts recalls". The claim to test is: **reading complaints makes a fixed-size alert list more accurate than counting them.**

## Week 1: go or no-go

1. Sample 120 groups that led to a recall and 280 that didn't (see the note below). Pick them by a fixed rule from all vehicles, not by hand.
2. Have the model extract `{part, failure, consequence, quote}` from each complaint, with make, model and year hidden.
3. Group by failure and measure growth within each group.
4. Reweight results to the true rate, where about 6% of groups lead to a recall.

**Suggested pass mark (fix it before running):** average precision at least 25% better than complaint growth, and ahead in at least 90% of bootstrap resamples.

**Sample size, changed on 31 December 2026 before any AI result existed:** the first plan was 60 + 140 groups. A simulation (`python -m firstsignal power`) showed that was too small.

| True improvement over complaint growth | Passes with 60 + 140 | Passes with 120 + 280 |
|---|---|---|
| None | 11% | 5% |
| +25% (right at the pass mark) | 39% | 45% |
| +50% | 77% | 89% |
| +100% | 100% | 100% |

Even the larger test will often miss an improvement of only 25%, so a narrow fail is not proof that reading adds nothing.

**Model, fixed on 31 December 2026 before any AI result existed:** `gemini-3.5-flash-lite` on Google's free tier, because the project has no budget. An earlier choice, `openai/gpt-oss-120b` on Groq, was dropped when its free plan rejected most requests as too large. It had read two groups from the 2016-19 trial and none from the test. The verdict comes from this model's one full run. Trying models until one passes would make the test meaningless, so any other model is a separate, clearly labelled experiment. A fail may mean this model reads poorly, not that reading is useless. Prompt fixes are allowed only from the 8-group trial on 2016-19 data, before the full run.

**Instructions, locked on 31 December 2026 before the full run (version `b43fadd3`):** the first trial left out 82 of 123 Chevrolet Corvette complaints because owners described a fuel smell without naming a broken part. The instructions now say a symptom counts as a failure. A second trial, with six extra groups, placed 572 of 613 complaints. Most of the rest were about waiting for recall parts, not a new defect. Both trials used only 2016-19 data.

**If it fails:** switch to the runner-up below. Count complaints and tokens first to estimate the API cost.

## Build plan (assumes 4-6 weeks part-time)

| Week | Work |
|---|---|
| 1 | Load data, run the go/no-go test |
| 2 | Hand-label about 300 complaints; score the extraction and grouping on their own |
| 3 | Full replay using only complaints received by each date; keep recalls after the model's training cutoff as the final test |
| 4 | Cost cascade: counts, then CPU embeddings, then the AI model only where needed; report recalls caught, false alarms and cost per alert at each stage |
| 5 | Live demo, automated evaluation checks, write-up |
| 6 | Buffer |

## Demo

One car's timeline that the visitor can scrub. Complaints arrive, an alert fires with quoted evidence, then the recall lands. Show one hit, one miss and one false alarm. Everything is precomputed, so it is fast and close to free to host.

State clearly on the page that alerts are research output, not safety findings.

## Data

- Complaints: https://static.nhtsa.gov/odi/ffdd/cmpl/FLAT_CMPL.zip (381 MB) or https://api.nhtsa.gov/complaints/complaintsByVehicle
- Recalls: https://static.nhtsa.gov/odi/ffdd/rcl/FLAT_RCL_POST_2010.zip
- Investigations: https://static.nhtsa.gov/odi/ffdd/inv/FLAT_INV.zip

No GPU or Docker needed.

**Closest existing work:** an [ESV conference paper](https://static.nhtsa.gov/esv/pdf/ESV/Proceedings/28/ESV26-289.pdf) that flags complaint spikes, validated on one GM case, with no false-alarm analysis. The committee found no public project that does this, from a brief search.

## Biggest risks

- The AI model may barely beat complaint growth. That is what week 1 is for.
- It can look like data science rather than AI engineering. The extraction tests, cost cascade and live demo are what prevent that, so don't cut them.
- An alert without a recall may still be a real defect. Hand-review about 50 and report precision as a lower bound.

## Runner-up: KnowsWhenToAsk

Extracts data from forms, auto-approves only what it can back up, and sends the rest to a person. The demo shows it noticing when an unfamiliar form breaks its own accuracy promise.

- Safer to finish and closer to everyday company work, but a less striking story.
- Data: https://github.com/google-research-datasets/vrdu (641 labelled ad-buy forms). **The repository has no licence file**, and Google's blog mentions Creative Commons without the committee confirming which version. Settle this before using it.
- Claim an error limit the data can support, around 2-5%, not 1%.
