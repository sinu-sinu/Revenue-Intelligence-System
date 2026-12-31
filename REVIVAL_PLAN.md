# Revenue Intelligence System revival plan

31 December 2026 · Local audit of main history through `4d6e4ef` and the existing working tree

## Decision

**Keep the app as a demo. Test whether a weekly list of changed deals saves managers time.** A manager should be able to see which commitments moved, how much is exposed, and what to ask the owner. The current data cannot answer those questions reliably. Do not use these scores to commit revenue, evaluate reps or trigger escalations.

The first investment should be two consecutive, anonymized pipeline exports from a willing team and a walkthrough of its last forecast call. If the CRM already answers these questions quickly, stop or narrow the problem. Model development can wait for dated history.

## Status

Updated 31 December 2026, after the win model was added. The sections below this one describe the project before it.

| Roadmap item | State |
|---|---|
| 1 Restore and stabilize | Built. An install into an empty environment passes the tests. CI on GitHub runs the tests, builds the frontend and starts the containers. |
| 1 Validate demo data | Built. Missing, malformed, empty and stale files each get their own message. The old SHAP page is gone. The win model now shows its own reasons for each estimate. |
| Duplicate scoring code | Removed on the owner's decision, without a parity test. Nothing used `RiskCalculator` or `RiskScorer`. The demo generator in `models/inference/predict.py` keeps its own rules. |
| 2 Dated label and backtest | Built on the sample data. Features use only events dated before each cutoff. |
| 2 Compare baselines | Done where data exists. LightGBM had a worse Brier score than the best simple baseline in both held-out quarters, so it was not used. There is no stage history, CRM probability or manager forecast to compare with. A LightGBM model trained later on IBM's Sales Win/Loss sample does beat simple baselines and replaced the simulated scores and forecast. That data has no dates, so this comparison still needs a customer's history. |
| 2 Versioned model bundle | Partly built. Each dataset is saved with its model, settings and test results, and the app checks that its scores match the model. It starts with IBM's sample. A company can upload its own closed deals, but no real company has tried it yet. |
| 3 Change report | Built and tested on fictional exports. No real export has been tried. |
| 3 Review list | Built, with a yes or no answer per deal and a largest-deal list to compare against. The target of 7 in 10 needs four real weekly reviews. |
| 3 Remove a commitment and compare to goal | Not started. It depends on pilot evidence. |
| 4 Review screen | Built, and now shows each open deal's win chance and its reasons. Checked in a browser on desktop, at phone width and at the layout size of 200% zoom. The test with five managers has not happened. |
| 5 Login, isolation, retention, monitoring | Not started. Required before any real customer data. |

**Next step** — Get two consecutive anonymized exports from a willing team and walk through the report with their manager. The decision gate at the end of this plan still applies.

## What works today

Git history shows SHAP work in `424c189` and `f27f8e1`, Streamlit cleanup in `4efaade`, then screenshots and README changes. Eleven tracked Streamlit files were already deleted locally. I left those changes alone. FastAPI still imports `app/services`. Deleting all of `app` would break it.

| Area | Observed result |
|---|---|
| Local stack | Existing Python 3.12.0 venv and Node 22.15.0 modules worked. pip check passed. Vue 3, TypeScript and Vite 6.4.1 built after allowing esbuild to start outside the sandbox. Browserslist warned about stale data. No dependency upgrade was needed. |
| UI | Vue Router, TanStack Query, Axios and Chart.js use the Vite proxy. Dashboard, risk, detail and forecast routes and the tested Vue modules served HTTP 200. Browser and native automation were unavailable. Rendering, keyboard navigation and chart interaction still need a visual check. |
| API | Through port 3000, GET /api/health, /api/deals, /api/deals/filters, /api/deals/summary and /api/deals/HAXMC4IX returned 200. Also exercised a Critical filter and a limit. A missing ID returned 404. Health only checks that the process responds. |
| Forecast | POST /api/forecast with zero weeks returned 422. Before fixes, 4 and 12 weeks both returned 13 periods and a $1,461,035 median. After fixes, 4, 8, 12 and 26 returned matching lengths and demo medians of $480,990, $1,077,105, $1,410,752 and $1,610,527. These are engineering checks only. |
| Training and inference | Standard training completed in a temporary working directory with separate logs, artifacts and tracking. Batch generation ran twice in memory. The checked-in CSV and experiment history were preserved. No trained model served those scores. |
| Explanations | GET /api/deals/HAXMC4IX/explanation returned 503. Only .gitkeep was in models/artifacts. A missing explanation is preferable to explaining a different score. |
| Tests and deployment | Originally tests contained only an initializer. Ten new pytest cases passed with coverage flags disabled and a fresh temporary directory. Compose configuration validated. Docker Desktop's Linux engine pipe was unavailable, so no container runtime was verified. Nginx proxies /api to the API container. The separate trainer does not publish a compatible inference bundle. |

### Local runbook

From the repository root, use the existing environment or create a Python 3.12 venv and install `python -m pip install -c constraints.txt -e ".[api,test]"` inside it.

```powershell
# Terminal 1
venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000

# Terminal 2
Set-Location frontend
# Run npm ci here if dependencies are absent
npm.cmd run dev -- --host 127.0.0.1

# Checks from repository root
$tempTests = Join-Path $env:TEMP ([guid]::NewGuid())
venv\Scripts\python.exe -m pytest -o addopts= -q --basetemp=$tempTests
npm.cmd --prefix frontend run build
docker compose -f docker/docker-compose.yml config -q
```

Open [the app](http://127.0.0.1:3000) and [API docs](http://127.0.0.1:8000/docs). Use the bundled CSV. Running the prediction CLI overwrites it. Restart the API after replacing the file because DataLoader caches it in memory. For an isolated training replay, set PYTHONPATH to the repo root, change to a fresh directory and run the venv Python with `-m models.training.train_pipeline --data-dir <absolute dataset path>`.

### Small repairs made locally

- The simulation respects the selected horizon, including partial 30-day buckets. Day zero is included and the end day is excluded. Invalid period names fail validation. Simulation and demo generation use local seeded random generators. Reordering the input can still change a deal's simulated values.
- Training creates logs before opening its file handler. The model loader no longer returns success with absent files. SHAP's error explains the demo limitation.
- The UI marks simulated data, drops hard-coded model metrics and unsupported impact percentages, separates counts from money, and shows the horizon median instead of an all-date total. It sorts weighted deals by value and labels their scope. Risk filters expose all 86 accounts instead of the first 50 and show the matching count. The default list still stops at 50 rows.
- Kept the existing dark theme and navigation. Reduced decorative effects, adjusted card spacing and narrow-screen behavior, added focus and reduced-motion styles, and replaced automatic executive escalation advice with a question for the owner. Unslop was unavailable locally. No wholesale redesign or new product workflow was implemented.

## Technical and ML audit

### What the data can tell us

The pipeline has 8,800 unique opportunity IDs from 2016–2017. There are 4,238 wins, 2,473 losses, 1,589 Engaging rows and 500 Prospecting rows without engagement dates. Of the Engaging rows, 1,088 lack an account. The demo excludes Prospecting. Product price is a catalog proxy for an open deal's value. It cannot account for negotiated price, quantity or discounts.

The account, product and sales-team tables supply context. The code normalizes GTXPro to GTX Pro. There is no weekly history of stages, amount edits, expected close dates, next steps, activities, commitments or quotas. A final sales outcome cannot reconstruct those facts. The dataset README's acceptance for experimentation does not establish suitability for deployment.

### Training does not simulate a forecast

1. `core/data/preprocessor.py` selects closed rows. `core/data/features.py` calculates training age at the midpoint between engagement and eventual close. Twice that age nearly reconstructs the duration target. The standard tier includes this feature. The timing model learns total days for winners, whereas a manager needs remaining time for currently open deals.
2. Rep and product history mostly uses closes strictly before engagement, a useful safeguard. Missing history falls back to the full closed population's mean. Features are computed before splitting. Cold-start deals therefore see future outcomes.
3. The July 1, 2017 split uses engagement date. Of 3,649 training rows, **970 closed on or after July 1**. The 3,062 later closed rows exclude unresolved deals. Slow deals near the end have less time to appear as closed. Both trainers also use test outcomes for early stopping. The win model fits isotonic calibration on its own training rows.
4. The standard run failed its own gate. AUC was 0.5617, Brier 0.2405, reported calibration error 0.0462 and winner duration MAE 1.2 days. These are diagnostic outputs from a compromised split. The duration error is especially misleading.
5. On the same selected test rows, a constant training win rate of 65.61% yielded Brier 0.24245. Restricting that rate to outcomes known before July gave 66.63% and Brier 0.24366. Test prevalence was 60.22%. Lower Brier is better. The tiny apparent advantage cannot establish lift or calibration. No probability from this experiment should be advertised as validated.

### What the app actually serves

`models/inference/predict.py` starts at 63%, adjusts for age and price and adds noise. It estimates age relative to the batch's latest engagement plus 30 days. The same row can change with its neighbors. Close days are random draws with an age adjustment. Before seeding, two runs gave the first deal 49.3% and 42.3%. The bundled cache dates to December 27, 2025. There is no verified provenance tying it to a training run.

The generator assigns up to 50 points for low win probability, 30 for age and 20 for log price. Age and price already affect the probability. A large deal gets a higher score even with identical likelihood. High and Critical cover **1,558 of 1,589 deals (98%)** and $3,846,299 of $3,892,229 list value. That makes a poor work queue. The old percentage badges were rule labels, not measured effects. Separate logic in core/scoring and app/services adds maintenance risk.

Training saves versioned win_probability and time_to_close bundles. The predictor expects lgbm_model.pkl, calibrator.pkl, time_model.pkl, label_encoders.pkl and feature_config.json. Its batch path bypasses them. The API explainer reconstructs features separately, defaults missing values and converts raw SHAP log-odds through a sigmoid. This does not explain a calibrated probability or the heuristic. Do not rename files to force a match. Keep only explanations linked to the same inputs, score and version. Attribution cannot demonstrate that an action will improve the outcome.

The forecast draws independent wins and approximate clipped normal closing times in 1,000 runs. The API supplies day 8, the simulated central estimate and that estimate plus 40 as timing inputs. Calendar labels start at the server clock. All-date expected_revenue is the sum of probability times price. P50 is the median inside the chosen window. Shared buyer delays, seasonality, future pipeline and deal-size uncertainty are missing. P10–P90 is a simulation range with unknown real coverage. The route also loops over the source frame per deal and runs CPU work in an async handler. Profile before scaling.

### Historical sanity check

I replayed a simple four-week rule using only dated engagement and close events. For each start date, select deals engaged earlier and still open at the start of that day. Estimate their win rate from the equivalent cohort 28 days earlier and apply it to current list value. Score only actual wins from the opening cohort during the next 28 days. This excludes new deals. The experiment assumes static prices and complete close recording through December. It cannot validate the live model or identify pushes.

| 2017 start | Open | Rule estimate | Actual won |
|---|---:|---:|---:|
| July 1 | 1,686 | $1,094,459 | $167,600 |
| August 1 | 2,257 | $214,587 | $851,043 |
| September 1 | 2,265 | $842,958 | $921,407 |
| October 1 | 2,409 | $980,858 | $154,107 |
| November 1 | 2,604 | $145,129 | $728,016 |
| December 1 | 2,119 | $613,341 | $867,131 |

The previous period badly overpredicts July and October. Six windows are insufficient to infer a seasonal pattern. Preserve calendar boundaries and compare against more than one baseline.

<details>
<summary>Reproduce the historical check from the repository root with Python</summary>

```python
import pandas as pd
d=pd.read_csv('dataset/sales_pipeline.csv',parse_dates=['engage_date','close_date'])
prices=pd.read_csv('dataset/products.csv').set_index('product').sales_price
v=d['product'].replace({'GTXPro':'GTX Pro'}).map(prices)
print(v.isna().sum())
def cohort(t):
 return (d.engage_date<t)&(d.close_date.isna()|(d.close_date>=t))
def won(t):
 return (d.deal_stage=='Won') & (d.close_date>=t) & (d.close_date<t+pd.Timedelta(days=28))
for t in pd.date_range('2017-07-01','2017-12-01',freq='MS'):
 prior=t-pd.Timedelta(days=28)
 rate=won(prior)[cohort(prior)].mean()
 print(t.date(),cohort(t).sum(),round(rate,4),round(rate*v[cohort(t)].sum()),d.close_value[cohort(t)&won(t)].sum())
```
</details>

## Research and product direction

These sources describe workflows and frustrations. Vendor documentation describes capabilities, review summaries are selective and individual posts are anecdotes. None proves demand for this product. No customers were interviewed.

| Evidence | Implication |
|---|---|
| In [a Sales Operations discussion](https://www.reddit.com/r/SalesOperations/comments/1sa6d1e), people describe calling out overdue dates, debating commitments and separating data cleanup from coaching. | Have RevOps resolve missing data before the manager reviews consequential changes. |
| [Sales reps comparing spreadsheets and CRMs](https://www.reddit.com/r/sales/comments/1s1nosf) describe one-on-ones, dated follow-ups and frustration with additional entry. | Start with existing exports. Avoid making reps maintain another system. |
| [Gong deal boards](https://help.gong.io/docs/understanding-gong-deals) surface engagement, relationship and stalled-deal warnings alongside CRM updates. | An export without activity evidence cannot support claims about buyer silence. Show what is missing. |
| [Clari Flow](https://www.clari.com/blog/identify-at-risk-deals-before-they-slip/) tracks deals moving into and out of a period. [G2's review roundup](https://learn.g2.com/best-revenue-operations-software) reports benefits from consolidated reporting alongside adoption effort. | Change tracking is established. Test whether a small team can get value from two files without lengthy configuration. |
| [HubSpot forecasting](https://knowledge.hubspot.com/forecast/set-up-the-forecast-tool) supports weighted amounts, stages, categories, goals and submission status. | Compare with the customer's existing forecast and spreadsheet before adding a target dashboard. |

**Proposed user** — A B2B manager running weekly reviews with limited RevOps support. Ask them to replay their last missed commitment. Time the work to identify changes and verify them in the CRM. Record which information actually changed a decision.

**Proposed first screen** — Show the review date, source freshness and the change in in-period pipeline. Then list a small number of material changes with owner, amount, old and new date, evidence and a question. For example, a $40,000 commitment moving from March 28 to April 12 reduces March's committed pipeline by $40,000. It does not prove a lost sale. Ask who confirmed the revised date. Separate missing fields and disappeared records from confirmed losses.

**Keep** the existing stack, owner and product filters, drill-down and an explicitly labeled simulation sandbox. **Improve** source dates, scope, list navigation, ranking and auditability. **Retire** the duplicate scoring paths after parity tests, decorative model badges, unverified SHAP action and generic escalation rules. **Introduce** dated imports and reconciled changes first. Delay CRM writes, automated alerts, streaming, LLMs and autonomous agents until observed work justifies their cost.

**Visual direction for review** — Keep the dark slate base and one teal selection color. Use aligned tabular figures, one compact table and a clear selected row. Reserve amber for evidence needing review and red for a confirmed adverse change. Pair color with words. Show old and new values together. Move diagnostics out of the manager's navigation. On small screens put account, owner, amount and change first. Test with long names, unknown accounts, empty filters, keyboard input and zoom. The current dashboard spends its first screen on totals and a nearly uniform risk distribution. It gives no evidence of movement or a credible reason to choose today's first call.

## Prioritized roadmap

Everything below needs direction review before implementation. P0 blocks trustworthy use, P1 tests the core workflow, P2 depends on pilot evidence. Small means a bounded fix, medium spans components, large requires new historical data or operational controls. Targets are proposed acceptance tests.

| Phase and priority | Change and business reason | Effort | Verification |
|---|---|---|---|
| 1 Restore and stabilize · P0 | Reconcile legacy Streamlit files with the owner, consolidate dependency instructions, pin a tested environment and add CI. Avoid a demo that only starts on this laptop. | Small | Fresh checkout builds, pytest passes, Compose starts and a browser opens a filtered deal and switches horizons. |
| 1 · P0 | Validate CSV schema, timestamp, row count and source at startup. Distinguish missing data from an empty pipeline. Hide unsupported explanation controls. | Medium | Missing, stale and malformed fixtures give distinct warnings. No demo action promises SHAP. |
| 2 Improve prediction reliability · P0 | Define the prediction as a win within 28 days among open opportunities at a dated cutoff. Capture immutable snapshots with availability timestamps. Age starts at an observed event. Avoid future labels and censoring. | Large | Mutating later closes, amounts or activities leaves earlier features unchanged. Exclude immature outcomes from evaluation. |
| 2 · P0 | Backtest weekly across successive quarters. Train on matured past labels, tune on a later block, calibrate on a separate block, then freeze for untouched future weeks. Fit defaults and encodings inside each fold. | Large | Record data hash, seed, environment, cutoffs and predictions. Repeat runs match. Overlapping windows stay together in uncertainty estimates. |
| 2 · P1 | Compare constant, stage-and-age, CRM-weighted and manager baselines. Test probability and revenue separately. Model remaining time only if it helps. | Large | Report Brier, reliability plots with counts, top-ten precision, dollar MAE, bias, interval width and empirical 80% coverage by horizon. Require consistent gains over the strongest baseline on held-out quarters with time-block uncertainty. Keep rules if inconclusive. |
| 2 · P1 | Only if a model wins, use one versioned bundle for preprocessing, calibration and inference. Explain the raw model separately from the final calibrated score. | Medium | Stored and served probabilities match on fixed examples. Raw contributions reconstruct the raw score. Mismatched versions fail closed. |
| 3 Develop useful features · P0 | Test two sanitized CSV exports with stable IDs, as-of time, currency, amount, owner, stage, projected close and outcome. Show added, pushed, pulled in, resized, won, lost and unexplained changes. | Medium | Imports are idempotent. Prior balance plus classified changes equals ending balance per currency. Missing rows are investigated. |
| 3 · P1 | Rank a short review list by material change and evidence. Show dollars separately from likelihood. Record whether an item merited discussion. | Medium | Compare with largest-deal sorting in four weekly reviews. At least 7 of the first 10 flags are judged worth discussion by the manager. |
| 3 · P2 | After reconciliation, let managers remove a commitment from a period and compare the gap to goal. Preserve original forecasts and actuals. | Medium | A delayed deal moves once, totals reconcile and undo restores the exact starting view. No target probability until calibration passes. |
| 4 Improve user experience · P1 | Prototype the compact review table, detail evidence and keyboard-accessible filters. Add paging and distinguish filtered totals from whole-pipeline totals. | Medium | Four of five managers identify the largest push, owner and follow-up in under two minutes unaided. Test mobile and desktop at 200% zoom. |
| 5 Prepare for real use · P0 before real data | Add authentication, workspace isolation, access logs, retention, deletion and restore procedures. Start read-only. | Large | Cross-workspace access tests deny reads, logs omit customer fields, and a restore and deletion drill passes. |
| 5 · P1 | Monitor data freshness, job failures, latency and forecast error. Add one read-only CRM connector only if repeated manual exports impede adoption. | Large | Pilot for four weeks. Two teams return for at least three reviews each, median preparation time falls 25%, and failed syncs retain the last dated good snapshot. |

**Decision gate** — First validate the change report with anonymized examples. If managers cannot identify better questions or save time, stop before integration. If that workflow succeeds but ML fails the baseline tests, ship the evidence-based review without predicted odds.
