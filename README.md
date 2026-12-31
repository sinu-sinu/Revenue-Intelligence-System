# Revenue Intelligence System

An app for sales managers preparing for a weekly pipeline meeting. It answers two questions:

- **What changed?** Compare two weekly exports from your CRM, see which open deals moved, and get a question for each deal's owner.
- **Will this deal close?** See each open deal's win chance and the reasons behind it.

The win chances come from a model that learns from closed deals. It starts with IBM's public sample, and you can [give it your own](#use-your-own-closed-deals).

![Pipeline changes](docs/screenshots/pipeline-changes.png)

This is a local demo. It has no login, so import anonymized exports only. The [revival plan](REVIVAL_PLAN.md) covers the evidence behind it and what comes next.

## Run it

You need Python 3.12 and Node.js 22.

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
python -m pip install -c constraints.txt -e ".[api,test]"
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

In a second terminal:

```bash
cd frontend
npm ci
npm run dev
```

Open http://localhost:3000. The API docs are at http://localhost:8000/docs.

With Docker, run `docker compose -f docker/docker-compose.yml up --build` instead.

## What changed

The report shows deals that were pushed, pulled in, resized, won, lost or missing. The changes add up to the difference in pipeline. It starts with made-up sample exports. Choose **How to read this page** for a short guide to the bars and dots.

To compare your own:

1. Export open and recently closed deals from your CRM on two dates.
2. Match the columns in [the sample exports guide](dataset/sample_exports/README.md).
3. Choose **Import exports** and select both files.

The report covers the later export's calendar quarter until you set other dates. Each currency is reported separately. If a file has errors, the app lists the rows to fix and imports nothing from it.

Copies are kept in `data/snapshots/`, which Git and Docker images ignore. To remove an export, delete its file there.

## Win chance

Pick a deal on **What changed** and choose **Try changes to this deal**, or open **Win chance** and enter a deal yourself. The chance updates as you type.

![Win chance](docs/screenshots/win-chance.png)

A chance of 24% means that of 100 deals like this one, about 24 would close. It says whether a deal may close, not when.

**How accurate is this?** opens a page that compares the model's past estimates with what really happened.

## Use your own closed deals

1. Open **Learned from** at the top right and choose **Upload closed deals**.
2. Pick a CSV from your CRM. Any column names work.
3. Check the app's guesses: which column holds the result, what counts as won and lost, and which facts to learn from.
4. Choose **Learn from these deals**. The app trains a model, tests it on deals it had not seen, and starts using it.

![Match your columns](docs/screenshots/own-deals.png)

The file needs at least 400 closed deals, with 100 or more won and 100 or more lost. A created date makes the test fairer, because the app can then test on the newest deals.

The app protects you from results that look better than they are:

- Columns that are usually filled in later, such as a loss reason or close date, start unticked.
- If a fact almost gives the result away, the app stops and asks about it.
- If the model does no better than a simple rule, the app says so and keeps the current one.

To see win chances on **What changed**, your weekly exports need the same fact columns as your closed deals.

Everything stays on your computer. After learning, the app deletes the uploaded file. It keeps the model and up to 2,000 test deals in `data/datasets/`, which Git and Docker images ignore. You can switch, rename or delete datasets on the same page.

## The IBM sample

IBM's "Sales Win/Loss" sample has about 78,000 closed deals. The LightGBM model was tested on 19,458 of them that it had not seen:

| Method | Ranking score (AUC, higher is better) | Error (Brier, lower is better) | Won among its top tenth |
|---|---:|---:|---:|
| LightGBM | 0.80 | 0.150 | 81% |
| LightGBM without past purchases | 0.70 | 0.183 | 53% |
| Win rate by past purchases | 0.65 | 0.167 | 76% |
| Always guess the average | 0.50 | 0.199 | 27% |

![Accuracy](docs/screenshots/accuracy.png)

Know its limits before you rely on it:

- It learned from one company's deals. Use your own for real decisions.
- It uses a deal's size range, not its exact amount. Outside the test deals, exact amounts won 37% of the time and round tens of thousands won 9%, probably because amounts were corrected after a win. With exact amounts the model scored 0.84, but it was probably reading part of the answer.
- Past purchases matter most. If IBM updated that figure after deals closed, the row without it is the fairer result.
- Its chances run low: they average 20%, while 27% of the test deals closed.
- IBM's file does not say whether the deals are real, and no license was found for it. This repo includes 2,000 of its deals in `models/datasets/ibm/`, and the MIT license below does not cover them. Check this before any commercial use.

To rebuild it, run `python -m models.training.train_win_model`. The script downloads the data to `data/raw/`, which Git ignores. XGBoost scored slightly lower in a comparison, and averaging LightGBM with XGBoost and CatBoost gained almost nothing.

### Earlier experiments

Before the win model, the app showed scores from a formula with random noise on 2016–2017 sample deals. A [dated backtest](experiments/backtest/report.json) found that LightGBM could not beat simple baselines on that data. To repeat it, run `python -m models.evaluation.backtest`.

The older scripts in `models/training/` (`train_pipeline`, `win_probability`, `time_to_close` and `tune_hyperparams`) leak future outcomes into their features. Their metrics are not valid.

## Interface rules

Colors, type sizes and corner radii live in `frontend/src/style.css` and `frontend/tailwind.config.js`. Tailwind's default palette is switched off, so new screens can only use these tokens.

- Blue means up: money entering the period, or a fact that raises a win chance. Rust means down. Nothing else uses them. The one exception is the focus outline. Won deals stay neutral.
- On a date line, a hollow dot is the old close date and a solid dot is the new one.
- Every page opens with `PageBand`, and its headline states the result where there is one.
- Warnings use `Notice`, tables sit on a `.sheet`, and buttons and inputs use `.btn` and `.field`.

## Check your changes

```bash
python -m pytest -o addopts= -q
npm --prefix frontend run build
```

CI runs both, then starts the containers and requests a report through Nginx.

## Where things are

| Path | Contents |
|---|---|
| `core/changes/` | Export validation, change classification and local storage |
| `api/` | FastAPI routes |
| `frontend/src/` | Vue 3 app |
| `models/evaluation/backtest.py` | Dated backtest |
| `models/win_model.py` | The win model: predictions and reasons |
| `models/training/deal_file.py` | Reads a CSV of closed deals and guesses its columns |
| `models/training/dataset_trainer.py` | Trains and tests a model on any closed deals |
| `models/training/train_win_model.py` | Downloads and rebuilds the IBM sample |
| `models/datasets/ibm/` | The IBM sample's model and test deals |
| `app/services/` | Stores and checks datasets, and scores weekly exports |
| `dataset/` | Sample data |

## Author

**SINU** 

- GitHub: [sinu-sinu](https://github.com/sinu-sinu)
- LinkedIn: [sinu-sinu](https://linkedin.com/in/sinu-sinu)
- Email: sinu28.sinu@gmail.com

## License

MIT
