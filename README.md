# Revenue Intelligence System

A sales app with three pages:

- **Pipeline changes** compares two weekly exports from your CRM and shows which deals moved.
- **Win chance** estimates how likely a deal is to close, and why.
- **Model test** shows how often those estimates were right.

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

## Pipeline changes

The report shows deals that were pushed, pulled in, resized, won, lost or missing. The changes add up to the difference in pipeline, and each one comes with a question for the deal's owner. It starts with made-up sample exports.

To compare your own:

1. Export open and recently closed deals from your CRM on two dates.
2. Match the columns in [the sample exports guide](dataset/sample_exports/README.md).
3. Choose **Import exports** and select both files.

The report covers the later export's calendar quarter until you set other dates. Each currency is reported separately. If a file has errors, the app lists the rows to fix and imports nothing from it.

Copies are kept in `data/snapshots/`, which Git and Docker images ignore. To remove an export, delete its file there.

## Win chance

Enter a deal's amount, product, region, sales channel, competitor and the client's past purchases. The chance updates as you type, and the page shows what raises or lowers it.

![Win chance](docs/screenshots/win-chance.png)

The estimates come from a LightGBM model. It learned from IBM's "Sales Win/Loss" sample, a file of about 78,000 closed deals. It was then tested on 19,458 of those deals that it had not seen:

| Method | Ranking score (AUC, higher is better) | Error (Brier, lower is better) | Won among its top tenth |
|---|---:|---:|---:|
| LightGBM | 0.80 | 0.150 | 81% |
| LightGBM without past purchases | 0.70 | 0.183 | 53% |
| Win rate by past purchases | 0.65 | 0.167 | 76% |
| Always guess the average | 0.50 | 0.199 | 27% |

![Model test](docs/screenshots/model-test.png)

Know its limits before you rely on it:

- It learned from one company's deals. Another company needs its own closed deals to train on.
- It uses a deal's size range, not its exact amount. Outside the test deals, exact amounts won 37% of the time and round tens of thousands won 9%, probably because amounts were corrected after a win. With exact amounts the model scored 0.84, but it was probably reading part of the answer.
- Past purchases matter most. If IBM updated that figure after deals closed, the row without it is the fairer result.
- The data has no dates, so the model cannot say when a deal will close.
- Predictions run low: they average 20%, while 27% of the test deals closed.
- IBM's file does not say whether the deals are real, and no license was found for it. This repo includes 2,000 of its deals in `data/predictions/`, and the MIT license below does not cover them. Check this before any commercial use.

To train it again, run `python -m models.training.train_win_model`. The script downloads the data to `data/raw/`, which Git ignores, and saves nothing unless the model has a lower error than both simple methods. XGBoost scored slightly lower in a comparison, and averaging LightGBM with XGBoost and CatBoost gained almost nothing.

### Earlier experiments

Before this model, the app showed scores from a formula with random noise on 2016–2017 sample deals. A [dated backtest](experiments/backtest/report.json) found that LightGBM could not beat simple baselines on that data. To repeat it, run `python -m models.evaluation.backtest`.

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
| `models/training/train_win_model.py` | Downloads the data, trains, tests and saves the model |
| `app/services/` | Loads and checks the model and its test deals |
| `dataset/` | Sample data |

## Author

**SINU** 

- GitHub: [sinu-sinu](https://github.com/sinu-sinu)
- LinkedIn: [sinu-sinu](https://linkedin.com/in/sinu-sinu)
- Email: sinu28.sinu@gmail.com

## License

MIT
