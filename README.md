# Revenue Intelligence System

Compare two weekly pipeline exports and see what moved: deals pushed, pulled in, resized, won, lost or missing. Every change adds up to the difference in pipeline, and each one comes with a question for the owner.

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

## Compare your own exports

1. Export open and recently closed deals from your CRM on two dates.
2. Match the columns in [the sample exports guide](dataset/sample_exports/README.md).
3. Choose **Import exports** and select both files.

The report covers the later export's calendar quarter until you set other dates. Each currency is reported separately. If a file has errors, the app lists the rows to fix and imports nothing from it.

Copies are kept in `data/snapshots/`, which Git and Docker images ignore. To remove an export, delete its file there.

## The sandbox

The Sandbox pages show an older experiment: rule-based scores and a simulated forecast on 2016–2017 sample deals. Do not use them to commit revenue or judge a rep.

**Scored deals** lists the 1,589 sample deals in the Engaging stage, with filters for level, account, owner, product and score.

![Scored deals](docs/screenshots/risk-dashboard.png)

**Deal detail** shows the rules that raised one deal's score.

![Deal detail](docs/screenshots/deal-detail.png)

**Forecast** simulates sales over 4 to 26 weeks. How often real sales land inside its range is unknown.

![Forecast](docs/screenshots/forecast.png)

A dated backtest found no reason to replace the rules with a trained model. It asked which open deals would be won within 28 days, using only what was known at each weekly cutoff:

| Held-out quarter | Brier, best simple baseline | Brier, LightGBM |
|---|---:|---:|
| 2017 Q3 | 0.106 | 0.122 |
| 2017 Q4 | 0.098 | 0.100 |

Lower is better. To repeat it, run `python -m models.evaluation.backtest`. Details are in [the report](experiments/backtest/report.json).

The older scripts in `models/training/` leak future outcomes into their features. Their metrics are not valid.

## Interface rules

Colors, type sizes and corner radii live in `frontend/src/style.css` and `frontend/tailwind.config.js`. Tailwind's default palette is switched off, so new screens can only use these tokens.

- Blue means money entering the period and rust means money leaving it. Nothing else uses them, except the blue focus outline. Won deals stay neutral.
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
| `app/services/` | Loader for the sandbox data |
| `dataset/` | Sample data |

## Author

**SINU** 

- GitHub: [sinu-sinu](https://github.com/sinu-sinu)
- LinkedIn: [sinu-sinu](https://linkedin.com/in/sinu-sinu)
- Email: sinu28.sinu@gmail.com

## License

MIT
