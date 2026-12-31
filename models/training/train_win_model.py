"""Rebuild the sample dataset the app starts with.

    python -m models.training.train_win_model

The data is IBM's "Sales Win/Loss" sample: 78,025 closed opportunities. It has no dates,
so deals are ordered by opportunity number, which is probably close to creation order.

To learn from your own deals, upload them on the app's Data page instead.
"""

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

import pandas as pd

from models.training.dataset_trainer import Dataset, range_names, save, train

FOLDER = Path(__file__).resolve().parents[1] / "datasets" / "ibm"
SOURCE_URL = (
    "https://raw.githubusercontent.com/vkrit/data-science-class/"
    "73782b28f91fc12131d96020fb7112028360f75c/WA_Fn-UseC_-Sales-Win-Loss.csv"
)
SOURCE_SHA256 = "31afdb83aa46b54f62f5cdbfe1ccf00f395266254a0249c96ceef8522cc12b24"
RAW = Path("data/raw/ibm_sales_win_loss.csv")

COLUMNS = {
    "Opportunity Number": "opportunity_id",
    "Supplies Subgroup": "product",
    "Region": "region",
    "Route To Market": "channel",
    "Competitor Type": "competitor",
    "Opportunity Amount USD": "amount",
    "Revenue From Client Past Two Years": "past_purchases",
    "Opportunity Result": "outcome",
}
# The source gives purchase bands from 0 to 4 without their limits.
PURCHASES = ["None", "Lowest band", "Second band", "Third band", "Highest band"]
SIZE_STARTS = [1, 5_000, 10_000, 25_000, 50_000, 100_000, 250_000, 500_000]
FIELDS = [
    {"key": "product", "label": "Product", "type": "choice"},
    {"key": "region", "label": "Region", "type": "choice"},
    {"key": "channel", "label": "Sales channel", "type": "choice"},
    {"key": "competitor", "label": "Competitor", "type": "choice"},
    {"key": "amount", "label": "Deal size", "type": "number", "starts": SIZE_STARTS,
     "names": range_names(SIZE_STARTS, "USD", zero=True)},
    {"key": "past_purchases", "label": "Past purchases", "type": "choice", "ordered": True,
     "choices": PURCHASES},
]
# Only known once a deal has moved or closed, so a live prediction could not use them.
LEFT_OUT = [
    "Elapsed Days In Sales Stage",
    "Sales Stage Change Count",
    "Total Days Identified Through Closing",
    "Total Days Identified Through Qualified",
    "Ratio Days Identified To Total Days",
    "Ratio Days Validated To Total Days",
    "Ratio Days Qualified To Total Days",
]
# Client size was not recorded for the later half of the deals (always 1), and product
# group only repeats the product. Neither helped on the calibration deals.
NOTES = [
    "The data has no dates. The test deals are the ones with the highest deal numbers, "
    "which are probably the newest.",
    "Exact amounts won far more often than round ones, probably because they were corrected "
    "after a win. That is why only the size range counts.",
]


def fetch(path: Path = RAW) -> Path:
    """Download the data once, and refuse a file that is not the one tested here."""
    if not path.exists():
        print(f"Downloading {SOURCE_URL}")
        with urllib.request.urlopen(SOURCE_URL, timeout=60) as response:
            content = response.read()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SOURCE_SHA256:
        raise ValueError(f"{path} is not the expected file. Delete it and run this again.")
    return path


def load(path: Path) -> Dataset:
    # "None" is a competitor type here, not a blank.
    deals = pd.read_csv(path, usecols=list(COLUMNS), keep_default_na=False).rename(columns=COLUMNS)
    deals = deals.drop_duplicates("opportunity_id").sort_values("opportunity_id")
    deals["channel"] = deals["channel"].replace({"Fields Sales": "Field Sales"})
    deals["past_purchases"] = deals["past_purchases"].map(dict(enumerate(PURCHASES)))
    deals["won"] = deals.pop("outcome").eq("Won")
    return Dataset(
        name="IBM sample deals",
        currency="USD",
        deals=deals,
        fields=FIELDS,
        ordered_by="deal number",
        left_out=LEFT_OUT,
        notes=NOTES,
        source={"url": SOURCE_URL, "sha256": SOURCE_SHA256},
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=FOLDER)
    args = parser.parse_args()
    result = train(load(fetch()))
    if not result.useful:
        raise SystemExit("The model does not beat the simple methods, so nothing was saved.")
    save(result, args.folder)
    print(json.dumps(result.model.details["metrics"], indent=2))


if __name__ == "__main__":
    main()
