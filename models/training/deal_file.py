"""Read a CSV of closed deals with any columns, and guess what each column is."""

import csv
import io
import re
from dataclasses import dataclass, field

import pandas as pd

from models.training.dataset_trainer import Dataset, TrainingError
from models.win_model import is_blank, simplify, to_number

MAX_COLUMNS = 200
RESERVED = {"opportunity_id", "won", "win_chance"}

# Columns that usually change, or appear only, after a deal moves on.
_LATER = re.compile(
    r"clos|\bwon\b|\blost\b|\bloss|reason|stage|status|outcome|result|probab|forecast|elapsed"
    r"|\bdays?\b|duration|cycle|\blast (?!name)|modified|updated|activit|signed|invoice|commission"
)
_RESULT = re.compile(r"result|outcome|status|stage|\bwon\b|win")
_AMOUNT = re.compile(r"amount|value|revenue|price|\bacv\b|\barr\b|\btcv\b|deal size")
_CREATED = re.compile(r"creat|open|engage|start|added|entered")
_ID = re.compile(r"\bid\b|number|\bno\b|\bkey\b")
_WON = re.compile(r"\bwon\b|\bwin\b|success")
_LOST = re.compile(r"\blost\b|\bloss\b|\blose\b|unsuccess")
_ISO = re.compile(r"(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})(?:[T ].*)?")
_SLASHED = re.compile(r"(\d{1,2})[-/.](\d{1,2})[-/.](\d{4})(?:[ T].*)?")


@dataclass
class Choices:
    """What the person confirmed on the matching screen."""

    result: str
    won: list[str]
    lost: list[str]
    facts: list[str]
    name: str
    currency: str = "USD"
    amount: str | None = None
    created: str | None = None
    day_first: bool | None = None
    deal_id: str | None = None
    keep: list[str] = field(default_factory=list)  # facts kept despite the warning


def _words(name: str) -> str:
    """ "CloseDate", "close_date" and "Close Date" all read as "close date"."""
    name = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name)
    return re.sub(r"[^\w]+|_+", " ", name).strip().casefold()


def read_table(text: str) -> pd.DataFrame:
    """Every value as text. Raises TrainingError."""
    text = text.lstrip("\ufeff")
    header = text.split("\n", 1)[0]
    delimiter = max(",;\t", key=header.count)
    try:
        names = [n.strip() for n in next(csv.reader(io.StringIO(header), delimiter=delimiter), [])]
        table = pd.read_csv(
            io.StringIO(text), sep=delimiter, dtype=str, keep_default_na=False,
            header=0, names=names if len(set(names)) == len(names) else None, index_col=False,
        )
    except (ValueError, csv.Error) as error:
        raise TrainingError(f"The file cannot be read as CSV ({error}).")
    if len(names) < 2:
        raise TrainingError("The file has one column. Save it as CSV with a header row.")
    if "" in names:
        raise TrainingError(f"Column {names.index('') + 1} has no name. Give every column a name.")
    simple = [simplify(n) for n in names]
    if len(set(simple)) != len(simple):
        twice = next(n for n, s in zip(names, simple) if simple.count(s) > 1)
        raise TrainingError(f"Two columns are named {twice}. Give each one its own name.")
    if len(names) > MAX_COLUMNS:
        raise TrainingError(f"The file has more than {MAX_COLUMNS} columns. Remove some first.")
    if table.empty:
        raise TrainingError("The file has a header but no deals.")
    # Short rows leave the last columns empty.
    return table.fillna("").apply(lambda column: column.str.strip())


def _decimal_comma(values: pd.Series) -> bool:
    return bool(
        values.str.contains(r",\d{1,2}\D*$", regex=True).any()
        and not values.str.contains(r"\.\d{1,2}\D*$", regex=True).any()
    )


def read_numbers(values: pd.Series) -> pd.Series:
    comma = _decimal_comma(values)
    return values.map(lambda v: to_number(v, comma))


def _day_first(values: pd.Series) -> bool | None:
    """Whether 03/04/2026 means 3 April. None if every date fits both ways."""
    parts = values.str.extract(_SLASHED).dropna().astype(int)
    if (parts[0] > 12).any():
        return True
    if (parts[1] > 12).any():
        return False
    return None


def read_dates(values: pd.Series, day_first: bool | None) -> pd.Series:
    iso = values.str.extract(rf"^{_ISO.pattern}$").astype("string")
    slashed = values.str.extract(rf"^{_SLASHED.pattern}$").astype("string")
    day, month = (0, 1) if day_first else (1, 0)
    year = iso[0].fillna(slashed[2])
    text = year + "-" + iso[1].fillna(slashed[month]) + "-" + iso[2].fillna(slashed[day])
    return pd.to_datetime(text, format="%Y-%m-%d", errors="coerce")


def _is_date(values: pd.Series) -> bool:
    sample = values.head(2000)
    return bool((sample.str.fullmatch(_ISO) | sample.str.fullmatch(_SLASHED)).mean() > 0.9)


def inspect(table: pd.DataFrame) -> dict:
    """Describe the columns and guess their roles, for a person to confirm."""
    columns = []
    for name in table.columns:
        values = table[name]
        filled = values[~values.map(is_blank)]
        distinct = filled.nunique()
        words = _words(name)
        if filled.empty:
            kind = "blank"
        elif _is_date(filled):
            kind = "date"
        elif filled.head(2000).map(to_number).notna().mean() > 0.95 or (
            _decimal_comma(filled) and read_numbers(filled.head(2000)).notna().mean() > 0.95
        ):
            kind = "number"
        else:
            kind = "choice"

        why = None  # why it starts unticked
        if kind == "blank":
            why = "Every row is blank."
        elif _LATER.search(words):
            why = "Usually known only later in the deal, so it could give the result away."
        elif kind == "date":
            why = "Dates are used for order, not as a fact."
        elif distinct < 2:
            why = "Every deal has the same value."
        elif (kind == "choice" and distinct > max(100, len(filled) * 0.2)) or (
            _ID.search(words) and distinct > len(filled) * 0.5
        ):
            why = "Almost every deal has its own value."
        columns.append({
            "name": name,
            "kind": kind,
            "distinct": int(distinct),
            "blank": round(1 - len(filled) / len(values), 3),
            "examples": [str(v)[:60] for v in filled.drop_duplicates().head(3)],
            # Enough to choose which values mean won and lost.
            "values": filled.value_counts().index.tolist() if distinct <= 30 else [],
            "day_first": _day_first(filled) if kind == "date" else None,
            "ambiguous_dates": bool(
                kind == "date" and _day_first(filled) is None
                and filled.str.fullmatch(_SLASHED).any()
            ),
            "tick": why is None,
            "why_not": why,
        })

    by_name = {c["name"]: c for c in columns}

    def pick(kinds, pattern, allowed=lambda c: True):
        for c in columns:
            if c["kind"] in kinds and pattern.search(_words(c["name"])) and allowed(c):
                return c["name"]
        return None

    guess = {"result": None, "won": [], "lost": []}
    for c in columns:
        # "Closed Lost - no win" should not count as a win.
        lost = [v for v in c["values"] if _LOST.search(v.casefold())]
        won = [v for v in c["values"] if _WON.search(v.casefold()) and v not in lost]
        if won and lost:
            guess = {"result": c["name"], "won": won, "lost": lost}
            break
    else:
        for c in columns:
            simple = {v.casefold(): v for v in c["values"]}
            for yes, no in (("true", "false"), ("yes", "no"), ("1", "0"), ("y", "n")):
                if set(simple) == {yes, no} and _RESULT.search(_words(c["name"])):
                    guess = {"result": c["name"], "won": [simple[yes]], "lost": [simple[no]]}

    not_later = lambda c: not _LATER.search(_words(c["name"]))  # noqa: E731
    guess["amount"] = pick({"number"}, re.compile("amount"), not_later) or pick(
        {"number"}, _AMOUNT, lambda c: not_later(c) and c["distinct"] > 10
    )
    guess["created"] = pick({"date"}, _CREATED, not_later)
    guess["deal_id"] = pick(
        {"choice", "number"}, _ID, lambda c: c["distinct"] > 0.9 * len(table)
    )
    roles = {guess["result"], guess["amount"], guess["created"], guess["deal_id"]}
    guess["facts"] = [n for n, c in by_name.items() if c["tick"] and n not in roles]
    return {"rows": len(table), "columns": columns, "guess": guess}


def _key(name: str, taken: set[str]) -> str:
    key = "_".join(_words(name).split()) or "fact"
    if key in RESERVED or key == "amount":
        key += "_fact"
    while key in taken:
        key += "_"
    return key


def build(table: pd.DataFrame, choices: Choices) -> tuple[Dataset, dict]:
    """Turn the confirmed columns into a dataset. Returns it with counts of skipped rows."""
    named = [choices.result, choices.amount, choices.created, choices.deal_id, *choices.facts]
    unknown = [n for n in named if n and n not in table.columns]
    if unknown:
        raise TrainingError(f"The file has no column named {unknown[0]}.")
    if not choices.won or not choices.lost or set(choices.won) & set(choices.lost):
        raise TrainingError("Choose at least one value for won and a different one for lost.")
    roles = {choices.result, choices.amount, choices.created, choices.deal_id}
    facts = [n for n in dict.fromkeys(choices.facts) if n not in roles]

    result = table[choices.result]
    closed = result.isin([*choices.won, *choices.lost])
    skipped = {"open": int((~closed).sum()), "no_date": 0, "repeated": 0}
    table, result = table[closed], result[closed]
    deals = pd.DataFrame({"won": result.isin(choices.won)}, index=table.index)
    if choices.deal_id:
        deals["opportunity_id"] = table[choices.deal_id]
        blank = deals.opportunity_id.eq("")
        deals.loc[blank, "opportunity_id"] = [f"row {i + 2}" for i in deals.index[blank]]
    else:
        deals["opportunity_id"] = [f"row {i + 2}" for i in deals.index]

    fields, taken = [], set()
    if choices.amount:
        numbers = read_numbers(table[choices.amount])
        filled = ~table[choices.amount].map(is_blank)
        if filled.any() and numbers[filled].isna().mean() > 0.05:
            raise TrainingError(f"{choices.amount} has values that are not numbers.")
        deals["amount"] = numbers.where(numbers >= 0)
        fields.append({"key": "amount", "label": "Deal size", "type": "number"})
        taken.add("amount")
    for name in facts:
        key = _key(name, taken)
        taken.add(key)
        values = table[name]
        filled = values[~values.map(is_blank)]
        numbers = read_numbers(values)
        numeric = len(filled) > 0 and numbers[filled.index].notna().mean() > 0.95
        deals[key] = numbers if numeric else values
        # The label doubles as the column name to look for in a weekly export.
        fields.append({"key": key, "label": name, "type": "number" if numeric else "choice"})

    ordered_by = None
    if choices.created:
        texts = table[choices.created]
        # The dates themselves settle it when they can.
        day_first = _day_first(texts)
        if day_first is None:
            day_first = choices.day_first
        if day_first is None and texts.str.fullmatch(_SLASHED).any():
            raise TrainingError(
                f"{choices.created} has dates such as {texts.iloc[0]}. "
                "Say whether the day or the month comes first."
            )
        created = read_dates(texts, day_first)
        if created.isna().mean() > 0.1:
            raise TrainingError(
                f"{choices.created} has dates the app cannot read. Use a format such as 2026-03-31."
            )
        skipped["no_date"] = int(created.isna().sum())
        deals = deals.assign(_created=created).dropna(subset=["_created"])
        deals = deals.sort_values(["_created", "opportunity_id"], kind="stable").drop(columns="_created")
        ordered_by = "created date"
    repeated = deals.opportunity_id.duplicated()
    skipped["repeated"] = int(repeated.sum())
    deals = deals[~repeated]

    used = {*facts, *roles}
    return Dataset(
        name=choices.name,
        currency=choices.currency,
        deals=deals,
        fields=fields,
        ordered_by=ordered_by,
        left_out=[c for c in table.columns if c not in used],
    ), skipped
