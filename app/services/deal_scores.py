"""Win chances for the open deals in a weekly export."""

from dataclasses import dataclass, field

import pandas as pd

from app.services.data_loader import DataLoader
from core.changes.report import Export
from models.win_model import is_blank, simplify, to_number


@dataclass
class Score:
    chance: float | None = None
    reasons: list[dict] = field(default_factory=list)
    facts: dict = field(default_factory=dict)
    problem: str | None = None


def _listed(names: list[str]) -> str:
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


def score(data: DataLoader, export: Export) -> tuple[dict[str, Score], dict[str, str]]:
    """Returns (score by deal, reason by currency why its deals have none)."""
    currencies = {d.currency for d in export.deals.values()}
    if data.status().state != "ok":
        return {}, dict.fromkeys(currencies, "No win chances. " + data.status().message)
    fields = data.model.fields

    # Column names match without case, spaces or underscores.
    columns = {simplify(c): c for c in next(iter(export.deals.values())).facts}
    matched = {
        f["key"]: columns.get(simplify(f["key"])) or columns.get(simplify(f["label"]))
        for f in fields
    }
    missing = [f["label"] for f in fields if not matched[f["key"]]]
    if missing:
        return {}, dict.fromkeys(
            currencies,
            f"No win chances. The later export has no column for {_listed(missing)}, "
            "which the model learned from.",
        )
    currency = data.model.details["currency"]
    # Deal sizes in another currency would fall in the wrong ranges.
    sized = any(f["key"] == "amount" for f in fields)
    notes = {
        c: f"No win chances for {c} deals. The model learned from {currency} amounts."
        for c in currencies if sized and c != currency
    }
    deals = [d for d in export.deals.values() if d.outcome == "open" and d.currency not in notes]
    if not deals:
        return {}, notes
    numeric = {f["key"] for f in fields if f["type"] == "number"}

    def read(key, value):
        if is_blank(value):
            return None
        return to_number(value) if key in numeric else value

    facts = [{key: read(key, d.facts[column]) for key, column in matched.items()} for d in deals]
    frame = pd.DataFrame(facts, dtype=object)
    scores = {}
    for deal, given, gaps, (chance, reasons) in zip(
        deals, facts, data.model.cannot_judge(frame), data.model.explain(frame)
    ):
        shown = {k: None if isinstance(v, float) and v != v else v for k, v in given.items()}
        scores[deal.opportunity_id] = (
            Score(facts=shown, problem=f"No win chance, because {_listed(gaps)} is blank.")
            if gaps else Score(chance, reasons, shown)
        )
    return scores, notes
