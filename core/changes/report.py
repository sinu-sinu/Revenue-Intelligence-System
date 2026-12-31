"""Compare two dated pipeline exports and reconcile the difference.

For each currency, over open deals whose projected close falls in the period:

    opening balance + classified changes = closing balance

Amounts are Decimal, so the totals reconcile exactly.
"""

import csv
import io
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from typing import Optional

REQUIRED_COLUMNS = (
    "opportunity_id",
    "as_of",
    "currency",
    "amount",
    "owner",
    "stage",
    "projected_close",
    "outcome",
)
OUTCOMES = ("open", "won", "lost")
ZERO = Decimal(0)

# Display order for the reconciliation table.
CATEGORIES = (
    "added",
    "pushed",
    "pulled_in",
    "resized",
    "won",
    "lost",
    "outcome_changed",
    "missing",
    "unexplained",
)


class ExportError(ValueError):
    """The export cannot be used. `problems` lists every reason found."""

    def __init__(self, problems: list[str]):
        self.problems = problems
        super().__init__("; ".join(problems))


@dataclass(frozen=True)
class Deal:
    opportunity_id: str
    account: str
    owner: str
    stage: str
    currency: str
    amount: Optional[Decimal]
    projected_close: Optional[date]
    outcome: str
    # The whole row, for the win model. A change here is not a pipeline change.
    facts: dict[str, str] = field(default_factory=dict, compare=False, repr=False)


@dataclass(frozen=True)
class Export:
    as_of: datetime
    deals: dict[str, Deal]


@dataclass(frozen=True)
class Period:
    start: date
    end: date  # inclusive

    def __post_init__(self):
        if self.end < self.start:
            raise ValueError("The period ends before it starts.")

    def contains(self, day: Optional[date]) -> bool:
        return day is not None and self.start <= day <= self.end


@dataclass(frozen=True)
class Effect:
    """One classified change and what it did to the in-period balance."""

    category: str
    amount: Decimal = ZERO


@dataclass
class DealChange:
    before: Optional[Deal]
    after: Optional[Deal]
    effects: list[Effect]
    evidence: list[str] = field(default_factory=list)
    question: Optional[str] = None

    @property
    def deal(self) -> Deal:
        return self.after or self.before

    @property
    def period_effect(self) -> Decimal:
        return sum((e.amount for e in self.effects), ZERO)

    @property
    def exposure(self) -> Decimal:
        """Largest amount seen on either side, used to break ranking ties."""
        return max((d.amount or ZERO) for d in (self.before, self.after) if d)


def _parse_as_of(text: str) -> datetime:
    parsed = datetime.fromisoformat(text)
    # Compare wall-clock times. Mixing aware and naive values would raise later.
    return parsed.replace(tzinfo=None)


def parse_export(text: str) -> Export:
    """Parse and validate one CSV export. Raises ExportError."""
    reader = csv.DictReader(io.StringIO(text.lstrip("\ufeff")))
    columns = [c.strip().lower() for c in reader.fieldnames or []]
    missing = [c for c in REQUIRED_COLUMNS if c not in columns]
    if missing:
        raise ExportError([f"Missing columns: {', '.join(missing)}"])
    if len(set(columns)) != len(columns):
        raise ExportError(["The header repeats a column name."])
    reader.fieldnames = columns

    problems: list[str] = []
    deals: dict[str, Deal] = {}
    as_of_values: set[datetime] = set()

    for line, raw in enumerate(reader, start=2):
        if None in raw or None in raw.values():
            problems.append(f"Row {line}: the number of fields does not match the header")
            continue
        row = {key: value.strip() for key, value in raw.items()}
        errors = []

        deal_id = row["opportunity_id"]
        if not deal_id:
            errors.append("opportunity_id is blank")
        elif deal_id in deals:
            errors.append(f"opportunity_id {deal_id} appears more than once")

        try:
            as_of_values.add(_parse_as_of(row["as_of"]))
        except ValueError:
            errors.append(f"as_of '{row['as_of']}' is not an ISO date or time")

        currency = row["currency"].upper()
        if len(currency) != 3 or not currency.isalpha():
            errors.append(f"currency '{row['currency']}' is not a three-letter code")

        amount = None
        if row["amount"]:
            try:
                amount = Decimal(row["amount"])
                if not amount.is_finite() or amount < 0:
                    raise InvalidOperation
            except InvalidOperation:
                errors.append(f"amount '{row['amount']}' is not a plain number of zero or more")

        projected_close = None
        if row["projected_close"]:
            try:
                projected_close = date.fromisoformat(row["projected_close"])
            except ValueError:
                errors.append(
                    f"projected_close '{row['projected_close']}' is not YYYY-MM-DD"
                )

        outcome = row["outcome"].lower()
        if outcome not in OUTCOMES:
            errors.append(f"outcome '{row['outcome']}' is not open, won or lost")

        if errors:
            problems.append(f"Row {line}: {', '.join(errors)}")
            continue

        deals[deal_id] = Deal(
            opportunity_id=deal_id,
            account=row.get("account", ""),
            owner=row["owner"],
            stage=row["stage"],
            currency=currency,
            amount=amount,
            projected_close=projected_close,
            outcome=outcome,
            facts=row,
        )

    if len(as_of_values) > 1:
        problems.append("as_of must be the same on every row")
    if problems:
        raise ExportError(problems)
    if not deals:
        raise ExportError(["The export has a header but no deals."])
    return Export(as_of=as_of_values.pop(), deals=deals)


def quarter_of(day: date) -> Period:
    """Calendar quarter containing the day."""
    first = 3 * ((day.month - 1) // 3) + 1
    start = date(day.year, first, 1)
    following = date(day.year + 1, 1, 1) if first == 10 else date(day.year, first + 3, 1)
    return Period(start, date.fromordinal(following.toordinal() - 1))


def balance_of(deal: Optional[Deal], period: Period) -> Decimal:
    """What one deal adds to the in-period open pipeline."""
    if deal is None or deal.outcome != "open" or not period.contains(deal.projected_close):
        return ZERO
    return deal.amount or ZERO


def _classify(before: Optional[Deal], after: Optional[Deal], period: Period) -> list[Effect]:
    old, new = balance_of(before, period), balance_of(after, period)

    if before is None:
        # A deal first seen already closed never entered the open balance.
        return [Effect("added", new) if after.outcome == "open" else Effect(after.outcome)]
    if after is None:
        # Exports often drop closed deals. Only a vanished open deal needs an answer.
        return [Effect("missing", -old)] if before.outcome == "open" else []

    if before.outcome != "open" or after.outcome != "open":
        if before.outcome == after.outcome:
            return []
        if before.outcome == "open":
            return [Effect(after.outcome, -old)]
        return [Effect("outcome_changed", new)]

    if before.currency != after.currency:
        # The two sides land in different currency reports. See build_report.
        return [Effect("unexplained", new - old)]

    effects = []
    dates = (before.projected_close, after.projected_close)
    amounts = (before.amount, after.amount)
    balance = old

    if dates[0] != dates[1]:
        # Move the date at the old amount, then resize at the new date.
        moved = (before.amount or ZERO) if period.contains(dates[1]) else ZERO
        if None in dates:
            category = "unexplained"
        else:
            category = "pushed" if dates[1] > dates[0] else "pulled_in"
        effects.append(Effect(category, moved - balance))
        balance = moved

    if amounts[0] != amounts[1]:
        category = "unexplained" if None in amounts else "resized"
        effects.append(Effect(category, new - balance))

    return effects


def _money(amount: Optional[Decimal], currency: str) -> str:
    return "blank" if amount is None else f"{currency} {amount:,.2f}".removesuffix(".00")


def _evidence(before: Optional[Deal], after: Optional[Deal]) -> list[str]:
    """State what differs between the files. No inference about the cause."""
    if before is None:
        return ["Not in the earlier export"]
    if after is None:
        return ["In the earlier export, absent from the later one"]

    facts = []
    if before.outcome != after.outcome:
        facts.append(f"Outcome: {before.outcome} to {after.outcome}")
    if before.projected_close != after.projected_close:
        old, new = before.projected_close, after.projected_close
        text = f"Projected close: {old or 'blank'} to {new or 'blank'}"
        if old and new:
            days = abs((new - old).days)
            unit = "day" if days == 1 else "days"
            text += f" ({days} {unit} {'later' if new > old else 'earlier'})"
        facts.append(text)
    if before.amount != after.amount or before.currency != after.currency:
        facts.append(
            f"Amount: {_money(before.amount, before.currency)}"
            f" to {_money(after.amount, after.currency)}"
        )
    if before.stage != after.stage:
        facts.append(f"Stage: {before.stage or 'blank'} to {after.stage or 'blank'}")
    if before.owner != after.owner:
        facts.append(f"Owner: {before.owner or 'blank'} to {after.owner or 'blank'}")
    return facts


def _question(before: Optional[Deal], after: Optional[Deal], effects: list[Effect]) -> Optional[str]:
    """Question for the owner. Confirmed wins and unchanged deals get none."""
    kinds = {e.category for e in effects}
    if "missing" in kinds:
        return "Was this deal closed, merged, deleted or left out of the export?"
    if "lost" in kinds:
        return "What did the buyer say, and does it affect other open deals?"
    if "outcome_changed" in kinds:
        return "Why did a closed outcome change?"
    if "unexplained" in kinds:
        if before.currency != after.currency:
            return "Which currency is correct?"
        if after.projected_close is None:
            return "Why was the projected close removed?"
        if after.amount is None:
            return "Why was the amount removed?"
        return "Where did the newly filled value come from?"
    if "pushed" in kinds:
        return "Who confirmed the revised date?"
    if "pulled_in" in kinds:
        return "What moved the date earlier, and has the buyer agreed?"
    if "resized" in kinds:
        return "What changed in scope or price?"
    if "added" in kinds:
        return "What supports this projected close date?"
    return None


def compare_deal(before: Optional[Deal], after: Optional[Deal], period: Period) -> DealChange:
    effects = _classify(before, after, period)
    return DealChange(
        before, after, effects, _evidence(before, after), _question(before, after, effects)
    )


@dataclass
class CurrencyReport:
    currency: str
    opening: Decimal
    closing: Decimal
    changes: list[DealChange]  # every classified change, most material first
    review: list[DealChange]  # the short list to discuss
    largest: list[DealChange]  # largest open deals, changed or not, as a baseline
    data_gaps: dict[str, int]

    @property
    def bridge(self) -> list[dict]:
        rows = []
        for category in CATEGORIES:
            effects = [
                e for c in self.changes for e in c.effects if e.category == category
            ]
            if effects:
                rows.append(
                    {
                        "category": category,
                        "deals": len(effects),
                        "added": sum((e.amount for e in effects if e.amount > 0), ZERO),
                        "removed": sum((e.amount for e in effects if e.amount < 0), ZERO),
                        "net": sum((e.amount for e in effects), ZERO),
                    }
                )
        return rows

    @property
    def unreconciled(self) -> Decimal:
        """Always zero unless the classification has a bug."""
        return self.closing - self.opening - sum((r["net"] for r in self.bridge), ZERO)


def build_report(
    earlier: Export, later: Export, period: Period, review_size: int = 10
) -> list[CurrencyReport]:
    """Build one report per currency. Amounts are never added across currencies."""
    if later.as_of <= earlier.as_of:
        raise ValueError("The later export must have a later as_of than the earlier one.")

    pairs: dict[str, list[DealChange]] = defaultdict(list)
    for deal_id in sorted(earlier.deals.keys() | later.deals.keys()):
        before, after = earlier.deals.get(deal_id), later.deals.get(deal_id)
        change = compare_deal(before, after, period)
        if (
            before
            and after
            and before.currency != after.currency
            and before.outcome == "open"
            and (old := balance_of(before, period))
        ):
            # Take the old balance out of the old currency's report.
            pairs[before.currency].append(
                DealChange(before, after, [Effect("unexplained", -old)],
                           change.evidence, change.question)
            )
            change.effects = [
                Effect(e.category, balance_of(after, period)) for e in change.effects
            ]
        pairs[change.deal.currency].append(change)

    reports = []
    for currency, group in sorted(pairs.items()):
        before = [d for d in earlier.deals.values() if d.currency == currency]
        after = [d for d in later.deals.values() if d.currency == currency]
        changes = sorted(
            (c for c in group if c.effects),
            key=lambda c: (-abs(c.period_effect), -c.exposure, c.deal.opportunity_id),
        )
        still_open = [
            c for c in group
            if c.after and c.after.outcome == "open" and c.after.currency == currency
        ]
        open_now = [c.after for c in still_open]
        reports.append(
            CurrencyReport(
                currency=currency,
                opening=sum((balance_of(d, period) for d in before), ZERO),
                closing=sum((balance_of(d, period) for d in after), ZERO),
                changes=changes,
                review=[
                    c for c in changes
                    if c.question and (c.period_effect or _touches(c, period))
                ][:review_size],
                largest=sorted(
                    still_open, key=lambda c: (-(c.after.amount or ZERO), c.deal.opportunity_id)
                )[:review_size],
                data_gaps={
                    "amount": sum(d.amount is None for d in open_now),
                    "projected_close": sum(d.projected_close is None for d in open_now),
                    "owner": sum(not d.owner for d in open_now),
                },
            )
        )
    return reports


def _touches(change: DealChange, period: Period) -> bool:
    """True if the deal was due in the period on either side, or its date is unknown."""
    return any(
        d and (d.projected_close is None or period.contains(d.projected_close))
        for d in (change.before, change.after)
    )
