# Sample exports

Two fictional weekly exports, as of 20 and 27 March 2026. The accounts, owners and amounts are invented. The change report uses them until you import an export of your own.

To make your own file, use these columns:

| Column | Value |
|---|---|
| `opportunity_id` | Stable CRM ID. Unique in each file |
| `as_of` | ISO date or time of the export. The same on every row |
| `currency` | Three-letter code |
| `amount` | Plain number, no symbol or thousands separator. May be blank |
| `owner` | Name or alias. May be blank |
| `stage` | Your CRM stage name |
| `projected_close` | `YYYY-MM-DD`. May be blank |
| `outcome` | `open`, `won` or `lost` |
| `account` | Optional name or alias |

## Columns for win chances

Add the facts your win model learned from, as extra columns. Case, spaces and underscores in their names do not matter. The app uses the `amount` column above for deal size.

The IBM sample needs `product`, `region`, `channel`, `competitor` and `past_purchases`. These two files have made-up values for them. If you use your own closed deals, the **Learned from** page lists the columns.

Without these columns, or for deals in another currency, the report still works but shows no win chances.

## Before you import

The report ignores other columns, but the whole file is stored. Remove anything you don't need before importing.
