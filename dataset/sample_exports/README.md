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

The report ignores extra columns, but the whole file is stored. Remove anything you don't need before importing.
