# Frame color policy comparison

Sources: 9; cases: 18720.

| Variant | Accepted | Rejected | Wrong resource measurements |
|---|---:|---:|---:|
| Current detector | 1307 | 17413 | 7 |
| Body geometry only | 10358 | 8362 | 46 |

- Body-only accepts / current rejects: 9061
- Current accepts / body-only rejects: 10
- Body-only accepted body overlaps: 1571
- Of these, wrong measurements: 46
- Of these, correct measurements: 1525

See summary.json for per-source and per-zone breakdowns; cases.csv lists individual cases.
This is a controlled comparison at known HUD positions, not a full anchor-free scene search.
