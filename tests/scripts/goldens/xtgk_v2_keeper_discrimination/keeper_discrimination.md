# xT-GK v2 keeper discrimination -- gradientsports (FAITHFUL V_opp)
- rho variant: `variant:gs` * GK-distribution actions: **240** * min 20 dist/keeper * V_opp fit on FULL cohort (descriptive spread)

| metric | ICC (action-level) | CV (means, unstable) | n keepers |
|---|---|---|---|
| **xt_gk_v2** | **0.0066** | 0.121 | 4 |
| v1 (c.xt_gk) | nan | nan | 0 |

> ICC = between-keeper variance / total (action-level; NOT per-keeper means). Higher = separates keepers more. CV = std/|mean| of per-keeper means (secondary; unstable when the metric mean ~ 0). **S3: report whatever it shows** -- if v2's ICC ~ v1's, v2 is still keeper-flat on the faithful metric.

### xt_gk_v2 top keepers (per-action mean; face validity -- the owner's coaching eye)
| # | player_key | v2 mean | n |
|---|---|---|---|
| 1 | `1321` | -0.1748 | 60 |
| 2 | `1323` | -0.2208 | 60 |
| 3 | `1320` | -0.2322 | 60 |
| 4 | `1322` | -0.2447 | 60 |

---
