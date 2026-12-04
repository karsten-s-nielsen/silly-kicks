# xT-GK v2 construct-validity -- gradientsports (FAITHFUL V_opp)
- rho variant: `variant:gs` * GK-distribution test rows: **90** * V_opp = faithful observed-post-turnover, possession-bound, TRAIN-fit

| metric | AUC | n |
|---|---|---|
| **xt_gk_v2** | 0.4385 | 90 |
| raw_completion | 0.5000 | 90 |
| destination_xt | 0.3975 | 90 |
| v1_stored (c.xt_gk) | nan | 0 |
| xt_gk_v2 (on v1-covered rows) | nan | 0 |

**LIFT** (v2 - max baseline, full GK-test): **-0.0615**

**v2 vs v1 (matched rows):** v2 nan vs v1 nan (d +nan)

### Component decomposition (did the faithful V_opp un-swamp rho*dV?)
| term | \|mean\| share |
|---|---|
| position | 45% |
| pev | 0% |
| retention_loss | 55% |
| dzv | 0% |

AUC (harness target): **rho*dV alone 0.2389** * +retention 0.4385 * full 0.4385

### R1 deep-cell disentanglement (V_opp, train-fit; mean over terciles)
| zone | possession-bound (prod) | mirror (proxy) | 10s (sens.) | native n | level |
|---|---|---|---|---|---|
| 176 | 0.0000 | 0.0000 | 0.0000 | 0 | -1 |
| 177 | 0.0000 | 0.0000 | 0.0000 | 0 | -1 |
| 160 | 0.0000 | 0.0000 | 0.0000 | 0 | -1 |
| 161 | 0.0000 | 0.0000 | 0.0000 | 0 | -1 |
| 144 | 0.0000 | 0.0000 | 0.0000 | 0 | -1 |
| 145 | 0.0000 | 0.0000 | 0.0000 | 0 | -1 |
| 128 | 0.0000 | 0.0000 | 0.0000 | 0 | -1 |
| 129 | 0.0000 | 0.1624 | 0.0000 | 0 | -1 |
| 112 | 0.0000 | 0.0000 | 0.0000 | 0 | -1 |
| 113 | 0.0000 | 0.0000 | 0.0000 | 0 | -1 |
| 96 | 0.0000 | 0.1142 | 0.0000 | 0 | -1 |
| 97 | 0.0000 | 0.1551 | 0.0000 | 0 | -1 |
| 80 | 0.0000 | 0.1153 | 0.0000 | 0 | -1 |
| 81 | 0.0000 | 0.1495 | 0.0000 | 0 | -1 |
| 64 | 0.0000 | 0.1311 | 0.0000 | 0 | -1 |
| 65 | 0.0000 | 0.1569 | 0.0000 | 0 | -1 |
| 48 | 0.0000 | 0.0000 | 0.0000 | 0 | -1 |
| 49 | 0.0000 | 0.1783 | 0.0000 | 0 | -1 |
| 32 | 0.0000 | 0.0000 | 0.0000 | 0 | -1 |
| 33 | 0.0000 | 0.0000 | 0.0000 | 0 | -1 |
| 16 | 0.0000 | 0.0000 | 0.0000 | 0 | -1 |
| 17 | 0.0000 | 0.0000 | 0.0000 | 0 | -1 |
| 0 | 0.0000 | 0.0000 | 0.0000 | 0 | -1 |
| 1 | 0.0000 | 0.0000 | 0.0000 | 0 | -1 |

> Read: **possession-bound << mirror at real support (level 0/1)** = the mirror over-stated deep threat (the genuine finding). **10s << possession-bound** = window shrinkage (an artifact -- NOT the finding). Level census over 24 deep cells: native 0 / block 0 / global 24 (a global-fallback deep cell is NOT a real estimate).

> GK-distribution-domain eval (is_gk_distribution); V out-of-sample (possession-parity split), rho IN-SAMPLE (the production model serves its training population); V is ~expected first-shot xG so absolute AUC vs possession-reaches-shot is partly circular -- read LIFT over max(baselines). V_opp = faithful observed-post-turnover (possession-bound), TRAIN-fit; v1_stored from fct_action_context.xt_gk (no frames).
