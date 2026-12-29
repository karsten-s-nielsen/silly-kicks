# GK retention (rho) model -- variant `default`

P(retain | GK distribution) for xT-GK v2 (ADR-036 Part 3). Logistic, pure-numpy serve.

- Provider: **gradientsports** (64 matches, 3480 GK-distribution actions)
- Label: `retains(window_seconds=10)` (truncated windows excluded)
- Left out because an action has no time: 0 distributions with no time of their own, 0 with an open label
- 8 features of the library's actions and frames (geometry + `pressure_on_actor__bekkers_pi`)
- **Positions that the provider estimated.** Keeper: read as the provider gives it, estimate or not. Outfield players: read as the provider gives it, estimate or not. Ball: read as the provider gives it, estimate or not.
- Out-of-fold (GroupKFold by match): **AUC 0.788**, **ECE 0.029**, reliability slope 1.01
- Calibration gate (ECE<=0.10 AND |slope-1|<=0.25): **PASS**

## What changed in 4.166.0

The model was fit again, because 18 of the 3,480 rows changed, in 15 of the 64 matches (ADR-154). The keeper actions that
4.166.0 adds stand after some distributions now. 11 distributions have another end, and 12 have the label "lost" in place of
"kept" (2,033 rows are "kept", before 2,045). **Stored retention probabilities and stored xT-GK v2 values of Gradient Sports
are stale.**

On the 522 training rows of 10 matches, the step from the model of 4.165.0 moves a probability by
0.0025 (median), 0.0074 (95th percentile) and 0.0150 (largest). The mean goes from 0.561 to 0.558.
No limit was set for this step, so it is a fact and not a verdict (exploratory).

## What changed in 4.165.0

The model was fit again, because 19 of the 3,480 rows have another pressure, by at most 0.0000012 (ADR-153), and no number of
`model.json` moved by more than 0.0000000032.

## What changed in 4.160.0

The fit up to 4.159.0 learned from the lakehouse marts: 3,451 rows of the same 64 matches, AUC 0.798, ECE 0.031,
reliability slope 1.00. The fit of 4.160.0 learned from the library's own actions and frames (ADR-147, ADR-148). **Stored retention
probabilities and stored xT-GK v2 values of Gradient Sports are stale.**

**The shift.** On 10 matches all 587 keeper distributions get another probability. The absolute difference has a median of
0.059, a 95th percentile of 0.197 and a largest value of 0.287. The mean goes from 0.604 to 0.550
(DGX `nc/s5shift/sum.json`, sha256 `98bfc787e6b44307`).

**Both models on the same rows.** These are the 3,480 training rows of the 64 matches. The old model learned from the
same matches, so it has the advantage. The model of 4.160.0 ("New" in the table) is scored out of fold: each match by a
fit that did not learn from it.

| Rows | Count | Ball kept | Old, mean | New, mean | Old, Brier | New, Brier |
|---|---|---|---|---|---|---|
| All | 3,480 | 58.8% | 62.5% | 58.8% | 0.187 | 0.181 |
| Goal kicks | 933 | 50.3% | 45.2% | 50.3% | 0.186 | 0.184 |
| Other distributions | 2,547 | 61.9% | 68.9% | 61.9% | 0.188 | 0.180 |

A lower Brier score is better. The model of 4.160.0 has the better Brier score: skill difference +0.026, 95% range over whole
matches +0.015 to +0.037. Its calibration error is lower, 0.030 against 0.047, but that is not clear: the 95% range of the
difference is -0.033 to +0.003 and holds zero (DGX `nc/ret64/out/ret64.json`, sha256 `eea80adbbad1ae93`).

On the 522 labelled rows of the 10 matches above, the level pointed the other way: ball kept 59.2%, old model 60.2%,
model of 4.160.0 56.2% (DGX `nc/s5shift/lab_sum.json`, sha256 `d1e6b9b0bd1e3185`). On all 64 matches the level of the model of 4.160.0 is
right.

**The cause is known only in part.** The old model is too high on distributions that are not goal kicks and too low on goal
kicks. Without its pressure input its mean is 63.8%, against 62.5% with it, so that input does not explain why the mean is too high.
The training rows of the old fit are not at hand. So it is not measured whether the labels, the rows or the inputs of the
marts were different.
