# GK retention (rho) model -- variant `skillcorner`

P(retain | GK distribution) for xT-GK v2 (ADR-036 Part 3). Logistic, pure-numpy serve.

- Provider: **skillcorner** (108 matches, 6201 GK-distribution actions)
- Label: `retains(window_seconds=10)` (truncated windows excluded)
- Left out because an action has no time: 147 distributions with no time of their own, 4 with an open label
- 8 features of the library's actions and frames (geometry + `pressure_on_actor__bekkers_pi`)
- **Positions that the provider estimated.** Keeper: read as the provider gives it, estimate or not. Outfield players: read as the provider gives it, estimate or not. Ball: read as the provider gives it, estimate or not.
- Out-of-fold (GroupKFold by match): **AUC 0.753**, **ECE 0.016**, reliability slope 0.99
- Calibration gate (ECE<=0.10 AND |slope-1|<=0.25): **PASS**
