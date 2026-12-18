# GK retention (rho) model -- variant `skillcorner`

P(retain | GK distribution) for xT-GK v2 (ADR-036 SPart 3). Logistic, pure-numpy serve.

- Provider: **skillcorner** (108 matches, 6205 GK-distribution actions)
- Label: `retains(window_seconds=10)` (truncated windows excluded)
- 8 features of the library's actions and frames (geometry + `pressure_on_actor__bekkers_pi`)
- Out-of-fold (GroupKFold by match): **AUC 0.753**, **ECE 0.013**, reliability slope 0.99
- Calibration gate (ECE<=0.10 AND |slope-1|<=0.25): **PASS**
