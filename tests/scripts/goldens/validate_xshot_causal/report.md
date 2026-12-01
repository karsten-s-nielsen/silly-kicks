# Shot-arm (xS) causal validation (TF-19, ADR-037)

- Opportunities: 142 (2 treated; base Y=0.014)
- Control Y (R10): 1/140 conversions (rate 0.0071; floor 30)
- ATT without GK: 0.5000 (SE 0.3536)
- ATT with GK:    0.5000 (SE 0.3536)
- GK ablation shift: 0.0000; placebo band p95 cluster (GATE): 0.0000; row (comparability): 0.0000
- **Entanglement verdict: REFUSED (control conversions 1 < SHOT_ARM_MIN_CONTROL_CONVERSIONS=30 -- control-Y is too degenerate for the ATT shift to measure GK entanglement (R10/P1))** (supportive context, not causal deterrence)
- NaN fraction GK/base: 0.000/0.007; PS overlap: 1.000
- SMD max pre/post: 1.306 / 1.699; **claim supported: False**
- Caveat: GK-confounder ENTANGLEMENT, not causal deterrence: the shot arm measures whether the GK block carries Z/Y-aligned signal beyond the xS positional confounders. Anchor-INCLUSIVE 6 s success-shot outcome (second re-registration, P1); treated/control Y-windows are time-shifted (treated anchored at the in-spell shot, control at entry). The cluster placebo band gates (match-level exchangeability); the row band is reported for comparability.
