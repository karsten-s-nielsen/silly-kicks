# Does a higher link score mark a better link?

Two linkers give each action a frame and a score, `link_quality_score`. `link_actions_to_frames` (the time linker) scores
the distance in time. `link_actions_to_frames_elastic` (ELASTIC) scores its match confidence. Neither score is a
probability. This memo checks if a link with a higher score is right more often (ADR-147, ADR-148).

## Result

1. **ELASTIC, within 0.2 s: yes for each provider, but weakly for Gradient Sports** (0.604, where 0.5 is no order).
2. **ELASTIC, the exact frame: yes for SkillCorner alone, and weakly** (0.573). For DFL and Gradient Sports the range
   holds 0.5.
3. **The top fifth of the score is not always the best.** In the ELASTIC tables, it is below another fifth for Gradient
   Sports (both tables), for SkillCorner (exact frame) and for DFL (within 0.2 s).
4. **The time score of DFL actions on the event clock marks no better link.** Only 21 of 159 shot links lie within
   0.2 s of the truth frame, and a higher score goes with fewer right links. Load the actions with the frames
   (`to_actions(tables, frames)`): each action then holds the time of its ELASTIC frame. The time score is then 1.0 on
   most rows, so it gives no order either.

So use the ELASTIC score to compare links of one provider at 0.2 s. Do not use it as a probability, and do not use it to
select the exact frame of a DFL or a Gradient Sports action.

## What was measured

The sample is 48 matches: 7 DFL, 31 SkillCorner and 10 Gradient Sports. A link is right when its frame is the truth
frame. There are two labels: within half a frame of the truth frame, and within 0.2 s of it.

- **DFL:** the truth is the `CalculatedFrame` that the feed gives a shot. Both linkers do not read it.
- **SkillCorner and Gradient Sports:** the truth is the frame nearest the provider's own time of the action.

The order holds when the lower end of the 95 % range is above 0.5. The range comes from 2,000 draws of whole matches.

### ELASTIC, within half a frame

| Provider | Links with a truth | Right | Share right | Area under the ROC curve (95 % range) | Does the order hold? | Share right by fifth of the score, lowest to highest (%) |
|---|---|---|---|---|---|---|
| DFL | 154 | 66 | 42.9 % | 0.560 (0.469 to 0.658) | no | 32.3, 58.1, 43.3, 19.4, 61.3 |
| SkillCorner | 32,934 | 12,950 | 39.3 % | 0.573 (0.564 to 0.583) | yes | 22.2, 39.4, 48.8, 47.2, 39.0 |
| Gradient Sports | 11,198 | 478 | 4.3 % | 0.501 (0.476 to 0.526) | no | 3.1, 5.2, 5.8, 3.4, 3.9 |

### ELASTIC, within 0.2 s

| Provider | Links with a truth | Right | Share right | Area under the ROC curve (95 % range) | Does the order hold? | Share right by fifth of the score, lowest to highest (%) |
|---|---|---|---|---|---|---|
| DFL | 154 | 145 | 94.2 % | 0.813 (0.558 to 0.972) | yes | 77.4, 100.0, 96.7, 100.0, 96.8 |
| SkillCorner | 32,934 | 27,718 | 84.2 % | 0.779 (0.768 to 0.790) | yes | 57.4, 81.7, 91.6, 94.9, 95.2 |
| Gradient Sports | 11,198 | 5,914 | 52.8 % | 0.604 (0.592 to 0.616) | yes | 32.7, 47.3, 64.9, 62.8, 56.4 |

### The time linker, within half a frame

| Provider | Links with a truth | Right | Share right | Area under the ROC curve (95 % range) | Does the order hold? | Share right by fifth of the score, lowest to highest (%) |
|---|---|---|---|---|---|---|
| DFL | 159 | 2 | 1.3 % | 0.164 (0.078 to 0.235) | no | 3.1, 3.1, 0.0, 0.0, 0.0 |
| SkillCorner | 48,674 | 46,954 | 96.5 % | 0.996 (0.996 to 0.997) | yes | 82.3, 100.0, 100.0, 100.0, 100.0 |
| Gradient Sports | 14,364 | 14,364 | 100.0 % | none: all links are right | no measure | 100.0, 100.0, 100.0, 100.0, 100.0 |

### The time linker, within 0.2 s

| Provider | Links with a truth | Right | Share right | Area under the ROC curve (95 % range) | Does the order hold? | Share right by fifth of the score, lowest to highest (%) |
|---|---|---|---|---|---|---|
| DFL | 159 | 21 | 13.2 % | 0.433 (0.380 to 0.492) | no | 12.5, 21.9, 12.9, 9.4, 9.4 |
| SkillCorner | 48,674 | 48,674 | 100.0 % | none: all links are right | no measure | 100.0, 100.0, 100.0, 100.0, 100.0 |
| Gradient Sports | 14,364 | 14,364 | 100.0 % | none: all links are right | no measure | 100.0, 100.0, 100.0, 100.0, 100.0 |

## Limits

1. **For SkillCorner and Gradient Sports the truth is the input of the time linker.** So the time rows of these two
   providers are no evidence for the time score. The ELASTIC rows measure agreement with the provider's time, and that
   time can be wrong.
2. **A value is missing where the data cannot give one.** DFL has a truth for shots alone (154 and 159 links of 8,575
   actions). Where each link is right, there is no order to measure.
3. **The DFL ELASTIC result within 0.2 s rests on 9 wrong links** of 154, so its range is wide (0.558 to 0.972).

## Links far from the provider's time

The frames of SkillCorner and Gradient Sports hold no ball state, so each period is one episode for ELASTIC. An ELASTIC
link can lie far from the provider's time: 1,758 of 44,132 links of these two providers lie more than 5 s from it, and
8 more at 5.0 s exactly. These are 992 of 32,934 for SkillCorner, and the 8 (the largest 404.8 s), and 766 of 11,198 for
Gradient Sports (the largest 174.875 s).

## Provenance

`evidence.json` holds the numbers of the tables. The run of 2026-12-22 used the library and the script of commit
`8caec7b6` on a clean checkout. A second run used the script of this folder, which differs from that one in one sentence
of its docstring, and it wrote the same file byte for byte (sha256 `cb80534bc8f35d8e`; the script of this folder
`ec480bbbf573a8de`). The raw files are not in the repository. The docstring of `link_order.py` says how to make the
numbers again.
