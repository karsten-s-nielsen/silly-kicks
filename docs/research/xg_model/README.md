# The xG model on the public StatsBomb data: scores of the one fit

**Provenance:** `scripts/train_xg.py` as the job `xg` of `scripts/hf_jobs/campaigns/xg_fit.toml`, on commit `de6f6d73`,
`run_tree_dirty: false` (ADR-037), on 2026-12-25 from 19:45:04Z to 20:14:23Z: 54 jobs, 1.74 job hours. The data are the open
data at the commit `4b73468f`. Each match was read, and none is out.

**Data source: StatsBomb.** The fit uses [StatsBomb Open Data](https://github.com/statsbomb/open-data).

![StatsBomb](https://raw.githubusercontent.com/statsbomb/open-data/4b73468fc5b0f1950f9f66fada70ad3a4f9327cb/img/SB%20-%20Icon%20Lockup%20-%20Colour%20positive.png)

**The library ships no fitted xG model** (ADR-152). This memo gives the scores of one fit, and the checksums that name
its files. The fitted files stay in the private store of the run. No other memo of this repository reads them:
`docs/research/corner_routines/` takes the xG of SkillCorner from its own shots.

## Scores

Each value comes from a model that did not see the match of the shot (five folds of matches, `out_of_fold_xg`).

| Matches of | Variant | Shots | Goals | Log loss | Log loss of the goal rate | Brier | Brier of the goal rate | ECE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Men | `place` | 64,302 | 6,493 | 0.2770 | 0.3272 | 0.0790 | 0.0908 | 0.0057 |
| Men | `players` | 64,302 | 6,493 | 0.2629 | 0.3272 | 0.0753 | 0.0908 | 0.0038 |
| Women | `place` | 33,879 | 3,559 | 0.2925 | 0.3360 | 0.0834 | 0.0940 | 0.0089 |
| Women | `players` | 33,879 | 3,559 | 0.2780 | 0.3360 | 0.0796 | 0.0940 | 0.0053 |

**How to read it.** Lower is better in each score. "Of the goal rate" is the score of a table that gives each shot the same
value, the share of the shots that were goals. A model with no knowledge of the shot stands there. The ECE is the mean
distance between the xG and the share of goals in ten groups of shots. Two checks stood before the run, and each fit passes
both: a Brier score below that of the goal rate, and an ECE of at most 0.10. The second limit is wide: the share of goals is
0.10 itself.

- **`place` reads where the shot is and what kind it is. `players` also reads the keeper and the defenders.** The log loss
  of `players` is lower by 0.0141 for men and by 0.0146 for women. This run makes no interval for the difference.
- **Both variants are scored on the same shots,** those whose players are known. For men these are 64,302 of 64,363. The 61
  others have 19 goals. Each has a freeze frame, but it does not show exactly one keeper of the other team, or a defender
  has no place in it, or the ball is on the goal line (`xg_features`). This memo did not count the causes.
- **Do not compare men with women here.** The shots and the share of goals are others, so the scores are too.
- **The sum after a set piece shows nothing.** It is 1,031 for 1,031 goals of men and 627 for 627 of women, because
  `after_set_piece` is a feature of the model. A fit sets this sum right by its construction.

## The matches

Senior football alone. The shoot-out after a match is out.

- **Men: 2,586 matches of 65 releases, without the FIFA World Cup 2022.** Gradient Sports tracks that tournament, so a user
  can hold the same shots. La Liga (867), Ligue 1 (435), Premier League (418), Serie A (381), Indian Super League (115),
  UEFA Euro (102), FIFA World Cups before 2022 (83), Bundesliga (68), African Cup of Nations (52), Copa America (32),
  Champions League (18), Major League Soccer (6), Copa del Rey (3), UEFA Europa League (3), Liga Profesional (2), North
  American League (1).
- **Women: 1,310 matches of 13 releases.** FA Women's Super League (457), Liga F (240), NWSL (173), Frauen Bundesliga (132),
  Serie A Women (130), Women's World Cup (116), UEFA Women's Euro (62).

A penalty is in no score. It gets the share of the penalties of its fit that were goals: 0.76 for men (732 penalties) and
0.76 for women (362).

## What it does NOT measure

- **The level on another provider.** A fit on these data gives all SkillCorner shots together 513 goals too few
  (exploratory, ADR-152). For a provider with goals use `out_of_fold_xg` on its own shots.
- **The level on women of the fit on men, or the other way.** Each population has its own fit.
- **The skill of the shooter, the contact with the ball, or anything after the shot.**
- **One season or one league.** The scores are of all shots together, and La Liga has a third of the matches of men.

## The checksums

| Matches of | Variant | `model.json`, sha256 | `metrics.json`, sha256 |
|---|---|---|---|
| Men | `place` | `ec34dfc74559a77e01f886ce96a048490a63620d43c6f346b133b5b5e53809f6` | `0c5f6ea0f300e966df84737cb878c5ad4827257f206b47374654d14316484872` |
| Men | `players` | `5bcdff0582c70bba2145cf58224c40cbd7a769caa786a7bec9b2b0312d6e3b88` | `7d24e522787e098d5d07a0997b10a2a53973accaf3cb0051e93c56dfe2408b8a` |
| Women | `place` | `d68330da18ebd4662ca2727c95d6b5059c92ec568daa92af2b3e8b7e4acc0b6c` | `8098628ebfb9a828145a58812fe13ba4b5e70e604cc3ba01c129f95de75c7b85` |
| Women | `players` | `58d802abc8cb87b0a58aaec3c3487cf1de8e85d76ecc3180b77c573cf01e4251` | `0667535861d5242140de69e19569f78ef8dbe498efd39d0e804bcaf981377503` |

**What a second fit can equal.** `metrics.json` holds the commit of its fit, so only a fit on `de6f6d73` can give its
checksum. `model.json` holds no commit and no time. On one machine a test shows that the number of workers changes no byte
of the two files (`tests/scripts/test_parity_xg.py`, on a small made corpus). No measure shows that a fit on another
machine, or with other versions of the libraries, gives the same bytes. So another checksum is no proof of an error: compare
the scores too.

To make the fit again: `python -m scripts.train_xg --run-all --store <STORE> --all-competitions --out <DIR>`, with `--women`
for the matches of women, and with `SILLY_KICKS_OPEN_DATA_REVISION` set to the commit above.
