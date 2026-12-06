# TF-79 ball-contact detection validation

Corpus: 1 matches, providers ['idsse'].
Reported, not gated (no accuracy threshold; spec sec. 8, amended).

SPADL event timestamps LAG the physical ball contact, so a tight symmetric window measures
event-feed misalignment, not detector quality. Hence the characterisation below, not one number.

## Per provider

Authoritative read: each provider is scored ONLY on its own matches, so these blocks are not
diluted by the provider mix. SkillCorner (the primary production provider) is listed first.

### idsse
- contacts: 1098 (resolved 992, events 376)
- contacts/min: 54.9
- unresolved rate: 0.0965391621129326
- signed event->contact offset (s): {'p10': -0.2799999999999869, 'p25': -0.07999999999994145, 'p50': -0.03999999999996362, 'p75': 0.0, 'p90': 0.19999999999998863}
- agreement vs tolerance: {'agree_within_0.2s': 0.773936170212766, 'agree_within_0.5s': 0.8617021276595744, 'agree_within_1.0s': 0.9202127659574468}
- confidence calibration (event-match rate by bucket): {'low': {'n': 5, 'event_match_rate': 0.2}, 'mid': {'n': 263, 'event_match_rate': 0.2737642585551331}, 'high': {'n': 724, 'event_match_rate': 0.42679558011049723}}
- velocity-change |dv| (m/s): {'p10': 1.3050019581669428, 'p25': 3.00520241064478, 'p50': 7.0378678281020965, 'p75': 11.413215333196021, 'p90': 16.367852875623736}

## Pooled across all providers

_Provider-mix dependent: dominated by whichever provider contributes the most matches (here SkillCorner). This is NOT a detector-quality score -- read the per-provider blocks above._

### overall (pooled)
- contacts: 1098 (resolved 992, events 376)
- contacts/min: 54.9
- unresolved rate: 0.0965391621129326
- signed event->contact offset (s): {'p10': -0.2799999999999869, 'p25': -0.07999999999994145, 'p50': -0.03999999999996362, 'p75': 0.0, 'p90': 0.19999999999998863}
- agreement vs tolerance: {'agree_within_0.2s': 0.773936170212766, 'agree_within_0.5s': 0.8617021276595744, 'agree_within_1.0s': 0.9202127659574468}
- confidence calibration (event-match rate by bucket): {'low': {'n': 5, 'event_match_rate': 0.2}, 'mid': {'n': 263, 'event_match_rate': 0.2737642585551331}, 'high': {'n': 724, 'event_match_rate': 0.42679558011049723}}
- velocity-change |dv| (m/s): {'p10': 1.3050019581669428, 'p25': 3.00520241064478, 'p50': 7.0378678281020965, 'p75': 11.413215333196021, 'p90': 16.367852875623736}

