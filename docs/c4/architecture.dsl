workspace "silly-kicks" "Football action classification (SPADL) and valuation (VAEP) library" {

    model {
        // --- Actors ---
        analyst = person "Soccer Analytics Practitioner" "Data scientist or analyst who classifies and values football actions"
        pipeline = person "Downstream Pipeline" "Production data pipeline that calls silly-kicks inside Spark UDFs"
        maintainer = person "Library Maintainer" "Runs the TF-24 calibration sweep to recommend tuned tracking defaults"
        // Agent-support tooling actor: consumes the Phase-2 MCP tripwire server.
        agent = person "AI Coding Agent" "An agent or contributor session that runs the read-only MCP tripwires mid-work before trusting orientation / provider / construct-validity results"

        // --- External Systems ---
        kloppy = softwareSystem "kloppy" "PySport event/tracking data normalization library" "External"
        mlLibs = softwareSystem "ML Libraries" "XGBoost, CatBoost, LightGBM gradient boosting frameworks" "External"
        hfHub = softwareSystem "HuggingFace Hub" "Model artifact hosting for pre-trained xS / xCross / Ghost-GK / ghost-outfield weights (Hub-only variants, and mirrors of bundled models)" "External"
        hfJobs = softwareSystem "HuggingFace Jobs" "cpu-upgrade compute for stage-contract campaigns: typed run_job API, bucket store mount, revision-pinned dataset mounts" "External"
        ruthless = softwareSystem "ruthless-efficiency" "Optuna/evolutionary optimization substrate (OptunaStrategy + CachedObjective)" "External"
        pining = softwareSystem "pining-for-the-data" "Gated mock provider REST API (SkillCorner/IDSSE public, Gradient Sports + SB360 owner-tier) over S3" "External"
        databricks = softwareSystem "Databricks Lakehouse" "bronze.* SPADL/tracking + spadl_actions xT corpus + dev_gold action/shot marts (fct_action_values/context, fct_shot_xg, dim_matches) for the xT-GK v2 gate" "External"

        // --- The System ---
        sillyKicks = softwareSystem "silly-kicks" "Classifies football actions into SPADL representation and values them via VAEP" {

            spadl = container "silly_kicks.spadl" "SPADL event conversion (23 action types) from 7 providers + a kloppy gateway; enrichments (possessions, game state, GK analytics), block-detection columns, canonical pitch/penalty-area constants." "Python" "Library"
            vaep = container "silly_kicks.vaep" "VAEP action valuation: features, action/possession/time-windowed labels, and gradient-boosted models. HybridVAEP removes result leakage; optional Expected-Threat feature factory." "Python" "Library"
            tracking = container "silly_kicks.tracking" "Per-frame schema, adapters, linkage, spatial/GKDV, 33 action-coupled aggregators, run_tracking_features, native GK/DAS (ADR-107/108), feature-contract guard, root _flags/_missing seams (ADR-139/141)." "Python" "Library"
            atomic = container "silly_kicks.atomic" "Atomic SPADL/VAEP: continuous 32-type action representation with full enrichment parity. Calls the standard SPADL, tracking and VAEP implementations through one endpoint adapter." "Python" "Library"
            xthreat = container "silly_kicks.xthreat" "Expected Threat (xT): pluggable transition family (Singh counts / KDE-smoothed) + value iteration on a variable-resolution grid; held-out transition-NLL evaluator; physical_grid resampling. ADR-041." "Python" "Library"
            xtgk = container "silly_kicks.xtgk" "xT-GK v2: possession value V(z,p) (Markov surface + deep-zone gate), metric compute_xt_gk_v2 over 3 injected ports, resolved-GK-geometry edge (apply_resolved_gk_geometry), bundled rho weights." "Python" "Library"
            gkdv = container "silly_kicks.gkdv" "GKDV v1 (TF-19): ghost-substitution engine (build_ghost_frames) + two gate-independent physics arms (delta-DAS, delta-threat-suppression) in attacker-value units (negative = deterrent). ADR-043." "Python" "Library"
            restdefense = container "silly_kicks.restdefense" "TF-60 rest defense Layer 1: rearguard structure KPIs (numerical superiority, zone occupancy, line/GK height) at the in-possession action grid; GoalMap-oriented; SB360 FOV-aware. ADR-080." "Python" "Library"
            shot_stopping = container "silly_kicks.shot_stopping" "TF-59 GK shot-stopping: Goals Prevented / GSAA per (keeper, match) from an INJECTED per-shot Post-Shot xG + the resolved defending keeper; own goals / blocked / shootout excluded. ADR-085." "Python" "Library"
            territory = container "silly_kicks.territory" "TF-54 territorial dominance: opponent passes into a defender's trimmed own-half defensive hull, valued conceded (completed) vs prevented (failed) by an INJECTED fitted xT. Event-only." "Python" "Library"
            duels = container "silly_kicks.duels" "TF-55 Glicko-2 duel ratings: per-(player, match) rating / deviation / volatility from ground-duel win/loss (native sportec winner-loser, else tackle / take_on adjacency); match = rating period." "Python" "Library"
            corners = container "silly_kicks.corners" "TF-46 corners: identify corners + windows; runs as (initial x target) GMM zones; NMF routines; chance quality (Shaw); the keeper at the kick and at the first touch. ADR-110, 146, 151." "Python" "Library"
            expected_passing = container "silly_kicks.expected_passing" "Event-only Expected-Passing model (PassCompletionModel): P(pass completes | origin->target geometry); pickle-free JSON+SHA256 with chirality + feature-contract fail-closed load. TF-54b." "Python" "Library"
            xg = container "silly_kicks.xg" "The xG of a shot from its place or from the players around it. Ships the code and the trainer, no fitted model. ADR-152." "Python" "Library"
            xsuccess = container "silly_kicks.xsuccess" "TF-61 event-only END-BLIND action-completion (XSuccessModel): P(success|context) over all on-ball types; calibrated XGBoost, pickle-free JSON+SHA256 fail-closed load; feeds VAEP.rate_adjusted." "Python" "Library"
            territorial_defense = container "silly_kicks.territorial_defense" "TF-54b SB360 territorial-defense counterfactual -- DEMOTED to experimental (ADR-090: arm found instrument_void); no public surface, code retained privately for the redesign." "Python" "Library"
            gk_decision = container "silly_kicks.gk_decision" "TF-62 GK build-up decision-quality (chosen-vs-available): decision_value = EV(chosen) - mean EV(available); option value = xPass x (1 + opponents bypassed); native SkillCorner GI tier (PR1)." "Python" "Library"
            team_metrics = container "silly_kicks.team_metrics" "TF-52 event-only per-(game,team) team KPIs: Twelve match-report glossary + practitioner set (PPDA, field tilt, tempo, counter-press, build-up, breakout, switch press)." "Python" "Library"
            match_outcome = container "silly_kicks.match_outcome" "TF-53 event-only per-(game,team) win/draw/loss + xPoints from injected per-shot xG: exact Poisson-binomial goal PMF; opt-in possession-collapse + Dixon-Coles dependence corrections." "Python" "Library"
            win_probability = container "silly_kicks.win_probability" "TF-63 in-game win probability + xImpact: interval-hazard GLM feeds a self-contained Markov chain on score_diff; goal_leverage weights VAEP_adjusted into VAEP.rate_ximpact. Event-only. ADR-101." "Python" "Library"
            causal = container "silly_kicks.causal" "Causal-validation toolkit: PS matching (ATT/ATNT, Abadie-Imbens SEs), spell-opportunity builder (action or covariate-threshold treatment), plasmode ATT power behind a firewall. ADR-015." "Python" "Library"
            calibration = container "silly_kicks.calibration + scripts/" "Optuna calibration harness (objectives/CV/gates + frozen exogenous xT) + scripts/: CLI, loaders, trainers (each with an ADAPTER, ADR-140), corpus-driver seam (resumable shards, provenance; ADR-052)." "Python (optional [calibration] extra)" "Library"
            providers = container "silly_kicks.providers" "Raw-data parse ports (bytes -> bronze): Sportec/DFL; the owner of each SB360 picture; keeper-appearance extractors (4 providers) -> KeeperAppearances port. ADR-031/054/084." "Python" "Library"
            ingest = container "silly_kicks.ingest" "One typed format at ingestion: provider files (DFL, Gradient Sports, SkillCorner, StatsBomb, Wyscout) to typed Arrow tables, checked on schema, domain, key and id form. ADR-142." "Python, pyarrow" "Library"
            bridge = container "silly_kicks.bridge" "The one reader from the typed tables to the calculations: frames, StatsBomb 360 pictures, seen areas, and the actions of five providers. Pure; missing stays missing. ADR-145-148, 150." "Python" "Library"
            glossary = container "silly_kicks.feature_glossary + reporting" "Machine-readable glossary of all 596 derived feature columns (CI-gated, NOTICE-linked, inspection-enumerated) + describe_level direction-aware z-bucket reporting helper. ADR-048." "Python" "Library"
            keeper_identity = container "silly_kicks.keeper_identity" "Public keeper-identity resolver (event-only or frame-native) + injected KeeperAppearances interval port + per-period builder + defending-GK attribution at the sub minute. ADR-078/084." "Python" "Library"
            positioning = container "silly_kicks.positioning" "TF-56 prescriptive positioning optimiser: SA solver (optimise_positions) for the best REACHABLE shape + measured positioning_gap = threat(actual) - threat(optimum). compute_*; xt injected." "Python" "Library"
            coordination = container "silly_kicks.coordination" "TF-58 team-coordination dynamics: relative phase, cross-correlation, vector coding, spectral, cluster phase, relative stretch between the two teams; per-segment surrogate baselines. ADR-110." "Python" "Library"

            stageContract = container "scripts/_stages + hf_jobs.executor" "ADR-128 stage/unit contract: PIPELINE DAGs of keyed single-threaded units, checksum-verified resume, W capped workers per job, byte-identical for any (W, N)." "Python" "Library"
            campaignCtl = container "scripts/hf_jobs campaign" "Stateless campaign driver: preflight, launch/resume with sized jobs, per-dataset mount caps, a set+push coverage bound, memory escalation and backoff; runs the chosen fits of one campaign file." "Python" "Library"
            // Phase-2 agent-support server (shipped). Opt-in [mcp] extra; the core lib never imports it.
            mcp = container "silly_kicks.mcp" "Read-only tripwire MCP server (FastMCP, stdio): check_orientation / diagnose_provider / validate_construct_validity — binds pure read-only seams / committed memos, never run()/main()." "Python (optional [mcp] extra)" "Library"
        }

        // --- Relationships: Context level ---
        analyst -> sillyKicks "Converts event data and values actions using" "Python API"
        pipeline -> sillyKicks "Calls inside Spark applyInPandas UDFs via" "Python import"
        maintainer -> sillyKicks "Calibrates tracking defaults via the calibration CLI" "scripts/calibrate_tracking_defaults.py"
        sillyKicks -> kloppy "Accepts EventDataset / TrackingDataset from" "kloppy bridge"
        sillyKicks -> mlLibs "Trains and predicts with" "Python API"
        sillyKicks -> hfHub "Downloads pre-trained xS / xCross / Ghost-GK / ghost-outfield models from" "huggingface_hub"
        sillyKicks -> ruthless "Runs Optuna calibration studies via" "OptunaStrategy"
        sillyKicks -> pining "Loads calibration match data from" "Bearer -> presigned S3"
        sillyKicks -> databricks "Loads bronze tables + xT corpus + dev_gold action/shot marts (xT-GK v2 gate, resolved GK origins xt_gk_origin_x/y) from" "databricks-sql-connector"

        // --- Relationships: Container level ---
        analyst -> spadl "Converts raw events to SPADL actions and enriches via" "convert_to_actions() + add_*() helper family"
        analyst -> tracking "Converts raw tracking data to long-form frames + enriches via" "add_action_context() + the add_* family"
        analyst -> vaep "Values actions via" "VAEP.fit() / VAEP.rate() / HybridVAEP (with optional frames=)"
        analyst -> xthreat "Computes pitch value surface via" "ExpectedThreat.fit()"
        analyst -> glossary "Looks up derived-feature-column definitions + buckets z-scores to verbal bands via" "glossary_entry() / describe_level()"
        maintainer -> calibration "Runs the two-stage Optuna sweep (carrier accuracy, then held-out Brier) via" "calibrate_tracking_defaults.py"

        pipeline -> spadl "Passes per-game DataFrames to" "lazy import inside UDF"
        pipeline -> tracking "Passes per-match tracking frames to" "lazy import inside UDF"
        pipeline -> vaep "Scores actions with pre-trained models via" "VAEP.rate()"

        spadl -> kloppy "Accepts kloppy EventDataset (derives game_id from dataset metadata) in kloppy converter" "kloppy bridge"
        tracking -> kloppy "Accepts kloppy TrackingDataset in kloppy gateway" "kloppy bridge"
        tracking -> hfHub "Lazy-downloads xS / xCross / Ghost-GK / ghost-outfield weights at the commit the release pins (ADR-149) via" "huggingface_hub, _hub_revisions"

        vaep -> spadl "Reads SPADL config, schema constants, and action names from" "Python import"
        vaep -> mlLibs "Delegates model training to" "fit() dispatch"
        tracking -> vaep "Imports frame_aware decorator + Frames type alias from" "vaep.feature_framework"
        vaep -> tracking "Lazy-imports play_left_to_right when frames= is supplied" "lazy import"
        spadl -> tracking "Lazy-imports tracking GK features when frames= is supplied to add_pre_shot_gk_context" "lazy import"
        atomic -> spadl "Extends SPADL with atomic action types and shares its utils engines via" "Python import"
        atomic -> vaep "Inherits the VAEP pipeline (AtomicVAEP) and shares its feature and label engines via" "Python import"
        atomic -> tracking "Delegates to the tracking implementations (engines, _kernels, lift_to_states) via" "Python import"
        xthreat -> spadl "Reads SPADL config and schema from" "Python import"
        tracking -> xthreat "Weights pitch control by real threat (OBSO EPV, GK + player influence, cover shadows, run valuation) via" "physical_grid / values_at_points"

        // --- Relationships: xT-GK v2 possession value (ADR-036) ---
        analyst -> xtgk "Fits the possession-value surface V(z,p) with an injected per-shot xg_column via" "MarkovPossessionValue.fit()"
        xtgk -> xthreat "Reuses value_iteration + low-level transition/grid seams (no xthreat edits) via" "Python import"
        xtgk -> spadl "Reads SPADL config + action-type ids from" "Python import"
        xtgk -> tracking "Links a match, and finds the keeper, the pressure and the place of a restart with" "Python import"

        // --- Relationships: GKDV v1 (TF-19 PR-3) ---
        analyst -> gkdv "Values keeper positioning against a league-average ghost via" "build_ghost_frames + delta_das / delta_threat_suppression"
        gkdv -> tracking "Consumes PUBLIC tracking seams + ONE confined private DAS seam (_das.individual_das_paired via _das_port.py, ADR-107); never the reverse (allowlist-gated)" "Python import"
        restdefense -> tracking "Consumes PUBLIC tracking seams (GoalMap, defensive line, team shape, linkage, FOV) only; never the reverse (allowlist-gated)" "Python import"
        analyst -> coordination "Scores team-coordination dynamics (relative phase, cross-correlation, vector coding, spectral, cluster phase, stretch) via" "compute_team_coordination()"
        coordination -> tracking "Consumes PUBLIC tracking seams (collective kernel, preprocess, GoalMap, carrier) + four allowlisted private modules; never the reverse (allowlist-gated)" "Python import"
        tracking -> spadl "Reads SPADL config, possessions, pre-shot GK context and the goal rule from" "Python import"
        coordination -> spadl "Reads SPADL config, possessions, chronological order and the goal rule from" "Python import"
        gkdv -> xthreat "Weights the pitch-control field by per-cell threat with an injected fitted model" "ExpectedThreat"

        // --- Relationships: Causal-validation toolkit (ADR-015; TF-19 sign-off package) ---
        maintainer -> causal "Measures GK-confounder entanglement + derives the registered N_min power constant via" "validate_xshot_causal.py / build_layer2_spells.py -> run_signoff_power.py"
        causal -> tracking "Reuses the xS/xCross feature extractors, carrier inference, defensive line + bekkers_pi pressure via" "Python import"
        causal -> spadl "Reads SPADL config + action-type ids from" "Python import"
        causal -> mlLibs "Fits the logistic propensity model via" "scikit-learn"

        // --- Relationships: Calibration harness (TF-24) ---
        calibration -> ruthless "Drives Optuna TPE studies (CachedObjective fast path) via" "OptunaStrategy"
        calibration -> tracking "Enriches frames, infers the ball carrier, trains xShot/xCross/ghost/receiver via" "add_* aggregators + infer_ball_carrier + public training ports (XSHOT_TRAINING, prepare_*_training_data; ADR-140)"
        calibration -> xsuccess "Trains the action-completion model via" "XSUCCESS_TRAINING"
        calibration -> expected_passing "Trains the pass-completion model via" "PASS_COMPLETION_TRAINING"
        calibration -> win_probability "Trains the win-probability model via" "WIN_PROBABILITY_TRAINING"
        calibration -> match_outcome "Fits the Dixon-Coles team dependence (rho) via" "MATCH_OUTCOME_DEPENDENCE_TRAINING"
        calibration -> vaep "Computes held-out scores/concedes labels via" "vaep.labels"
        calibration -> xthreat "Fits the frozen exogenous xT grid via" "ExpectedThreat.fit() on a disjoint corpus"
        calibration -> spadl "Reads the action types, the goal rule and the action helpers of" "spadl.config, match_goal_counts(), add_possessions()"
        calibration -> mlLibs "Trains disposable XGBoost classifiers (deterministic) via" "XGBoost"
        calibration -> pining "Loads SkillCorner/IDSSE/Gradient-Sports/SB360 matches from" "Bearer -> 302 -> presigned S3"
        campaignCtl -> hfJobs "launches the jobs of the fits that --jobs names, reads labels"
        campaignCtl -> hfHub "reads and uploads datasets, publishes models (ADR-088)"
        campaignCtl -> calibration "reads each trainer's ADAPTER (spec, scorer, loader, card rows) via" "hf_jobs.registry (ADR-140)"
        hfJobs -> stageContract "runs --stages S --shard I/N"
        stageContract -> calibration "runs trainers and drivers"
        calibration -> databricks "Loads bronze tables + the spadl_actions xT corpus from" "databricks-sql-connector"

        // --- Relationships: DFL parse port (ADR-031 T3) ---
        calibration -> providers "Reads the StatsBomb picture teams and the SkillCorner passing options via" "picture_teams / parse_passing_options"
        providers -> spadl "Emits silly_kicks.spadl.sportec convert_to_actions input via" "shape_events_to_native (DataFrame contract)"

        // --- Relationships: SB360 parse port (ADR-054) ---

        // --- Relationships: keeper-identity resolver + appearance port (ADR-078/084) ---
        analyst -> keeper_identity "Resolves which keeper faced each shot (event-only or frame-native) + interval-granular defending-GK id via" "resolve_keeper_identities / add_defending_gk_player_id"
        tracking -> keeper_identity "run_tracking_features resolves keeper identity + bridges it onto anonymous frames via" "resolve_keeper_identities / apply_keeper_identities_to_frames"
        keeper_identity -> tracking "Lazy-delegates the native frame-based GK derivation to, adding no import-time edge, via" "tracking._gk_resolve"
        providers -> keeper_identity "Emit the normalized KeeperAppearances interval port from native appearance/substitution encodings via" "build_keeper_appearances_from_segments"
        analyst -> ingest "Reads provider files into typed tables via" "read_<provider>_match(es)"
        ingest -> providers "Reuses the DFL section map and event derivation of" "Python import"
        ingest -> spadl "Reads the SkillCorner period start offsets of" "Python import"
        bridge -> ingest "Reads the typed tables of" "MatchTables.tables"
        bridge -> tracking "Gives tracking frames and seen areas in the schema of" "to_frames(), to_visible_area()"
        bridge -> spadl "Gives the events of each provider to the converters of, and reads the SkillCorner possessions with" "to_actions(), to_possession_starts()"
        bridge -> providers "Parses the DFL events with" "silly_kicks.providers.sportec.parse"
        bridge -> tracking "Gives each DFL action the time of its frame by the ELASTIC alignment of" "to_actions(tables, frames), ADR-147"
        analyst -> bridge "Makes tracking frames, actions and the corner tables of SkillCorner from the typed tables via" "to_frames(), to_actions(), to_possession_starts()"
        calibration -> bridge "Builds the frames and the actions of its loaders via" "to_frames(), to_actions(); the pining tables are stored beside the raw files"

        // --- Relationships: TF-59 GK shot-stopping (ADR-085) ---
        analyst -> shot_stopping "Computes Goals Prevented / GSAA from an injected per-shot Post-Shot xG via" "compute_shot_stopping()"
        shot_stopping -> spadl "Reads SPADL action-type / result ids from" "Python import"
        shot_stopping -> keeper_identity "Reads the resolved defending keeper id + team stamped by" "add_defending_gk_player_id()"
        // --- Relationships: the xG of a shot (ADR-152) ---
        analyst -> xg "Fits an xG and values shots with" "XGModel, add_xg(), out_of_fold_xg()"
        xg -> spadl "Reads the action types of" "Python import"
        xg -> tracking "Links a shot to its frame, and measures the defenders and the open goal with" "Python import"
        calibration -> xg "Trains and scores the xG with" "train_xg / validate_corners"
        // --- Relationships: TF-46 corners (Shaw) ---
        analyst -> corners "Infers corner routines + per-routine chance quality and reads the keeper at corners (raw primitives; naming/ranking consumer-side) via" "compute_corner_run_encoding() / cluster_corner_routines() / add_corner_gk()"
        corners -> spadl "Reads SPADL corner action types + shot results from" "Python import"
        corners -> tracking "Reads tracking frames (a missing period or time read one way via the root _missing seam, ADR-141), the attack direction of the corner's team (ADR-028) + the TF-79 first ball contact + the detected players (ADR-109) from" "FrameSnapshots / acting_team_attacks_rtl() / first_contact_in_window() / detected_mask()"
        analyst -> territory "Computes territorial dominance (threat conceded/prevented through a defender's hull) from an injected fitted xT via" "compute_territorial_dominance()"
        territory -> spadl "Reads SPADL config + action-type / result ids from" "Python import"
        territory -> xthreat "Values opponent passes at their destination with an injected fitted model via" "values_at_points"
        analyst -> duels "Computes per-(player, match) Glicko-2 duel ratings from ground-duel win/loss outcomes via" "compute_duel_ratings()"
        duels -> spadl "Reads SPADL action-type / result ids + canonical id helpers from" "Python import"
        // --- Relationships: TF-62 GK build-up decision-quality ---
        analyst -> gk_decision "Computes GK build-up decision value (chosen-vs-available option EV) via" "compute_gk_decision_value()"
        analyst -> expected_passing "Fits / serves the event-only pass-completion model via" "PassCompletionModel"
        expected_passing -> spadl "Reads SPADL actions + canonical id helpers from" "Python import"
        analyst -> xsuccess "Fits / serves the event-only action-completion model via" "XSuccessModel"
        xsuccess -> spadl "Reads SPADL actions + canonical id helpers from" "Python import"
        vaep -> xsuccess "Weights score/concede deltas by completion probability (VAEP_adjusted) via" "injected model, predict_success()"
        analyst -> win_probability "Computes in-game win probability + goal leverage via" "compute_win_probability() / goal_leverage()"
        win_probability -> spadl "Reads SPADL actions + canonical id helpers from" "Python import"
        vaep -> win_probability "Weights VAEP_adjusted by goal leverage into xImpact (VAEP.rate_ximpact) via" "lazy import"
        // --- Relationships: TF-56 prescriptive defensive-positioning optimiser ---
        analyst -> positioning "Optimises the best reachable defensive shape + scores positioning_gap (INJECTED fitted xt) via" "optimise_positions() / compute_positioning_gap()"
        positioning -> tracking "Reads xT-weighted pitch-control threat, kinematic TTI, goal map, ball-carrier from" "compute_threat_pc / compute_tti / resolve_defended_goals / infer_ball_carrier (PUBLIC seams; never reverse, allowlist-gated)"
        positioning -> spadl "Reads pitch geometry (field dims) + canonical id helpers from" "Python import"
        // --- Relationships: TF-52 event-only team KPIs ---
        analyst -> team_metrics "Computes event-only per-(game, team) team KPIs (pressing, progression, build-up, counter-press) via" "compute_team_kpis()"
        team_metrics -> spadl "Reads SPADL actions, add_possessions, reflection + canonical id helpers from" "Python import"
        // --- Relationships: TF-53 event-only match outcome / win-probability / xPoints ---
        analyst -> match_outcome "Computes per-(game, team) win/draw/loss + xPoints from injected per-shot xG via" "compute_match_outcome()"
        match_outcome -> spadl "Reads SPADL actions, add_possessions + canonical id helpers from" "Python import"
        # No analyst -> territorial_defense edge: the metric was DEMOTED to experimental (ADR-090,
        # construct-validity: instrument_void), so there is no public analyst-facing API. The container
        # is retained (private code, for the replacement-ghost redesign) with its internal deps below.
        territorial_defense -> tracking "Reads player positions + pitch-control threat, goal map, visibility from" "compute_threat_pc / resolve_defended_goals"
        territorial_defense -> territory "Reuses the trimmed defensive hull (Arm B membership) via" "build_trimmed_hull / Hull"
        territorial_defense -> xthreat "Values suppressed threat with an injected fitted xT via" "compute_threat_pc"

        // --- Relationships: the other import edges of the packages and the scripts ---
        atomic -> xthreat "Checks the injected fitted xT of the atomic xT features with" "require_fitted_xt (lazy import)"
        vaep -> xthreat "Checks the injected fitted xT of the xT features with" "require_fitted_xt (lazy import)"
        glossary -> spadl "Builds the one-hot entries from the action, result and body part names of" "Python import"
        gkdv -> spadl "Reads pitch dimensions from" "Python import"
        gk_decision -> spadl "Reads SPADL config + action-type ids from" "Python import"
        gk_decision -> tracking "Rebuilds the keeper's options with linkage, packing, goal map and visibility from" "PUBLIC tracking seams"
        restdefense -> spadl "Reads pitch dimensions, possessions and chronological order from" "Python import"
        restdefense -> gkdv "Scores the ghost frames with the physics arms of" "delta_das_batch / delta_threat_suppression_batch"
        territorial_defense -> spadl "Reads pitch dimensions from" "Python import"
        territory -> expected_passing "Weights the destinations of opponent passes with an injected model of" "PassCompletionModel (type import)"
        calibration -> ingest "Reads the provider files into the stored typed tables via" "read_<provider>_match"
        calibration -> keeper_identity "Resolves the keepers and puts the actor's id on SB360 frames via" "resolve_keeper_identities / apply_actor_identities_to_frames"
        calibration -> corners "Trains and validates the corner bundles of" "train_corner_routines / validate_corners / validate_corner_gk"
        calibration -> xtgk "Trains the retention model and validates the surface of" "train_gk_retention / validate_xtgk_*"
        calibration -> gkdv "Builds the arm values and probes the instruments of" "build_gkdv_arm_values / validate_xs_probe"
        calibration -> restdefense "Builds the layer-3 arm values of" "build_tf60_layer3_arm_values"
        calibration -> causal "Runs the sensitivity, power and spell studies with" "validate_*_causal / run_signoff_power"
        calibration -> coordination "Derives the parameters and validates the measures of" "calibrate_coordination / validate_*"
        calibration -> positioning "Validates the positioning gap of" "build_tf56_positioning_validity"
        calibration -> gk_decision "Validates the decision value of" "validate_gk_decision"
        calibration -> team_metrics "Measures the reliability of the team KPIs of" "validate_team_kpi_reliability"
        calibration -> territory "Validates the conceded and prevented threat of" "validate_territory_counterfactual"
        calibration -> territorial_defense "Probes the arms of the demoted metric of" "validate_territorial_defense"
        calibration -> stageContract "Declares each PIPELINE with the stage classes of" "scripts._stages"
        calibration -> campaignCtl "Registers each ADAPTER and reads the dataset lock and the gates of" "hf_jobs.registry / datasets / floor"
        campaignCtl -> stageContract "Reads the stage names, keys and tolerances of" "scripts._stages"
        campaignCtl -> spadl "Reads the goal rule and the action types for the head-to-head step from" "Python import"
        stageContract -> campaignCtl "Reads the datasets, the store client and the liveness watch of" "hf_jobs.datasets / store / liveness"

        // --- Relationships: Agent-support tooling (Phase 1 docs+shims + Phase 2 MCP server, both shipped) ---
        agent -> mcp "Runs the read-only orientation / provider / construct-validity tripwires mid-work (safe on a dirty tree) via" "stdio MCP tools"
        mcp -> calibration "Binds scripts/measure_rc4_orientation.measure() (check_orientation) + reads committed docs/research validity memos (validate_construct_validity); never run()/main()" "Python import / file read"
        mcp -> tracking "Binds read-only lib diagnostics validate_gk_position_clamp + validate_id_dtypes (diagnose_provider keeper/id_dtype) via" "Python import"
        mcp -> spadl "Binds read-only lib diagnostic detect_input_convention (diagnose_provider convention) via" "Python import"
    }

    views {
        systemContext sillyKicks "SystemContext" {
            include *
            autoLayout
        }

        container sillyKicks "Containers" {
            include *
            autoLayout
        }

        styles {
            element "Person" {
                shape Person
                background #08427B
                color #ffffff
            }
            element "Software System" {
                background #1168BD
                color #ffffff
            }
            element "External" {
                background #999999
                color #ffffff
            }
            element "Container" {
                background #438DD5
                color #ffffff
            }
            element "Library" {
                shape RoundedBox
            }
            element "Database" {
                shape Cylinder
            }
            element "Component" {
                background #85BBF0
                color #000000
            }
            relationship "Relationship" {
                color #707070
            }
        }
    }

}
