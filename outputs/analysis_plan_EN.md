# Statistical analysis plan (SAP), v5 test set: UNOFFICIAL ENGLISH TRANSLATION

> **This is an unofficial translation.** The original is the Vietnamese file `outputs/analysis_plan.md`, kept unchanged
> in this repository (SHA-256 `ad541aa10b25302f60864e24c9d6921ddc7b84fe21c2aee3d1484376526e191b`). If the two differ,
> the Vietnamese original prevails. Internal file names and record references (e.g. "DECISIONS.md", "BOARD") refer to
> the author's private project log, which is not released.
>
> **Note on the analysis plan.** The plan was first written on 11 October 2026, before the test-set run, and revised on
> 14 October 2026 (a change of emphasis between RQ1 and RQ2, reported in the manuscript). It is not one of the files
> in the frozen SHA-256 lists (`outputs/frozen_hashes_v5.sha256`, `outputs/frozen_hashes_fresh.sha256`). The plan
> refers to a supervisor; the study was conducted without one. The original file is kept unchanged.
>
> **Two versions are released.** `outputs/analysis_plan_2026-10-11.md` is the version of 11 October 2026 (git commit
> 65983e8, 11:29 +0700; SHA-256 `6918ab9f678aafc041dad6558fcd0ab038f89d55e928f7d05e0a621e91b6a2d6`), committed before
> the first test-set scoring (first test-set aggregate results recorded on 12 October 2026, 09:51 +0700).
> `outputs/analysis_plan.md` is the version of 14 October 2026 (git commit c49adb1, 20:04 +0700), revised AFTER test-set
> results had been seen. `outputs/analysis_plan_diff_2026-10-11_to_2026-10-14.diff` shows the difference: only
> section 1 (central argument and the roles of RQ1 and RQ2) changed; sections 2–11 are identical.
>
> **Section 1 as written on 11 October 2026 (translation of the lines that changed):**
> Central argument: extracting labs from discharge summaries to compute clinical scores fails mainly because of
> timing — the model picks the wrong time point, and notes often do not record the latest value — which changes risk
> stratification.
> - RQ1 (core). When the latest value IS in the note, does the model choose the wrong time point (TEMPORAL_ERROR), as
>   distinct from misreading, fabrication or omission? The automatic label is checked with Layer B (PPV).
> - RQ2 (core). In what % of note×variable pairs does the note reflect the latest lab value (model-independent), by
>   time interval?
> (RQ3–RQ5 unchanged.)
>
> The translation below is of the 14 October version.

---

# Analysis plan (SAP): v5 test set (held-out) (2026-10-11)

> Written BEFORE scoring the test set (model runs in progress; nobody has seen the v5 test-set output).
> Purpose: a single place recording every decision already fixed, so that a reviewer/supervisor can check it and the paper does not "drift" with the results.
> Status: §1–§9 FIXED (DECISIONS.md 2026-10-11).

## 1. Research questions (updated 2026-10-11, journal orientation)
> REVISED 2026-10-14 (user decision, recorded in DECISIONS): CHANGE OF EMPHASIS. The 2026-10-11 version read "failures are mainly due to timing: the model picks the wrong time point, and notes often do not record the latest value". Post hoc exploratory evidence (decomposition, 2026-10-13) does not support "the model picks the wrong time point" as the main cause. The codes RQ1–RQ5 are unchanged (scripts and analyses refer to them); only the roles change: RQ2 is the MAIN question, RQ1 is SECOND. The registered RQ1/RQ2 analyses (P1…) do NOT change; the change concerns the emphasis of reporting and interpretation, decided AFTER seeing exploratory results, and must be stated in the paper (§Limitations).

Central argument (from 2026-10-14): clinical scores computed from a discharge summary lose reliability mainly because the note does NOT record the latest lab value (or records an older one), so many scores cannot be computed or fall in the wrong tier; the model choosing the wrong time point when the latest value is in the note (TEMPORAL_ERROR) is real but smaller.
- RQ2 (MAIN). In what % of note×variable pairs does the note reflect the latest lab value (model-independent), by time interval? How much of the tier loss / non-computable scores is due to missing or old values in the note versus model error (tier-loss decomposition: exploratory, post hoc)?
- RQ1 (SECOND). When the latest value IS in the note, does the model choose the wrong time point (TEMPORAL_ERROR), as distinct from misreading, fabrication or omission? The automatic label is checked with Layer B (PPV). If the PPV is low, the effect size is smaller still.
- RQ3 (consequences). In what % of cases do errors change the MELD 3.0 / FIB-4 tier, and is there a systematic bias?
- RQ4 (robustness). Do the results hold across model size (Qwen3 1.7B–14B, trend test) and model family (gemma3:12b, llama3.1:8b, secondary analysis)?
- RQ5 (remedies, secondary). (a) Does thinking (qwen3:8b, subset) reduce timing errors? (b) If the model computes the score itself (Condition 1): arithmetic errors versus extraction errors?

### Secondary analyses for RQ4 (model families) and RQ5 — fixed 2026-10-11, before seeing the test set
- Other families: same frozen scripts, only the model list changes: eval_v5_1.py (taxonomy + Wilson), score_impact_v5_1.py (score level), bootstrap_compare_v5.py with 2 fixed pairs: gemma3:12b vs qwen3:14b, llama3.1:8b vs qwen3:8b (descriptive, no multiplicity adjustment). Not included in trend_v5.py.
- Thinking: compare_think_v5.py (main: difference in T/(M+T) pooled over 7 variables, paired bootstrap CI).
- Condition 1: eval_c1.py + compare_c1_v5_labs.py (4B, 14B).

## 2. Data
- Cohort of 500 discharge summaries; fixed split: dev_tuning 20, test_heldout 480. Layer A = time-aligned structured labs (details: paper_draft §2.2, still [TO BE FILLED IN]).
- Main analyses on test_heldout (N=480). Dev is used only for prompt development.

## 3. Frozen artefacts (SHA-256, first 16 characters; full values in DECISIONS.md)
| File | Hash | Role |
|---|---|---|
| prompt_v5.py | 92b4909aa0da8505 | prompt v5.0 |
| run_v5_multimodel.py | 959ee1e9dac04e8c | inference |
| eval_v5.py | 1cdaacf1289f546c | taxonomy (copied verbatim from the locked file) |
| score_impact_v5.py | 16a3a63d9d3ba799 | score level |
| meld_calculator.py | ac30e6da1a70348d | MELD 3.0 (frozen earlier) |
| taxonomy_v2_locked.py | 75b7e9117ce87dc2 | taxonomy source (frozen earlier) |
Configuration: Qwen3 Q4_K_M (digests in DECISIONS), Ollama 0.40.2, think off, JSON schema, temperature 0, seed 42, num_ctx 16384.
Checks on receiving results: for each model notes=480, n_digests=1, n_ollama_versions=1, near_ctx_limit=0 → otherwise report before analysis.

## 4. MAIN analyses (fixed)
- P1 (RQ1/RQ2): table of taxonomy labels by variable × model; tight mode, tol 0.1; MODEL_ERROR kept in the denominator. Script: eval_v5.py.
  - Main metrics (FIXED Q1): Match rate (on rows with a reference value); Temporal rate = T/(M+T); secondary: T/GROUNDED. Proportions + Wilson: eval_v5_1.py (eval_v5.py only counts).
  - CI: Wilson 95%.
- P2 (RQ4): score level, conditions oracle / pure / hybrid; coverage, MAE, MedAE, bias, % tier preserved, over/under + two-sided binomial sign test, tier transition matrix. Script: score_impact_v5.py.
- P3 (RQ3): distribution of ground_type (GROUNDED/STALE/MENTION_NO_VALUE/ABSENT) by variable — model-independent. Script: note_structured_discrepancy_v5.py (being written; reads only the reference values + note, does not depend on model results → can be fixed later without leakage).

## 5. Sensitivity analyses (fixed)
- tol 1.0 for sodium and platelet (eval_v5_1.py --sens; other variables keep 0.1); legacy mode (±100 characters).
- FIB-4: lower cut-off 2.0 for age ≥65.
- Faithful split into F_stale / F_nonum.

## 6. Handling rules (fixed)
- Error rows (parse/schema/transient) = MODEL_ERROR, not Match, kept in the denominator; non-computable scores → lower coverage (reported, not silently excluded).
- No dialysis (no data). NO_GT excluded from the Match denominator.
- Common denominator convention: Match rate = MATCH / (number of rows with a reference value in the cohort), fixed BEFORE considering errors. Error rows with an empty reference value: not in the denominator (eval_v5.py still counts them in the Err column — subtract them when computing rates from the eval table; bootstrap_compare_v5.py already does this).
- No change to the prompt/taxonomy/scripts after seeing the test set. Any later change = a new version, rerun everything, report both.
- Known limitation in advance: Platelet — the regex captures numbers in prose (dev 8/8–8/10 F_stale without a lab-like string).

## 7. Confirmatory test by model size (FIXED 2026-10-11)
- Script: trend_v5.py. Per variable: logistic GEE, clustered by note_id, exchangeable, predictor log2(billions of parameters).
  - H1 (FIXED): Match ~ log2(size) on GROUNDED rows; secondary: all rows with a reference value.
  - H2a (FIXED, main): TEMPORAL ~ log2(size) on M or T rows; H2b secondary: on GROUNDED. The confirmatory family excludes platelet (Q4, m=7).
- Multiplicity: Holm within each family (8 variables). Report OR per doubling of size + 95% CI.
- Interpretation fixed in advance: H2 not significant + H1 significant ⇒ "size improves reading but not the choice of time point" (claim 2). Not significant ≠ equal: report with CI.

## 8. Secondary / descriptive (FIXED 2026-10-11)
- bootstrap_compare_v5.py (being written): paired differences between models (Match, Temporal, MAE, % tier preserved), percentile CI 2000 resamples, seed 2026; descriptive, no multiplicity adjustment.
- By time interval (gap): GROUNDED proportion by bin 0–6/6–12/12–24/24–48/>48 h + logistic on the gap (P3 extension).
- Any other analysis after seeing the test set: labelled "exploratory" in the paper.

## 9. Plan after v5 (FIXED 2026-10-11, Q6/Q7)
- Condition 1 (end-to-end, the model computes the score itself): prompt_c1.py DRAFT. Develop on dev (after the v5 test-set run finishes, to avoid competing for RAM), freeze (hash) and only then run on the test set. Proposed models: 4B + 14B. Analysis: eval_c1.py (arithmetic error = reported score vs calculator(model-extracted labs); end-to-end vs oracle).
- Layer B: 50 cases by simple random sampling from test_heldout (sample_layer_b.py, seed 20261011), blinded annotation (annotate_layer_b.py), round 2 after ≥7 days; layer_b_vs_taxonomy.py (being written) measures agreement between the automatic taxonomy and the human labels.
  - Order: START reading test-set notes ONLY AFTER the C1 prompt has been frozen (reading test-set notes could influence the prompt design).
  - Sample size: 50 cases → CI for a proportion ~±14% (p=0.5) — enough to detect a grossly wrong taxonomy, not enough for precise per-variable estimates; to be stated in Limitations.
- Physician (if available): rate the severity of tier-change TYPES (summary table/vignettes), without seeing case-level data.

## 10. Order of work after the runs finish
1. Check run quality (§3). 2. User approves §7–§8 → freeze (hash) trend_v5.py, bootstrap_compare_v5.py. 3. Run eval_v5 → score_impact_v5 → trend_v5 → bootstrap → make_figures_v5 (G0, run by the user). 4. Paste aggregate numbers into BOARD. 5. Write Results (G3).

---
## 11. After the methods review (Opus reviewer, 2026-10-11, before seeing the test set)

### Fixed (no decision needed)
- #7/#13: scripts/eval_v5_1.py (NEW; imports the locked functions from eval_v5.py): NO_GT considered before errors; transient errors separated (TRANSIENT), QC must = 0; prints Match rate + both Temporal definitions with Wilson CI. test_eval_v5_1.py PASS.
- #8/#9/#10/#2 (population): trend_v5.py version 2: fixed Holm m (variables that cannot be estimated → p=1); records the number of events per model + convergence; < 10 events or non-convergence → "unreliable" + permutation test within note_id; H1 main on GROUNDED; --exclude-models/--exclude-vars for sensitivity. test_trend_v5.py PASS.
- #5/#6/#18/#4 (sensitivity)/#20: scripts/score_impact_v5_1.py (being written): common subset, intention-to-score, FIB-4 main = MedAE + |log ratio|, note-level bootstrap CI, hybrid labelled "oracle-assisted ablation", two-step MELD rounding as a sensitivity analysis, column checks.
- Additional QC before analysis: each model has no transient error rows left in the final row (rerun the inference command until = 0).
- Wording: TEMPORAL_ERROR described as "a prediction equal to another value near the same keyword in the note" until Layer B estimates the label's PPV (#11).

### FIXED 2026-10-11 following the recommendations (DECISIONS.md) — the items below are decisions, no longer proposals
- Q1 (#1) Main Temporal definition: RECOMMENDED T/(M+T) (definition of the locked file; not pulled down when the model omits/misreads more; stable when the regex misses the reference value); T/GROUNDED is secondary.
- Q2 (#2/#10) Claim 2 ("size does not remove timing errors"): RECOMMENDED not to use "not significant" as evidence. Report OR per doubling + CI for H1 (Match|GROUNDED) and H2a; automatic printing rule (trend_v5.py, H2a family): DECREASES if the upper CI bound < 1 and p_holm < 0.05; DOES NOT DECREASE MEANINGFULLY if the LOWER CI bound ≥ 0.8 (excludes a decrease of > 20% in odds per doubling); INCREASES if the lower bound > 1 and p_holm < 0.05; otherwise INSUFFICIENTLY PRECISE. (Corrected 2026-10-11: the earlier version wrongly said 'upper bound ≥ 0.8'.) Variables flagged UNRELIABLE → always INSUFFICIENTLY PRECISE. Sensitivity excluding 1.7B (same test on 4B/8B/14B).
- Q3 (#4) MELD 3.0 rounding: RECOMMENDED keep the calculator (1 step) as main, 2 steps as sensitivity (no change to the frozen file). The user should still open OPTN to state it correctly in Methods.
- Q4 (#12) Platelet: RECOMMENDED excluded from the confirmatory family (Holm m=7) because of the regex defect known FROM DEV; still reported descriptively in full + warning.
- Q5 (#17) Score-level sign test: RECOMMENDED 1 confirmatory test per score (pure, 14B model; Holm m=2), the rest descriptive.
- Q6 (#14) Layer B: RECOMMENDED (a) 50 random cases (proportions, agreement) + (b) enriched sample of 50 pairs (40 TEMPORAL + 10 GT_STALE; take all if a stratum is short) chosen by a fixed-seed script AFTER eval (record selection probabilities), two stages: blinded (latest value) then adjudication of the origin of the prediction; second annotator for ≥20 cases if one can be found.
- Q7 (#15/#16) Condition 1: RECOMMENDED 0 revision rounds (as for v5; dev only to catch technical errors), formulas in the prompt, think off; split C1 errors = extraction (C1 labs vs reference) + arithmetic; compare C1 labs vs v5 labs per note; arithmetic: main = exact equality, secondary = |Δ| ≤ 1 and same tier. Think on = not done (time-consuming) or only 1 model as sensitivity.

After the user decides Q1–Q7: update §4–§9, hash (SHA-256) eval_v5_1.py, trend_v5.py, score_impact_v5_1.py, bootstrap_compare_v5.py, note_structured_discrepancy_v5.py, layer_b_vs_taxonomy.py, make_figures_v5.py, and only then run --allow-heldout for scoring.
- score_impact_v5_1.py DONE (test PASS). Note: version 5.1 does NOT include the age-based FIB-4 sensitivity (≥65 → cut-off 2.0) — this pre-specified analysis comes from score_impact_v5.py (frozen), so BOTH scripts are run at scoring. Bootstrap per model on the model's own computable set; common subset and ITS use the same resampling (paired). Rounding: also prints "half-up 1 step" to separate the effect of the tie rule (np.round) from the effect of two-step rounding.
