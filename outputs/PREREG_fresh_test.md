# PRE-REGISTRATION — fresh test set for the frozen v5 protocol

Status: FROZEN 2026-11-13 (SHA-256 of this file and of the scripts listed in outputs/frozen_hashes_fresh.sha256 recorded in DECISIONS.md). Frozen AFTER the reproduction gate (§1.2) passed on the original cohort (results/2026-11-13/fresh_check_backup.txt: 500/500 notes, 4000/4000 reference values) and a full synthetic dry run (scripts/test_fresh_dry_run.py), and BEFORE any fresh note was selected, any fresh note text was retrieved or any model was run on a fresh note. Nothing below changes after freezing; deviations are reported as deviations. Design choices were delegated by the user to the Main agent after one design review; facts in §8 were supplied by the user.

Purpose: the 480 original test notes were used in pilot analyses (pilot prompts v3.1/v4.3 were run on all 500 notes; HISTORY.md), so they are a "previously piloted" test set. A fresh set not used in any prior run or analysis of this project gives a confirmatory replication of the main automatic outcomes under the frozen v5.0 protocol.

## 1. Selection (G0: the user runs SQL; agents never see notes)
1.1 Source: the same eligibility query as the original cohort (scripts/sql/cohort_500_query_recovered.sql: derived table `layer_a_cohort`, same WHERE incl. note length ≥ 1,000 characters and non-null sex and age, ORDER BY FARM_FINGERPRINT(note_id)).
1.2 Reproduction gate (FIRST): the query without exclusions, LIMIT 500, must return exactly the 500 original note_ids AND the same 4,000 reference values (8 per note), compared locally by a hashed script that prints only counts ("500/500 notes, 4000/4000 values"). Any mismatch: STOP, no fresh set is drawn until the user decides.
1.3 Exclusions (applied locally by a hashed script on the first ~1,500 notes in hash order, so no list of old identifiers is uploaded): (a) the 500 original notes; (b) every note of any patient (subject_id) in the original 500; (c) every note and every patient of any earlier pilot set, including the 2026-09-21 pilot drawn without the length filter, the five notes once referenced in chat (DECISIONS 2026-10-09), and any run with externally hosted models (lists from the user, §8 Q1).
1.4 Draw: the first 480 remaining notes in FARM_FINGERPRINT(note_id) order, at most one note per patient (first by hash order). This differs from the original design (500 notes from 484 patients) and is reported as an intentional difference; note-level and patient-level bootstrap coincide. No development split.
1.5 Reference (Layer A): the reference columns of `layer_a_cohort`, exactly as for the original cohort. The re-implementation (scripts/make_layer_a_sql.py, discharge-time anchor, 24 h) is used only as a cross-check and its agreement rate is reported.
1.6 Files: a NEW, EMPTY data directory (e.g. /Volumes/meld_data/fresh/) holding mimic_cohort_500.csv and mimic_cohort_split_500.csv in the original format, all 480 notes labelled `test_heldout`. No file from the original directory is copied into it (run scripts skip notes already present in a result file). All analysis output goes to a NEW output directory given explicitly as the second argument of run_analyses_v5.sh (never the default, which holds the original results).

## 2. Models and inference (unchanged)
Prompt v5.0 (frozen SHA-256), six models (Qwen3 1.7B, 4B, 8B, 14B; Gemma 3 12B; Llama 3.1 8B), same quantisation and digests (digests must equal those recorded for the original run; otherwise STOP), thinking off, temperature 0, seed 42, num_ctx 16,384.
Ollama version: reinstall 0.40.2 (original) if possible. If 0.40.8 is kept: before any fresh note is run, rerun the 20 development notes with all six models and compare cell by cell with the original outputs; proceed only if ≥ 95% of cells are identical for every model; otherwise STOP and report. The version used is reported.
Condition 1 (Qwen3 4B, 14B): run on the fresh set (§8 Q2 may veto). No thinking experiment, no annotation, no prompt or taxonomy change.

## 3. Analyses (unchanged, automatic only)
Frozen bundle (outputs/frozen_hashes_v5.sha256) via run_analyses_v5.sh with the fresh data directory and the new output directory; family models and post hoc scripts run with the same command lines as for the original results, with `--split test_heldout --allow-heldout`, the six `--models`, B = 2,000 and seed 20261020: tier_confusion.py, decompose_tier_loss.py, the INR-imputation baseline, missing_inputs_by_variable.py, patient_cluster_bootstrap.py (grounding part); for Condition 1: run_c1.py, eval_c1.py, c1_decompose. These scripts, the selection/exclusion scripts and the SQL are listed with SHA-256 in outputs/frozen_hashes_fresh.sha256 before the draw. A full dry run on synthetic data in a fresh-style directory (test_heldout only, one note per patient, separate output directory) must pass first.

## 4. Replication outcomes (fixed now)
| # | Outcome | Original value | Source | Type |
|---|---|---|---|---|
| R1 | Pooled automatic grounding (8 variables) | 62.6% | results/2026-10-13/analysis_qwen/12_note_structured.txt:13 | sample replication (model-independent) |
| R2 | INR grounding | 12.7% | same file:8 | sample replication |
| R3 | Note-only MELD 3.0 tier agreement, intention-to-score, five models other than Qwen3 1.7B | 4.8–12.1% | results/2026-10-20/tier_confusion.txt:7-11 | protocol replication |
| R4 | Same in the "hybrid" condition (structured INR and platelet; for MELD only INR matters) | 61.7–75.8% | results/2026-10-20/tier_confusion.txt:24-28 | protocol replication |
| R5 | Confirmatory H2a: TEMPORAL_ERROR T/(M+T) decreases with Qwen3 size (GEE, Holm m = 7) | decreases for 6 of 7 variables | results/2026-10-13/analysis_qwen/05_trend_confirm.txt:24-30 | protocol replication |
| R6 | Condition 1 MELD exactly equal to the calculator on the model's own complete extraction (denominator = notes with a reported score and complete own extraction; reported only if n ≥ 30 per model) | 13/84 (4B), 5/51 (14B) | results/2026-10-13/c1_heldout/eval_c1_heldout.txt:5-12 | protocol replication |

## 5. Replication rule (fixed now)
For R1–R4 the quantity is the difference (fresh − original) with a 95% CI (independent samples; note-level bootstrap, B = 2,000, for R1, R3, R4; Wilson-based for R2).
- R1, R2, R3 replicate if the 95% CI of the difference lies within ±5 percentage points; R4 if within ±8 points. For R3 and R4 the outcome replicates if this holds for at least 4 of the 5 models.
- R5 replicates if the same direction is significant (Holm p < 0.05) for at least 5 of the 6 variables significant originally.
- R6 replicates if the proportion is below 30% for both models.
- Qualitative anchors (weak checks, reported but secondary): INR grounding < 25%; note-only MELD agreement < 20% and hybrid agreement > 50% for all five models.
Overall statement (fixed wording): "replicated" if R2, R3 and R4 all replicate; "partly replicated" if one or two of them do; "not replicated" if none does. R1, R5 and R6 are reported individually.

## 6. Reporting (fixed now)
- The two sets are never pooled. The original 480 notes stay described as "previously piloted"; all original numbers stay as reported.
- The Abstract gets one sentence with the overall statement and the fresh R2, R3, R4 values, whatever the result; non-replication is stated in the Abstract in the same place.
- Every R outcome appears in a Supplementary table with original and fresh estimates, differences and CIs. A Results subsection summarises them.
- Template sentences: (replicated) "In a pre-registered replication on 480 notes not used in any earlier analysis, INR grounding was X%, note-only MELD 3.0 tier agreement X–X% and oracle-assisted agreement X–X%, consistent with the original estimates."; (not/partly) "…, which differed from the original estimates (difference X points, 95% CI X to X)."
- The main paper's headline numbers remain the original ones; fresh numbers are labelled as replication.

## 7. Not done
No manual annotation, no adjudication, no thinking experiment, no new model, no change of tolerance, window or keyword list on the fresh set.

## 8. User answers (2026-11-13) and what is still needed before freezing
A1. ANSWERED: every note used in earlier runs (2026-09-21 pilot, externally hosted model runs, the five notes referenced in chat) was inside the original 500. Exclusion 1.3(c) therefore adds nothing beyond 1.3(a)–(b).
A2. Condition 1 on the fresh set: default RUN stands (no veto; confirmed again when the RUN_REQUEST is issued).
A3. Ollama: OPEN. The version does not change model weights or the prompt; it can change speed and, rarely, exact outputs. Default if the user does not choose: keep 0.40.8 with the ≥ 95% identical-cell gate on the 20 development notes for all six models; if the gate fails, reinstall 0.40.2.
A4 (update 2026-11-13). ANSWERED: the table exists (schema screenshot from the user: note_id, subject_id, hadm_id, note_charttime, note_anchor_time, gender, age_at_admission and the eight laboratory columns). Whether it is unchanged is tested by gate 1.2. The project is in Sandbox mode, where tables can expire: the user checks the expiry and last-modified dates. A3 (update): recommended choice is Ollama 0.40.2 (same as the original run).
A4 (original text). `layer_a_cohort`: OPEN. The selection QUERY is in the repository, but it reads a derived TABLE in the user's BigQuery project whose definition was lost; the user must check in the console that the table still exists (gate 1.2 then tests whether it is unchanged).
A5. ANSWERED: machine time available.

Original questions (kept for the record):
Q1. Lists (note_id / subject_id, kept on your machine) of every note used in earlier runs outside the 500: the 2026-09-21 pilot, the externally hosted model runs, the five notes referenced in chat. If all were inside the original 500, say so.
Q2. Veto Condition 1 on the fresh set? (default: run; + ~1 night)
Q3. Ollama: reinstall 0.40.2, or keep 0.40.8 with the ≥ 95% identical-cell gate?
Q4. Does `layer_a_cohort` still exist unchanged in your BigQuery project? (If not, gate 1.2 fails.)
Q5. Machine time ≈ 1–2 days for six models (+ Condition 1): confirm.

## 9. Execution details fixed at freezing (from the synthetic dry run)
- Source of the eligible set: the local backup /layer_a_eligible_backup.csv exported on 2026-11-13 from `layer_a_cohort` (created and last modified 2026-09-27, before the original draw; the table expires 2026-11-26), 11,585 eligible notes, produced by scripts/sql/layer_a_eligible_backup.sql. Selection is done locally by scripts/fresh_select.py; note text for the 480 selected notes is retrieved from the MIMIC-IV-Note discharge table by the generated SQL and checked by length against the backup (scripts/fresh_build_dir.py).
- Exclusion 1.3(c): the user states that all earlier runs used notes inside the original 500, so (a) and (b) cover it.
- Ollama: 0.40.2 (version of the original run) is the planned version. If it cannot be installed, 0.40.8 with the gate of §2 (≥ 95% identical cells on the 20 development notes for all six models, run in the ORIGINAL data directory with a separate output prefix) applies. The version actually used is reported.
- Gemma 3 12B and Llama 3.1 8B are run directly on `test_heldout` of the fresh directory (the development quality check in chain_families.sh does not apply: the fresh directory has no development split).
- Every analysis writes to new locations: second argument of run_analyses_v5.sh, and C1_INBOX / P3_INBOX for the Condition 1 and post hoc chains. The original result directories are not written to.
- Condition 1 (Qwen3 4B, 14B) is run on the fresh set.
- The fresh split file carries note_id, subject_id, hadm_id, gender, age_at_admission, dataset_split (same columns as the original split file).
