-- SAO LUU (2026-11-13): cac dong DU TIEU CHUAN cua layer_a_cohort, KHONG co note_text, kem thu tu bam.
-- Ly do: project o che do Sandbox, bang layer_a_cohort tu het han 2026-11-26. Bang nay la nguon gia tri tham chieu (Layer A)
-- va la nguon chon cohort; dinh nghia tao bang da mat. Sau khi sao luu, viec chon tap test moi lam duoc tai may.
-- Cung WHERE va ORDER BY voi scripts/sql/cohort_500_query_recovered.sql (khong LIMIT, khong lay text; chi lay do dai note).
-- Nguoi dung chay tren console (cong G0), thay <project> bang project ID cua minh. Agent khong chay query nay.
-- Ket qua co du lieu cap benh nhan: Save results -> CSV (local file), chuyen NGAY vao o ma hoa voi ten
--   /Volumes/meld_data/layer_a_eligible_backup.csv  va xoa ban trong Downloads. Khong luu len Google Drive/Sheets.
-- Kiem: 500 dong dau (hash_rank 1..500) phai trung dung 500 note cua cohort hien tai (script kiem se viet sau; chi in so dem).
SELECT
  ROW_NUMBER() OVER (ORDER BY FARM_FINGERPRINT(c.note_id)) AS hash_rank,
  c.note_id,
  c.subject_id,
  c.hadm_id,
  c.note_charttime,
  c.note_anchor_time,
  c.gender,
  c.age_at_admission,
  c.creatinine,
  c.sodium,
  c.inr,
  c.bilirubin,
  c.albumin,
  c.alt,
  c.ast,
  c.platelet,
  LENGTH(n.text) AS note_length
FROM `<project>.mimic_derived.layer_a_cohort` c
JOIN `physionet-data.mimiciv_note.discharge` n
  ON c.note_id = n.note_id
WHERE
  c.creatinine IS NOT NULL AND c.sodium IS NOT NULL AND c.inr IS NOT NULL
  AND c.bilirubin IS NOT NULL AND c.albumin IS NOT NULL AND c.gender IS NOT NULL
  AND c.alt IS NOT NULL AND c.ast IS NOT NULL AND c.platelet IS NOT NULL
  AND c.age_at_admission IS NOT NULL
  AND LENGTH(n.text) >= 1000
ORDER BY hash_rank;
