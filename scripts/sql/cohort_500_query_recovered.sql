-- Cohort 500: query GOC khoi phuc tu lich su job BigQuery cua nguoi dung (job chay 2026-10-06 02:51 UTC; file lich su do nguoi dung dua 2026-10-17).
-- Chep nguyen van, CHI thay project ID bang <project>. Agent khong chay query nay (CLAUDE.md: khong BigQuery).
-- Ghi chu (Main, 2026-10-17):
--   * Cung WHERE + ORDER BY voi bang pilot 200 (job 2026-09-25 va 2026-09-27, LIMIT 200), nen 200 ca dau theo thu tu bam = tap pilot,
--     voi dieu kien bang layer_a_cohort khong doi giua 09-27 va 10-06 (chua kiem).
--   * Ban pilot 200 ngay 2026-09-21 KHONG co dieu kien LENGTH(n.text) >= 1000 (tap 200 co the da doi ngay 09-25).
--   * Dinh nghia bang layer_a_cohort (cua so lab, chon gia tri) KHONG co trong lich su nay; ban tai lap: scripts/make_layer_a_sql.py (DECISIONS 2026-10-11).
--   * Mau thu tu: ORDER BY FARM_FINGERPRINT(note_id) -> chon gia ngau nhien, tat dinh, theo note_id (khong phai hadm_id).
CREATE OR REPLACE TABLE `<project>.mimic_derived.pilot_cohort_500` AS
SELECT
  c.note_id,
  c.subject_id,
  c.hadm_id,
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
  n.text AS note_text
FROM `<project>.mimic_derived.layer_a_cohort` c
JOIN `physionet-data.mimiciv_note.discharge` n
  ON c.note_id = n.note_id
WHERE
  c.creatinine IS NOT NULL AND c.sodium IS NOT NULL AND c.inr IS NOT NULL
  AND c.bilirubin IS NOT NULL AND c.albumin IS NOT NULL AND c.gender IS NOT NULL
  AND c.alt IS NOT NULL AND c.ast IS NOT NULL AND c.platelet IS NOT NULL
  AND c.age_at_admission IS NOT NULL
  AND LENGTH(n.text) >= 1000
ORDER BY FARM_FINGERPRINT(c.note_id)
LIMIT 500;
