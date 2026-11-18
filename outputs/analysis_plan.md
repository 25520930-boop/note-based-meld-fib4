# Kế hoạch phân tích (SAP) — v5 held-out (2026-10-11)

> Viết TRƯỚC khi chấm held-out (lượt chạy model đang diễn ra; chưa ai xem output held-out v5).
> Mục đích: một chỗ duy nhất ghi mọi quyết định đã chốt, để reviewer/supervisor kiểm và để bài báo không "trôi" theo kết quả.
> Trạng thái: §1–§9 ĐÃ CHỐT (DECISIONS.md 2026-10-11).

## 1. Câu hỏi nghiên cứu (cập nhật 2026-10-11, định hướng tạp chí)
> SỬA 2026-10-14 (người dùng quyết, ghi DECISIONS): ĐẢO TRỌNG TÂM. Bản 2026-10-11 viết "thất bại chủ yếu vì yếu tố thời gian — model lấy nhầm thời điểm, và note thường không ghi giá trị mới nhất". Bằng chứng khám phá post-hoc (decompose, 2026-10-13) không ủng hộ vế "model lấy nhầm thời điểm" là nguyên nhân chính. Mã RQ1–RQ5 giữ nguyên (script/phân tích tham chiếu mã này); chỉ đổi vai trò: RQ2 là TRỌNG TÂM, RQ1 là THỨ HAI. Các phân tích RQ1/RQ2 đã đăng ký (P1…) KHÔNG đổi; việc đảo là về trọng tâm báo cáo/diễn giải, quyết định SAU khi thấy kết quả khám phá nên ghi rõ trong bài (§Limitations).
Luận điểm trung tâm (từ 2026-10-14): điểm lâm sàng tính từ discharge summary mất độ tin cậy chủ yếu vì note KHÔNG ghi (hoặc ghi giá trị cũ của) lab mới nhất, nên nhiều điểm không tính được hoặc sai tier; model chọn nhầm thời điểm khi giá trị mới nhất có trong note (TEMPORAL_ERROR) là hiện tượng có thật nhưng nhỏ hơn.
- RQ2 (TRỌNG TÂM). Note phản ánh lab mới nhất ở bao nhiêu % cặp note×biến (độc lập model), theo khoảng thời gian? Phần mất tier/không tính được do note thiếu/cũ so với do model lỗi là bao nhiêu (phân rã mất tier: khám phá post-hoc)?
- RQ1 (THỨ HAI). Khi giá trị mới nhất CÓ trong note, model có chọn sai thời điểm (TEMPORAL_ERROR) không, tách biệt với đọc sai/bịa/bỏ sót? Nhãn tự động kiểm chứng bằng Layer B (PPV). Nếu PPV thấp, kích thước hiệu ứng càng nhỏ.
- RQ3 (hệ quả). Lỗi làm đổi tier MELD 3.0 / FIB-4 ở bao nhiêu % ca, có lệch hệ thống không?
- RQ4 (độ vững). Kết quả có giữ khi đổi kích thước (Qwen3 1.7B–14B, kiểm định xu hướng) và đổi họ (gemma3:12b, llama3.1:8b, phân tích phụ)?
- RQ5 (khắc phục, phụ). (a) Thinking (qwen3:8b, tập con) có giảm lỗi thời điểm? (b) Để model tự tính điểm (Condition 1): lỗi số học so với lỗi trích xuất?

### Phân tích phụ RQ4 (họ mô hình) và RQ5 — chốt 2026-10-11, trước khi xem held-out
- Họ khác: cùng script đóng băng, chỉ đổi danh sách model: eval_v5_1.py (taxonomy + Wilson), score_impact_v5_1.py (mức điểm), bootstrap_compare_v5.py với 2 cặp cố định: gemma3:12b vs qwen3:14b, llama3.1:8b vs qwen3:8b (mô tả, không hiệu chỉnh đa so sánh). Không đưa vào trend_v5.py.
- Thinking: compare_think_v5.py (chính: hiệu T/(M+T) gộp 7 biến, CI bootstrap ghép cặp).
- Condition 1: eval_c1.py + compare_c1_v5_labs.py (4B, 14B).

## 2. Dữ liệu
- Cohort 500 discharge summaries; split cố định: dev_tuning 20, test_heldout 480. Layer A = lab cấu trúc căn thời gian (chi tiết: paper_draft §2.2, còn [CẦN BẠN ĐIỀN]).
- Phân tích chính trên test_heldout (N=480). Dev chỉ dùng để phát triển prompt.

## 3. Artefact đóng băng (SHA-256, 16 ký tự đầu; đầy đủ trong DECISIONS.md)
| File | Hash | Vai trò |
|---|---|---|
| prompt_v5.py | 92b4909aa0da8505 | prompt v5.0 |
| run_v5_multimodel.py | 959ee1e9dac04e8c | suy luận |
| eval_v5.py | 1cdaacf1289f546c | taxonomy (chép nguyên văn từ file khóa) |
| score_impact_v5.py | 16a3a63d9d3ba799 | mức điểm |
| meld_calculator.py | ac30e6da1a70348d | MELD 3.0 (đóng băng từ trước) |
| taxonomy_v2_locked.py | 75b7e9117ce87dc2 | nguồn taxonomy (đóng băng từ trước) |
Cấu hình: Qwen3 Q4_K_M (digest trong DECISIONS), Ollama 0.40.2, think off, JSON schema, temperature 0, seed 42, num_ctx 16384.
Kiểm khi nhận kết quả: mỗi model notes=480, n_digests=1, n_ollama_versions=1, near_ctx_limit=0 → nếu không, báo trước khi phân tích.

## 4. Phân tích CHÍNH (đã chốt)
- P1 (RQ1/RQ2): bảng nhãn taxonomy theo biến × model; mode tight, tol 0,1; MODEL_ERROR giữ trong mẫu số. Script: eval_v5.py.
  - Chỉ số chính (CHỐT Q1): Match rate (trên dòng có GT); Temporal rate = T/(M+T); phụ: T/GROUNDED. Tỉ lệ + Wilson: eval_v5_1.py (eval_v5.py chỉ đếm).
  - CI: Wilson 95%.
- P2 (RQ4): mức điểm, điều kiện oracle / pure / hybrid; độ phủ, MAE, MedAE, bias, % giữ tier, over/under + sign test nhị thức hai phía, ma trận chuyển tier. Script: score_impact_v5.py.
- P3 (RQ3): phân bố ground_type (GROUNDED/STALE/MENTION_NO_VALUE/ABSENT) theo biến — độc lập model. Script: note_structured_discrepancy_v5.py (đang viết; chỉ đọc GT + note, không phụ thuộc kết quả model → có thể chốt sau mà không gây rò rỉ).

## 5. Sensitivity (đã chốt)
- tol 1,0 cho Sodium và Platelet (eval_v5_1.py --sens; biến khác giữ 0,1); mode legacy (±100 ký tự).
- FIB-4: ngưỡng dưới 2,0 cho tuổi ≥65.
- Faithful tách F_stale / F_nonum.

## 6. Quy tắc xử lý (đã chốt)
- Dòng lỗi (parse/schema/tạm thời) = MODEL_ERROR, không Match, giữ trong mẫu số; điểm không tính được → giảm độ phủ (báo cáo, không loại im lặng).
- Không dialysis (không có dữ liệu). NO_GT loại khỏi mẫu số Match.
- Quy ước mẫu số thống nhất: Match rate = MATCH / (số dòng có GT trong cohort), xác định TRƯỚC khi xét lỗi. Dòng lỗi mà GT trống: không vào mẫu số (eval_v5.py vẫn đếm nó ở cột Err — khi tính tỉ lệ từ bảng eval phải trừ ra; bootstrap_compare_v5.py đã làm đúng như vậy).
- Không chỉnh prompt/taxonomy/script sau khi thấy held-out. Mọi thay đổi sau = phiên bản mới, chạy lại toàn bộ, báo cáo cả hai.
- Hạn chế đã biết trước: Platelet — regex bắt số trong văn xuôi (dev 8/8–8/10 F_stale không có chuỗi dạng xét nghiệm).

## 7. Kiểm định xác nhận theo kích thước (ĐÃ CHỐT 2026-10-11)
- Script: trend_v5.py. Mỗi biến: GEE logistic, cụm note_id, exchangeable, biến log2(tỷ tham số).
  - H1 (CHỐT): Match ~ log2(size) trên dòng GROUNDED; phụ: mọi dòng có GT.
  - H2a (CHỐT, chính): TEMPORAL ~ log2(size) trên dòng M hoặc T; H2b phụ: trên GROUNDED. Họ xác nhận không gồm platelet (Q4, m=7).
- Đa so sánh: Holm trong mỗi họ (8 biến). Báo OR mỗi lần gấp đôi kích thước + CI 95%.
- Diễn giải trước: H2 không có ý nghĩa + H1 có ý nghĩa ⇒ "kích thước cải thiện đọc nhưng không cải thiện chọn thời điểm" (claim 2). Không có ý nghĩa ≠ bằng nhau: báo kèm CI.

## 8. Thứ cấp / mô tả (ĐÃ CHỐT 2026-10-11)
- bootstrap_compare_v5.py (đang viết): khác biệt ghép cặp giữa các model (Match, Temporal, MAE, % giữ tier), CI percentile 2000 lần, seed 2026; mô tả, không hiệu chỉnh đa so sánh.
- Theo khoảng thời gian (gap): tỉ lệ GROUNDED theo bin 0–6/6–12/12–24/24–48/>48 h + logistic theo gap (P3 mở rộng).
- Mọi phân tích khác sau khi thấy held-out: gắn nhãn "khám phá" (exploratory) trong bài.

## 9. Kế hoạch sau v5 (ĐÃ CHỐT 2026-10-11, Q6/Q7)
- Condition 1 (end-to-end, model tự tính điểm): prompt_c1.py NHÁP. Phát triển trên dev (sau khi held-out v5 chạy xong, tránh tranh RAM), đóng băng (hash) rồi mới chạy held-out. Model đề xuất: 4B + 14B. Phân tích: eval_c1.py (lỗi số học = điểm báo vs calculator(lab model trích); end-to-end vs oracle).
- Layer B: 50 ca ngẫu nhiên đơn giản từ test_heldout (sample_layer_b.py, seed 20261011), gán nhãn mù (annotate_layer_b.py), vòng 2 sau ≥7 ngày; layer_b_vs_taxonomy.py (đang viết) đo đồng thuận taxonomy tự động vs người.
  - Thứ tự: CHỈ bắt đầu đọc note held-out SAU KHI prompt C1 đã đóng băng (đọc note held-out có thể ảnh hưởng thiết kế prompt).
  - Cỡ mẫu: 50 ca → CI cho một tỉ lệ ~±14% (p=0,5) — đủ để phát hiện taxonomy sai lớn, không đủ để ước lượng chính xác theo từng biến; ghi trong Limitations.
- Bác sĩ (nếu có): đánh giá mức nghiêm trọng các KIỂU chuyển tier (bảng tổng hợp/vignette), không xem dữ liệu cấp ca.

## 10. Thứ tự thực hiện sau khi chạy xong
1. Kiểm chất lượng lượt chạy (§3). 2. Người dùng duyệt §7–§8 → đóng băng (hash) trend_v5.py, bootstrap_compare_v5.py. 3. Chạy eval_v5 → score_impact_v5 → trend_v5 → bootstrap → make_figures_v5 (G0, người dùng chạy). 4. Dán số tổng hợp vào BOARD. 5. Viết Results (G3).

---
## 11. Sau review phương pháp (reviewer Opus, 2026-10-11, trước khi xem held-out)

### Đã sửa (không cần quyết)
- #7/#13: scripts/eval_v5_1.py (MỚI; import hàm khóa từ eval_v5.py): NO_GT xét trước lỗi; lỗi tạm thời tách riêng (TRANSIENT), QC phải = 0; in Match rate + hai định nghĩa Temporal kèm Wilson CI. test_eval_v5_1.py PASS.
- #8/#9/#10/#2(dân số): trend_v5.py bản 2: Holm m cố định (biến không ước lượng → p=1); ghi số sự kiện từng model + hội tụ; < 10 sự kiện hoặc không hội tụ → "không tin cậy" + kiểm định hoán vị trong note_id; H1 chính trên GROUNDED; --exclude-models/--exclude-vars cho sensitivity. test_trend_v5.py PASS.
- #5/#6/#18/#4(sensitivity)/#20: scripts/score_impact_v5_1.py (đang viết): tập chung (common subset), intention-to-score, FIB-4 chính = MedAE + |log tỉ số|, CI bootstrap theo note, hybrid gắn nhãn "ablation có oracle", làm tròn MELD 2 bước là sensitivity, kiểm cột.
- QC bổ sung trước phân tích: mỗi model không còn dòng lỗi tạm thời ở dòng cuối (chạy lại lệnh suy luận cho tới khi = 0).
- Cách viết: TEMPORAL_ERROR mô tả là "dự đoán trùng một giá trị khác gần cùng từ khóa trong note" cho tới khi Layer B ước lượng PPV của nhãn (#11).

### ĐÃ CHỐT 2026-10-11 theo khuyến nghị (DECISIONS.md) — các mục dưới đây là quyết định, không còn là đề xuất
- Q1 (#1) Định nghĩa Temporal chính: KHUYẾN NGHỊ T/(M+T) (định nghĩa của file khóa; không bị kéo xuống khi model bỏ sót/đọc sai nhiều hơn; ổn định khi regex bỏ sót GT); T/GROUNDED là phụ.
- Q2 (#2/#10) Luận điểm 2 ("kích thước không xóa lỗi thời điểm"): KHUYẾN NGHỊ không dùng "không có ý nghĩa" làm bằng chứng. Báo OR mỗi lần gấp đôi + CI cho H1 (Match|GROUNDED) và H2a; quy tắc in tự động (trend_v5.py, họ H2a): GIẢM nếu cận trên CI < 1 và p_holm < 0,05; KHÔNG GIẢM ĐÁNG KỂ nếu cận DƯỚI CI ≥ 0,8 (loại trừ mức giảm > 20% odds mỗi lần gấp đôi); TĂNG nếu cận dưới > 1 và p_holm < 0,05; còn lại KHÔNG ĐỦ CHÍNH XÁC. (Sửa 2026-10-11: bản trước ghi nhầm 'cận trên ≥ 0,8'.) Biến có cờ KHÔNG TIN CẬY → luôn KHÔNG ĐỦ CHÍNH XÁC. Sensitivity bỏ 1.7B (lặp lại cùng kiểm định trên 4B/8B/14B).
- Q3 (#4) Làm tròn MELD 3.0: KHUYẾN NGHỊ giữ calculator (1 bước) là chính, 2 bước là sensitivity (không phải sửa file đóng băng). Người dùng vẫn nên mở OPTN để ghi đúng trong Methods.
- Q4 (#12) Platelet: KHUYẾN NGHỊ loại khỏi họ kiểm định xác nhận (Holm m=7) vì khuyết điểm regex đã biết TỪ DEV; vẫn báo mô tả đầy đủ + cảnh báo.
- Q5 (#17) Sign test mức điểm: KHUYẾN NGHỊ 1 kiểm định xác nhận cho mỗi điểm (pure, model 14B; Holm m=2), còn lại mô tả.
- Q6 (#14) Layer B: KHUYẾN NGHỊ (a) 50 ca ngẫu nhiên (tỉ lệ, đồng thuận) + (b) mẫu làm giàu 50 cặp (40 TEMPORAL + 10 GT_STALE; tầng thiếu thì lấy hết) chọn bằng script seed cố định SAU eval (ghi xác suất chọn), hai giai đoạn: mù (giá trị mới nhất) rồi phân xử nguồn gốc dự đoán; người gán thứ hai cho ≥20 ca nếu tìm được.
- Q7 (#15/#16) Condition 1: KHUYẾN NGHỊ 0 vòng chỉnh (như v5; dev chỉ để bắt lỗi kỹ thuật), có công thức trong prompt, think off; tách lỗi C1 = trích xuất (lab C1 vs GT) + số học; so lab C1 vs lab v5 theo note; số học: chính = bằng tuyệt đối, phụ = |Δ| ≤ 1 và cùng tier. Think on = không làm (tốn thời gian) hoặc chỉ 1 model làm sensitivity.

Sau khi người dùng quyết Q1–Q7: cập nhật §4–§9, băm (SHA-256) eval_v5_1.py, trend_v5.py, score_impact_v5_1.py, bootstrap_compare_v5.py, note_structured_discrepancy_v5.py, layer_b_vs_taxonomy.py, make_figures_v5.py, rồi mới chạy --allow-heldout cho phần chấm.
- score_impact_v5_1.py XONG (test PASS). Lưu ý: bản 5.1 KHÔNG có sensitivity FIB-4 theo tuổi (≥65 → ngưỡng 2,0) — phần đã đăng ký trước này lấy từ score_impact_v5.py (đóng băng), nên khi chấm chạy CẢ HAI script. Bootstrap theo model trên tập tính được của chính model; tập chung và ITS dùng cùng một lần lấy mẫu (ghép cặp). Làm tròn: in thêm "half-up 1 bước" để tách tác động quy tắc tie (np.round) khỏi tác động làm tròn 2 bước.
