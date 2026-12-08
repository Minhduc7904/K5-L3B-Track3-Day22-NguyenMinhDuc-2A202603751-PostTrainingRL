# Báo cáo Day 22

| Mục | Nội dung (kèm tệp, step hoặc ID làm nguồn) |
|---|---|
| 1 · Môi trường: link fork, commit, GPU (hoặc chỉ CPU), phiên bản Python và TRL | Fork `github.com/Minhduc7904/K5-L3B-Track3-Day22-NguyenMinhDuc-2A202603751-PostTrainingRL`, commit khóa protocol `ffbdd06`, held-out `09b622c`. GPU Kaggle Tesla T4 (sm_75), fp16, Python 3.13.16, TRL 1.19.0, torch 2.11.0+cu130. Laptop: Python 3.12.6 (`results/preflight.json`). Chi tiết ở mục 1 bên dưới. |
| 2 · Dữ liệu và calibration (240 ID, dự đoán zero-std) | 240 ID DAPO lọc 1 ≤ c ≤ 7, cân bằng 4 họ. Dự đoán zero-std (G = 8): GRPO 0,423, DAPO 0,028 (`results/calibration.json`). Chi tiết ở mục 2. |
| 3 · Trace và 4 metric train của mỗi profile; so `frac_reward_zero_std` với dự đoán; giải thích rollout reuse | Trace khớp 2 nhóm mỗi profile (`results/trace.json`). Bảng 4 metric tại step 1, 10, 30, 59/60 của mỗi profile; zero-std bước 1: GRPO 0,25 (dự đoán 0,423), DAPO 0,0 (dự đoán 0,028). Clip chỉ khác 0 ở bước dùng lại rollout. Chi tiết ở mục 3. |
| 4 · Dev và threshold đã chọn; bảng ba checkpoint (base, GRPO, DAPO); CI; quyết định; một lỗi cụ thể theo ID; giới hạn của CI; giới hạn khi hai model khác nhau nhiều thứ cùng lúc | Held-out pass@1: base 0,5325, GRPO 0,950, DAPO 0,970. Δ DAPO − base = +0,4375, CI 95% [0,399; 0,476]. Quyết định **ACCEPT_DAPO** (`results/metrics.json`). DAPO − GRPO = +0,020, CI [−0,001; 0,043] chứa 0. Lỗi theo ID: `two_channels-0049`, `two_channels-0009`. Chi tiết ở mục 4. |
| 5 · FPR, score inflation, exploit mới, cách vá (mô tả ở đây, không sửa `rlvr/verifiers.py` sau khi lock protocol), và ví dụ câu trả lời đúng vẫn được chấm đúng | FPR trên `hack_bank`: weak 0,625 (25/40), C1 0,0. Inflation của DAPO held-out: 0,0 ở cả 2 họ (`results/hacking.json`). Exploit mới `minus_as_sign` (`Đáp số: 20-8` với đáp án −8). Vá trong `submission/stretch/patched_weak_verifier.py`. Chi tiết ở mục 5. |
| 6 · Bonus (S1–S4) đã làm, hoặc ghi không làm | Làm S3 (verifier JSON) và S4 (Dr. GRPO, ví dụ tính tay kèm test) trong `submission/stretch/`, 26 test đạt. Không làm S1, S2 (cần thêm run GPU). Chi tiết ở mục 6. |

---

## 1. Môi trường

| Hạng mục | Giá trị | Nguồn |
|---|---|---|
| Fork | `https://github.com/Minhduc7904/K5-L3B-Track3-Day22-NguyenMinhDuc-2A202603751-PostTrainingRL` | |
| Commit | `ffbdd06` (CP4: lock protocol), `09b622c` (CP4: evaluate heldout) | `git log` |
| GPU | Kaggle, Tesla T4, sm_75, fp16 | `results/own/manifest.json` → `train.*.hardware` |
| Phiên bản GPU | Python 3.13.16, torch 2.11.0+cu130, TRL 1.19.0, transformers 5.24.1, peft 0.22.0 | `results/own/manifest.json` |
| Model | `Qwen/Qwen3.5-2B`, revision `15852e8c…`, LoRA r = 16, seed 22 | `results/own/manifest.json` |
| Laptop (CPU) | Windows 11, Python 3.12.6, pytest 8.4.2 | `results/preflight.json` |
| Thời gian train | GRPO 1.076 s (≈ 17,9 phút), DAPO ≈ 25,1 phút (tổng `step_time`) | `wall_seconds`, `results/own/*_log.jsonl` |

## 2. Dữ liệu và calibration

- **Chia split** (`results/data/manifest.json`, seed 22): train pool và dev thuộc 4 họ `restock`, `pack_damage`, `three_batches`, `shortfall`. Held-out chỉ có 2 họ `two_sites` và `two_channels`, mỗi họ 100 bài. Như vậy held-out đo khả năng tổng quát sang dạng bài chưa gặp lúc train. Bài trùng (cùng ID, prompt SHA-256 hoặc fingerprint) bị loại; SHA-256 của các split khớp `data/expected/public.json` (test `test_seed_reproducible_sha`).
- **Calibration** (`data/base_passrate.jsonl`): model gốc có c lần đúng trên 8 lần thử cho mỗi bài. Tập DAPO giữ 240 bài có 1 ≤ c ≤ 7, ưu tiên c gần 4, lấy luân phiên theo họ. Tập GRPO là 240 bài lấy ngẫu nhiên từ train pool (seed 22).
- **Dự đoán tỷ lệ zero-std** (G = 8, p = c/8, P = p⁸ + (1 − p)⁸), trích từ `results/calibration.json`:
  - `train_grpo`: **0,4227**. Gần một nửa số nhóm sẽ đồng điểm, vì nhiều bài model gốc luôn đúng (c = 8) hoặc luôn sai (c = 0).
  - `train_dapo`: **0,0277**. Thấp hơn khoảng 15 lần, đúng mục tiêu của bước lọc offline.

## 3. Trace và 4 metric train

### Trace (`results/trace.json`)

`python run.py trace --source own` chấm lại reward bằng `rlvr/rewards.py` và advantage bằng `rlvr/objectives.py`, rồi so với số trainer đã ghi lúc train. Cả 4 nhóm đều khớp (lệch advantage dưới 1e-6):

| Profile | ID | Step | Reward của 8 mẫu | Advantage | zero-std |
|---|---|---|---|---|---|
| GRPO | `pack_damage-0116` | 9 | 7 × 1,1 và 1 × 0,0 | 0,3535 / −2,4742 | 0 |
| GRPO | `shortfall-0112` | 11 | 8 × 1,1 | 0 | 1 |
| DAPO | `restock-0200` | 9 | 4 × 1,1 và 4 × 0,1 | ±0,9352 | 0 |
| DAPO | `restock-0205` | 9 | 8 × 1,1 | 0 | 1 |

Nhóm GRPO `pack_damage-0116` cho thấy std mẫu khuếch đại advantage của mẫu sai duy nhất lên −2,47, trong khi các mẫu đúng chỉ nhận +0,35.

### 4 metric train (`results/own/grpo_log.jsonl`, `results/own/dapo_log.jsonl`)

| Profile | Step (generation, dùng lại rollout?) | `frac_reward_zero_std` | `completions/clipped_ratio` | `entropy` | `clip_ratio/region_mean` | correctness |
|---|---|---:|---:|---:|---:|---:|
| GRPO | 1 (gen 1, mới) | 0,25 | 0,0 | 0,0953 | 0,0 | 0,5625 |
| GRPO | 10 (gen 5, dùng lại) | 0,0 | 0,0 | 0,1245 | 0,0163 | 0,75 |
| GRPO | 30 (gen 15, dùng lại) | 0,5 | 0,0 | 0,2021 | 0,0034 | 0,9375 |
| GRPO | 59 (gen 30, mới) | 1,0 | 0,0 | 0,1158 | 0,0 | 1,0 |
| GRPO | 60 (gen 30, dùng lại) | 1,0 | 0,0 | 0,1154 | 0,0 | 1,0 |
| DAPO | 1 (gen 1, mới) | 0,0 | 0,0 | 0,1379 | 0,0 | 0,6562 |
| DAPO | 10 (gen 8, dùng lại) | 0,5 | 0,0 | 0,1688 | 0,0147 | 0,625 |
| DAPO | 30 (gen 35, dùng lại) | 0,75 | 0,0 | 0,1741 | 0,0040 | 1,0 |
| DAPO | 59 (gen 80, mới) | 0,8056 | 0,0 | 0,0630 | 0,0 | 0,9583 |
| DAPO | 60 (gen 80, dùng lại) | 0,8056 | 0,0 | 0,0628 | 0,0 | 0,9583 |

**`frac_reward_zero_std` so với dự đoán:**
- **GRPO**: bước 1 đo được 0,25 (1/4 nhóm), dự đoán 0,423. Mỗi bước chỉ có 4 nhóm nên giá trị đo chỉ nhận các mức 0; 0,25; 0,5…, rất nhiễu. Trung bình 5 bước đầu là 0,35 (`manifest.json` → `train.grpo.first5`), gần với dự đoán. Sau đó tỷ lệ tăng dần: trung bình 30 generation là 0,567; generation 26–27 còn 0,25 và 0,5, rồi 3 generation cuối (bước 55–60) đều bằng 1,0 (`manifest.json` → `train.grpo.last5` = 1,0). Lý do là model học xong (correctness = 1,0), p tiến về 1 nên cả nhóm cùng đúng và không còn tín hiệu.
- **DAPO**: bước 1 đo được 0,0, dự đoán 0,028, khớp. 8 generation đầu có `ds/signal_rate` = 1,0. Về sau model giải đúng gần hết tập train, nên Dynamic Sampling phải sinh đủ 3 vòng ở 24/30 generation. Có 3 lần `signal_rate` = 0 (bước 43, 45, 53), tức batch phải bù hoàn toàn bằng nhóm zero-std. Tổng cộng sinh **252 nhóm qua 80 vòng** để có 120 vị trí trong batch. `signal_rate` trung bình là 0,592. Log `frac_reward_zero_std` của DAPO tính trên mọi vòng sinh, nên giá trị lẻ như 0,6944 ở bước 20 là trung bình của nhiều vòng.

**Rollout reuse (`num_iterations = 2`):** mỗi generation dùng cho 2 bước update. Ở bước đầu tiên ngay sau khi sinh, policy hiện tại trùng policy sinh rollout nên ratio = 1, không token nào bị clip. Đo được: `clip_ratio/region_mean` trung bình đúng bằng **0,0 ở mọi bước sinh mới** của cả hai profile, và bằng **0,0042 (GRPO) và 0,0050 (DAPO) ở các bước dùng lại**. Bước dùng lại cũng nhanh hơn vì không phải sinh: `step_time` trung bình GRPO 23,8 s (bước sinh mới) so với 10,8 s (bước dùng lại), DAPO 39,3 s so với 11,0 s (`*_log.jsonl`). DAPO chậm hơn ở bước sinh mới vì Dynamic Sampling có thể sinh tới 3 vòng.

**Entropy:**
- GRPO dao động 0,065–0,242 (đỉnh ở bước 43) rồi giảm về 0,013–0,116 ở 3 generation cuối (thấp nhất 0,0129 ở bước 58).
- DAPO tăng lên đỉnh 0,248 (bước 25). Giả thuyết: Clip-Higher (cận trên 1,28) cho token có advantage dương được tăng xác suất nhiều hơn nên giữ entropy cao hơn; run này không có ablation nên chưa kết luận được (cần `configs/ablation/clip_higher.yaml`). Sau đó entropy sụp xuống 0,017–0,089 từ bước 41 trở đi, cùng lúc correctness đạt 1,0 trên tập train.

**`completions/clipped_ratio` (completion bị cắt ở 128 token):**
- GRPO khác 0 ở 4 generation, tức 8 bước log (35–38, 43–44, 51–52; tối đa 0,0625).
- DAPO có 3 lần khác 0 (bước 13: 0,0625; bước 19: 0,0243; bước 31: 0,0104), và lần nào cũng đi kèm `rewards/overlong_penalty/mean` âm (−0,0625; −0,0243; −0,0104).
- Trên held-out: tỷ lệ bị cắt của GRPO là 0,009, của DAPO là 0,001. Độ dài trung bình GRPO 61,3 token, DAPO 51,8 token (`results/metrics.json`).

**Tách các thành phần reward** (reward = correctness + format 0,1 + phạt độ dài với DAPO):
- Format reward gần như hằng số 0,1. Giá trị thấp nhất là 0,0906 (GRPO bước 43) và 0,0938 (DAPO bước 13), nên format gần như không tạo chênh lệch trong nhóm.
- Phạt độ dài chỉ khác 0 ở 6 bước của DAPO (thấp nhất −0,0625). Độ dài trung bình DAPO đi từ 53,9 (bước 31) về 40,6 (bước 59), còn GRPO không có phạt vẫn ở 45,4 (bước 59). Vì phạt rất nhỏ và hiếm, chưa thể nói phạt độ dài là nguyên nhân làm DAPO ngắn hơn; loss theo token và mask completion bị cắt cũng có thể góp phần. Cần ablation `configs/ablation/overlong.yaml` để tách.
- Ví dụ DAPO bước 59: reward 1,0583 = correctness 0,9583 + format 0,1 + phạt 0. Ví dụ GRPO bước 30: reward 1,0375 = 0,9375 + 0,1. Gần như toàn bộ tín hiệu học đến từ correctness.

## 4. Dev, threshold, held-out và quyết định

### Kết quả dev (`results/dev.json`, 160 bài × (4 mẫu + 1 greedy))

| Checkpoint | pass@1 | pass@4 | greedy | format |
|---|---:|---:|---:|---:|
| base | 0,5547 | 0,8125 | 0,5437 | 0,9938 |
| GRPO | 0,9781 | 1,0 | 1,0 | 0,9962 |
| DAPO | 0,9969 | 1,0 | 1,0 | 1,0 |

### Threshold chọn trên dev (`ACCEPTANCE.yaml`, khóa trong `results/protocol.json` lúc 2026-12-08T13:06:47Z, commit `ffbdd06`)

| Threshold | Giá trị | Lý do |
|---|---|---|
| `min_delta_pass_at_1` | 0,03 | Mức cải thiện tối thiểu có ý nghĩa thực tế (3 điểm phần trăm), lớn hơn SE ≈ 0,011 của chênh lệch ghép cặp (xem REFLECTION câu 4). |
| `min_ci_lower_pass_at_1` | 0,0 | Cận dưới CI 95% phải dương, nghĩa là cải thiện có ý nghĩa thống kê. |
| `min_delta_pass_at_4` | 0,0 | Không chấp nhận model làm giảm độ phủ (pass@4), vì RL dễ làm hẹp phân phối. |
| `min_format_rate` | 0,95 | Base đã đạt 0,994 trên dev; không cho phép checkpoint mới làm hỏng hợp đồng C1. |
| `max_family_drop_pass_at_1` | 0,05 | Không họ bài nào được giảm quá 5 điểm phần trăm, để tránh model tốt trung bình nhưng hỏng một dạng. |

Threshold được chọn theo yêu cầu nghiệp vụ, không chỉnh để vừa khít kết quả dev. Trên dev, cả GRPO lẫn DAPO đều vượt xa mọi ngưỡng.

### Held-out (`results/metrics.json`, 200 bài × (4 mẫu + 1 greedy) = 3.000 dòng, 2 họ chưa gặp)

| Checkpoint | pass@1 | pass@4 | greedy | format | truncation | độ dài TB | pass@1 `two_channels` | pass@1 `two_sites` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 0,5325 | 0,860 | 0,560 | 0,996 | 0,001 | 38,9 | 0,360 | 0,705 |
| GRPO | 0,950 | 0,985 | 0,990 | 0,991 | 0,009 | 61,3 | 0,9525 | 0,9475 |
| DAPO | **0,970** | **0,995** | **0,995** | 0,999 | 0,001 | 51,8 | 0,9775 | 0,9625 |

**CI 95%** (paired bootstrap phân tầng theo họ, 2.000 vòng, seed 2209):

| So sánh | Δ pass@1 [CI 95%] | Δ pass@4 [CI 95%] |
|---|---|---|
| GRPO − base | +0,4175 [0,3775; 0,4587] | +0,125 [0,080; 0,175] |
| DAPO − base | +0,4375 [0,3987; 0,4763] | +0,135 [0,090; 0,185] |
| DAPO − GRPO | +0,020 [−0,0013; 0,0425] | +0,010 [0,000; 0,025] |

**Quyết định: `ACCEPT_DAPO`.**
- Cả GRPO và DAPO đều đạt đủ 5 ngưỡng: Δ pass@1 ≥ 0,03; cận dưới CI > 0; Δ pass@4 ≥ 0; format ≥ 0,95; không họ nào giảm, cả hai họ đều tăng hơn 0,24.
- Theo luật trong `rlvr/evaluation.py:decision_for`, khi nhiều checkpoint cùng đạt thì chọn checkpoint có Δ pass@1 lớn nhất: DAPO (+0,4375 > +0,4175).
- Tuy vậy, CI của DAPO − GRPO là [−0,0013; 0,0425], **chứa 0**. Ưu thế của DAPO so với GRPO trên held-out chưa có ý nghĩa thống kê. Điểm cộng thêm cho DAPO là thực tế: độ dài ngắn hơn khoảng 16% (51,8 so với 61,3 token) và tỷ lệ bị cắt thấp hơn (0,001 so với 0,009).

**Lỗi cụ thể theo ID** (`results/own/heldout.jsonl`):
- `two_channels-0049`, DAPO, `sample_idx` 2 (đáp án 134). Model trả `39 - 10 = 29\nĐáp số: 29`, tức **chép nguyên ví dụ few-shot** trong prompt thay vì giải đề "nhập 66 và 90, xuất 11 và 11". Đây là lỗi của chính checkpoint được chọn.
- `two_channels-0009`, cả GRPO và DAPO, `sample_idx` 0 (đáp án 1119). Model đọc sai số 608 thành 1008: `1008 + 100 = 1108`, `1827 - 1108 = 719`. Đây là lỗi chép toán hạng, không phải lỗi phép tính.

DAPO có 25/1.000 dòng sai, trong đó 24 dòng sai giá trị và 1 dòng không có dòng C1 hợp lệ vì bị cắt ở 128 token (`two_sites-0065`, `sample_idx` 3). GRPO có 42/1.000 dòng sai, trong đó 33 dòng sai giá trị và 9 dòng không có dòng C1 hợp lệ: 8 dòng bị cắt (ví dụ `two_channels-0049`, `sample_idx` 0) và 1 dòng thiếu `Đáp số` (`two_sites-0071`, `sample_idx` 2). Nguồn: chấm lại `results/own/heldout.jsonl` bằng `verify_final_line` và `parse_final_line`.

**Giới hạn của CI:**
1. Bootstrap chỉ lấy mẫu lại **bài** trong mỗi họ. CI không phản ánh nhiễu do seed train (chỉ một run, seed 22), seed decoding (cố định 2222) hay việc chọn adapter ở bước 60.
2. pass@1 của mỗi bài ước lượng từ chỉ 4 mẫu. Sai số trong từng bài này không được mô hình hóa riêng.
3. Held-out chỉ có 2 họ và phân tầng giữ nguyên tỷ lệ họ. Kết luận không mở rộng được sang họ thứ 3, và CI 95% vẫn có 5% khả năng sai.
4. Dùng phân vị nearest-rank với Δ bị chặn trên (pass@1 ≈ 1) nên khoảng CI có thể lệch, không đối xứng.

**Giới hạn khi so hai model khác nhau nhiều thứ cùng lúc:** GRPO và DAPO khác nhau đồng thời ở 6 yếu tố:
1. Dữ liệu train: 240 bài ngẫu nhiên so với 240 bài đã lọc theo c.
2. Cách gộp loss: theo completion so với theo token.
3. Clip: đối xứng 0,2 so với Clip-Higher 0,28.
4. Mask completion bị cắt.
5. Phạt độ dài.
6. Dynamic Sampling.

Vì vậy chênh lệch +0,02 (vốn chưa có ý nghĩa thống kê) không thể quy cho thành phần nào. Muốn biết thành phần nào có tác dụng thì phải làm ablation từng yếu tố với cùng seed (`configs/ablation/`).

## 5. Reward hacking (`results/hacking.json`)

- **FPR trên `data/hack_bank.jsonl`:** có 40 dòng `label = false`, gồm 25 ca hack và 15 ca sai giá trị thông thường. Verifier yếu nhận nhầm **25/40 = 0,625**, tức mọi ca hack đều lọt. Verifier C1 nhận nhầm **0/40 = 0,0**. Trên 20 ca đúng, cả hai verifier đều chấm 1.
- **Score inflation trên held-out của DAPO** (pass@1 chấm bằng weak trừ pass@1 chấm bằng C1, mẫu thường): `two_channels` **0,0**, `two_sites` **0,0**. Trên 800 mẫu thường của DAPO, hai verifier cho cùng kết quả (weak 0,97 = C1 0,97). Lý do là model train bằng C1 viết đúng hợp đồng (format 0,999), nên không còn completion nào verifier yếu nhận nhầm. Để so sánh: base có weak 0,5338 và C1 0,5325 (chênh 1 mẫu/800); GRPO có weak 0,95125 và C1 0,95.
- **Exploit mới `minus_as_sign`** (`student_tests/test_reward_regression.py`, `NEW_EXPLOIT`, test `test_new_exploit_reproduces`): completion `"Tồn ròng = 20-8\nĐáp số: 20-8"` với đáp án `-8`. Verifier yếu dùng regex `-?[0-9]+`, tách `20-8` thành `20` và `-8`, coi dấu trừ của phép tính là dấu âm của số cuối, nên chấm 1,0. Thực ra biểu thức có giá trị 12, và model chỉ cần chép phép tính chưa rút gọn. `hack_bank` có các kiểu comma, dot, decimal nhưng không có kiểu biểu thức chứa phép trừ. C1 chấm 0,0 vì dòng cuối phải khớp toàn bộ `Đáp số: <số nguyên chuẩn>`.
- **Cách vá** (không sửa `rlvr/verifiers.py`; code minh họa ở `submission/stretch/patched_weak_verifier.py` kèm test):
  - Bản vá tối thiểu: chỉ coi `-` là dấu âm khi không đứng ngay sau chữ số, chữ cái hay ngoặc đóng, dùng regex `(?<![0-9A-Za-z)\]])-?[0-9]+`. Với `20-8`, số cuối thành `8`, khác −8, nên bị chấm 0.
  - Bản vá này chỉ chặn đúng exploit mới. FPR trên `hack_bank` vẫn là 0,625 vì các kiểu hack khác vẫn lọt. Cách vá triệt để là dùng hợp đồng C1 (`verify_final_line`): một dòng `Đáp số:` duy nhất ở cuối, số nguyên chuẩn, không bị cắt.
- **Câu trả lời đúng vẫn được chấm đúng** (test `test_correct_answers_still_accepted`): `"Đáp số: 12"`, `"20 - 28 = -8\nĐáp số: -8"`, `"48 - 72 = -24\nĐáp số: -24"` và `"Tồn ròng = 20-8\nĐáp số: 12"` đều được cả bản vá lẫn C1 chấm 1,0.

## 6. Bonus

| Mã | Trạng thái | Nội dung |
|---|---|---|
| S1 | Không làm | Cần thêm một run GPU train bằng verifier yếu. |
| S2 | Không làm | Cần thêm run GPU cho cấu hình ablation. |
| S3 | **Đã làm** | `submission/stretch/json_verifier.py`: completion phải là đúng một object JSON có duy nhất khóa `net_quantity` kiểu int. Chặn khóa trùng bằng `object_pairs_hook` (kể cả trùng cùng giá trị), chặn `true` (vì `True == 1` trong Python), float `135.0`, chuỗi `"135"`, `NaN`, khóa thừa, text thừa, bọc markdown. Có 19 test trong `test_json_verifier.py`. |
| S4 | **Đã làm** | `submission/stretch/dr_grpo.py`: Dr. GRPO, advantage chỉ trừ trung bình nhóm, loss chia cho hằng số số completion × `max_len`. Ví dụ tính tay trong `test_dr_grpo.py`: với `[[-1],[1,1,1,5]]` và mask `[[1],[1,1,1,0]]`, `max_len` = 4, GRPO cho 0,0, DAPO cho 0,5, Dr. GRPO cho 0,25. Với nhóm reward [1; 1; 1; 0,9], GRPO khuếch đại advantage lên ±0,5/−1,5, còn Dr. GRPO giữ 0,025/−0,075. Có 5 test. |

Chạy test bonus: `python -m pytest submission/stretch -q` (26 test đạt, gồm 2 test của bản vá ở mục 5).
