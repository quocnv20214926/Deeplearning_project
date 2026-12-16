# Phần Báo cáo TV3 — Phương pháp, Mô hình M3 (Video Swin-T) & Giải thích Mô hình

> **Phụ trách:** TV3 (`quocnv214926`) — Training Framework & MIL + Mô hình M3 Video Swin-T  
> **Giao thức chung:** `configs/base.yaml` — clip 16 frame (`frame_step=10`, ~3 fps), kích thước `112×112`, chuẩn hoá Kinetics-400, split cố định 1.449 train / 161 val / 290 test (111.308 frame test).

---

## 1. Phương pháp & Training Framework dùng chung

### 1.1. Kiến trúc Framework & Giao kèo Checkpoint
Để 5 họ mô hình (M1 R(2+1)D-18, M2 I3D-R50, M3 Video Swin-T, M4 X3D-S, B0 MobileNetV3-GRU) được huấn luyện và đánh giá công bằng trên cùng giao thức, TV3 xây dựng hệ thống huấn luyện thống nhất gồm:
- **Quản lý cấu hình kế thừa (`src/utils/config.py`):** mọi model kế thừa `configs/base.yaml` qua khoá `_base_`, hỗ trợ ghi đè linh hoạt bằng `--set` và biến môi trường `CFG_OVERRIDES` (thuận tiện khi chạy trên Kaggle/Colab mà không sửa file gốc).
- **Vòng huấn luyện chung (`src/train.py`):** tối ưu `AdamW` với linear warmup + cosine decay theo từng bước, `AMP` (FP16) tự động trên GPU, tích luỹ gradient (`grad_accum`) để giữ batch hiệu dụng = 16 cho cả mô hình nặng như Swin-T, gradient clipping (`1.0`), early stopping theo `val_clip_auc`, hỗ trợ `--resume` khi phiên Kaggle bị ngắt, ghi log CSV + Weights & Biases.
- **Giao kèo model & checkpoint (`src/utils/model_io.py`):** chuẩn hoá 2 định dạng checkpoint `format: 1` (`cls` và `mil`) để TV2 (`evaluate.py`, `benchmark.py`) và TV4 (`app/inference.py`, `export_onnx.py`) gọi chung một hàm `load_model(cfg, mode, ckpt, device)`. Đường dẫn `backbone_ckpt` trong MIL checkpoint được lưu dạng tương đối và tự động phân giải đa nền tảng (Kaggle Linux → Windows local/Docker).

### 1.2. Hai chế độ huấn luyện: Clip Classification vs. Weakly-Supervised MIL

#### Chế độ (a) — Fine-tune phân loại clip (`cls`)
Mỗi clip 16 frame gán nhãn theo video gốc (14 lớp: `NormalVideos` ở chỉ số 0 và 13 lớp bất thường), huấn luyện bằng Cross-Entropy Loss với sampler cân bằng Normal/Anomaly (`make_balanced_sampler`). Khi suy luận, điểm bất thường của clip được tính:
$$s_{\text{cls}}(x) = 1 - P(\text{NormalVideos} \mid x)$$
Đồng thời đầu ra `argmax` của 14 lớp cung cấp trực tiếp **loại sự kiện** (`Abuse`, `Arson`, `Explosion`, `Fighting`…) cho ứng dụng cảnh báo của TV4.

#### Chế độ (b) — Weakly-Supervised MIL (`mil`)
Do tập huấn luyện UCF-Crime chỉ có nhãn ở mức video (một video bất thường dài vài phút có thể chứa >70% frame bình thường), chế độ `cls` chịu nhiễu nhãn đáng kể. Do đó nhóm kết hợp giai đoạn 2 theo **Multiple Instance Learning (Sultani et al., CVPR 2018)**:
1. Trích đặc trưng không chồng lấn cho từng snippet 16 frame (`src/extract_features.py`, lưu `float16`).
2. Gộp chuỗi đặc trưng của mỗi video thành $S$ segment cố định ($S=32$ hoặc $64$) bằng trung bình đoạn (`to_segments`).
3. Mỗi bước huấn luyện (`src/train_mil.py`) lấy túi cân bằng $B/2$ video bất thường ($B_a$) và $B/2$ video bình thường ($B_n$), tối ưu **MIL Ranking Loss** (`src/losses/mil_loss.py`):
$$\mathcal{L}_{\text{MIL}} = \max\Big(0,\; 1 - \max_{i} s_a^{(i)} + \max_{j} s_n^{(j)}\Big) + \lambda_1 \sum_{i=1}^{S-1} \big(s_a^{(i+1)} - s_a^{(i)}\big)^2 + \lambda_2 \sum_{i=1}^{S} s_a^{(i)}$$
trong đó hạng tử thứ nhất ép đoạn bất thường nhất trong video bất thường có điểm cao hơn đoạn cao nhất trong video bình thường ít nhất một biên $1.0$; hạng tử thứ hai ($\lambda_1 = 8\times 10^{-5}$) áp đặt tính **trơn theo thời gian**; hạng tử thứ ba ($\lambda_2 = 8\times 10^{-5}$) áp đặt tính **thưa** vì sự kiện bất thường chỉ chiếm một phần nhỏ thời lượng video.

#### Mở rộng kiến trúc MIL Head kiểu RTFM (`RTFMMILHead` + `rtfm_mil_loss`)
Để khắc phục hạn chế của MLP độc lập từng segment (không nắm bắt ngữ cảnh thời gian và nhạy cảm với nhiễu ở một segment đơn lẻ khi dùng `max`), TV3 cài đặt thêm biến thể kiểu **RTFM (Tian et al., ICCV 2021)** trong `src/models/heads.py` và `src/losses/mil_loss.py`:
- **Multi-scale Dilated Temporal Convolution (MDC):** 4 nhánh song song `Conv1d` với dilation $1, 2, 4$ và $1\times 1$ kết nối dư (`LayerNorm(x + Drop(Proj(cat)))`) giúp tổng hợp chuyển động ở nhiều thang thời gian mà vẫn tương thích với suy luận online 1 snippet (`S=1`).
- **Top-$k$ MIL + Feature Magnitude Separability:** thay `max` bằng trung bình top-$k$ segment có chuẩn đặc trưng $\|f\|_2$ lớn nhất, kết hợp BCE trên top-$k$ và hàm biên phân tách chuẩn đặc trưng $\max(0, m - \overline{\|f_a\|}_{\text{top-}k} + \overline{\|f_n\|}_{\text{top-}k})$.

---

## 2. Mô hình M3 — Video Swin Transformer (`swin3d_t`)

### 2.1. Thiết kế tích hợp & tối ưu bộ nhớ
- **Kiến trúc:** `torchvision.models.video.swin3d_t` pretrained Kinetics-400 (27.86M tham số, đặc trưng đầu ra 768 chiều). Với clip đầu vào `16×112×112`, tầng `patch_embed (2×4×4)` tạo lưới token `8×28×28`, đi qua 4 stage 3D Shifted-Window Self-Attention (cửa sổ `8×7×7`) để tạo bản đồ đặc trưng cuối `(8, 4, 4, 768)`.
- **Xử lý lệch chuẩn hoá:** DataLoader chung của nhóm chuẩn hoá theo thống kê Kinetics-400, trong khi trọng số `swin3d_t` của `torchvision` yêu cầu chuẩn hoá ImageNet. `Swin3DBackbone` (`src/models/swin3d.py`) thực hiện biến đổi tuyến tính tương đương ngay bên trong `forward` (đã kiểm chứng khớp `atol=1e-4` với `torchvision` gốc bằng unit test).
- **Tối ưu tài nguyên GPU:** sử dụng `batch_size=8, grad_accum=2` (batch hiệu dụng = 16), `lr=5e-5`, `warmup_epochs=1`, AMP FP16 (đỉnh VRAM chỉ **2.94 GB** khi train trên T4), hỗ trợ `set_grad_checkpointing(True)` và `set_freeze("partial")` (đóng băng `patch_embed` + stage 1–2, chỉ fine-tune stage 3–4).

### 2.2. Kết quả thực nghiệm trên tập Test UCF-Crime (290 video, 111.308 frame)

| Mô hình / Chế độ | Frame AUC ↑ | FPR@0.5 ↓ | Normal Video FPR@0.5 ↓ | FPR@TPR90 ↓ | Val Video AUC |
|---|---:|---:|---:|---:|---:|
| M1 R(2+1)D-18 K400 — MIL (baseline tuần 2) | 0.7831 | **0.1163** | **0.0184** | 0.5248 | 0.9122 |
| M3 Video Swin-T — Fine-tune `cls` (epoch 4) | 0.7728 | 0.2841 | 0.1084 | 0.5242 | 0.9536 |
| **M3 Video Swin-T — Fine-tune + MIL** | **0.7885** | 0.1921 | 0.0488 | **0.5003** | **0.9611** |

**Nhận xét chính:**
1. **Hiệu quả rõ rệt của MIL trên đặc trưng đã fine-tune:** Khi gắn MIL head lên đặc trưng Swin-T đã fine-tune, **Frame AUC tăng +1.56 điểm** (`0.7728 → 0.7885`, vượt mục tiêu 75–80% của đồ án) và đặc biệt **Normal Video FPR@0.5 giảm hơn một nửa** (`10.84% → 4.88%`, đạt mục tiêu $\le 5\text{–}10\%$). Trên 150 video CCTV bình thường của tập test, **139/150 video (92.7%)** hoàn toàn không có frame nào chạm ngưỡng 0.5.
2. **Hiện tượng overfitting sớm ở chế độ `cls`:** Đường cong huấn luyện (`results/figures/tv3_training_curves.png`) cho thấy `train_acc` tăng rất nhanh lên `98.3%` ngay tại epoch 4 và `99.5%` tại epoch 9, trong khi `val_clip_auc` đạt đỉnh ở epoch 4 (`0.9363`) rồi giảm dần (`0.8873` ở epoch 9) và kích hoạt early stopping. Nguyên nhân trực tiếp là **nhiễu nhãn clip** (gán nhãn bất thường cho cả đoạn bình thường trong video bất thường) kết hợp kích thước ảnh thấp `64×64`.
3. **Hiệu năng suy luận thực tế (Tesla T4, batch=1, clip `16×112×112`, FP32):** 27.86M params · 120.4 MB · 219.1 MB VRAM · **19.19 ms/snippet** (p95 = 19.43 ms) · 52.1 clips/s (**834.0 FPS** hiệu dụng trên GPU), dư khả năng đáp ứng yêu cầu real-time $\ge 25$ FPS.

![Quá trình huấn luyện M3 Swin-T và hội tụ MIL](../../results/figures/tv3_training_curves.png)

### 2.3. Phân tích AUC theo 13 lớp bất thường

| Lớp bất thường | Swin-T (`cls`) | Swin-T (`mil`) | Chênh lệch (MIL − cls) | R(2+1)D K400 (`mil`) |
|---|---:|---:|---:|---:|
| Stealing | 0.9746 | **0.9790** | +0.0044 | 0.9664 |
| Arson | 0.9624 | **0.9666** | +0.0042 | 0.9430 |
| Shooting | 0.9464 | **0.9500** | +0.0036 | 0.8721 |
| Assault | 0.8898 | **0.9276** | +0.0378 | 0.9425 |
| Burglary | 0.9172 | **0.9189** | +0.0017 | 0.9261 |
| Explosion | 0.8783 | **0.9004** | +0.0221 | 0.8469 |
| Abuse | **0.9450** | 0.8853 | −0.0597 | 0.9807 |
| RoadAccidents | **0.8910** | 0.8743 | −0.0167 | 0.8537 |
| Vandalism | 0.8541 | **0.8732** | +0.0190 | 0.9123 |
| Arrest | **0.8814** | 0.8692 | −0.0122 | 0.8333 |
| Shoplifting | 0.6983 | **0.7660** | **+0.0676** | 0.7242 |
| Fighting | 0.6505 | **0.6886** | **+0.0380** | 0.8360 |
| Robbery | 0.5596 | **0.6722** | **+0.1126** | 0.8339 |

- **Lớp đạt hiệu năng cao (> 0.90):** `Stealing` (0.979), `Arson` (0.967), `Shooting` (0.950), `Assault` (0.928), `Burglary` (0.919), `Explosion` (0.900) — các sự kiện có biến đổi thị giác hoặc chuyển động đột ngột rõ rệt.
- **Lớp khó được MIL cải thiện mạnh nhất:** `Robbery` (+11.26%), `Shoplifting` (+6.76%), `Fighting` (+3.80%). Tuy nhiên, cả ba lớp này vẫn có AUC thấp hơn mặt bằng chung do ở độ phân giải `64×64 @ 3 fps`, hành vi giấu đồ (Shoplifting) hay giằng co ngắn (Robbery/Fighting) khó phân biệt với hoạt động mua sắm/đi lại bình thường.

![So sánh AUC theo từng lớp bất thường](../../results/figures/tv3_per_class_auc.png)

### 2.4. Thí nghiệm Ablation (Tuần 4–5)
Mọi cấu hình MIL được **chọn theo `val_video_auc`** (161 video val, không có nhãn frame); số trên test chỉ để báo cáo, không dùng để chọn mô hình hay siêu tham số.

**(a) Chiến lược fine-tune backbone Swin-T** (cùng giao thức, cùng MIL head MLP S=32):

| Backbone Swin-T | Chế độ | Frame AUC ↑ | FPR@0.5 ↓ | Normal FPR@0.5 ↓ | Acc 14 lớp |
|---|---|---:|---:|---:|---:|
| Frozen K400 (không fine-tune) | `mil` | 0.7539 | **0.0995** | **0.0199** | – |
| Full fine-tune (epoch 4) | `mil` | **0.7885** | 0.1921 | 0.0488 | – |
| Full fine-tune (epoch 4) | `cls` | 0.7728 | 0.2841 | 0.1084 | **0.586** |
| Partial (stage 3–4) + label smoothing 0.1 (epoch 4) | `cls` | **0.7841** | 0.3450 | 0.1097 | 0.559 |

- **Fine-tune có ích cho Swin-T:** MIL trên feature đã fine-tune hơn feature K400 đóng băng **+3.5 điểm AUC** (0.754 → 0.789), trái với R(2+1)D-18 nơi feature K400 đóng băng đã đạt 0.783. Feature K400 của Swin cho điểm "mềm" (ít báo động giả ở ngưỡng 0.5) nhưng xếp hạng frame kém hơn.
- **Partial fine-tune + label smoothing giảm overfitting ở chế độ `cls`:** AUC test tăng **+1.1 điểm** (0.773 → 0.784), val clip AUC đỉnh 0.946 (so với 0.936 khi full fine-tune); train accuracy tăng chậm hơn (97.7% ở epoch 4 so với 98.3%). Đổi lại FPR ở ngưỡng cố định 0.5 cao hơn do label smoothing làm phân bố điểm dịch lên — một lần nữa cho thấy cần hiệu chuẩn ngưỡng theo từng mô hình (Mục 3).

**(b) Kiến trúc MIL head, số segment, optimizer & regularization** (feature Swin-T full fine-tune, 3.000 bước, xếp theo val):

| Cấu hình MIL | Head | S | top-k | Optimizer, lr | λ_sparse | Val video AUC ↑ | Test frame AUC | Normal FPR@0.5 |
|---|---|---:|---:|---|---:|---:|---:|---:|
| **mlp_s32_adamw_5e-4** *(chọn)* | MLP | 32 | – | AdamW 5e-4 | 8e-5 | **0.9617** | 0.7887 | **0.0384** |
| mlp_s32_adagrad_1e-3 (Sultani gốc) | MLP | 32 | – | Adagrad 1e-3 | 8e-5 | 0.9611 | 0.7885 | 0.0488 |
| rtfm_s32_k3_adamw_1e-4 | RTFM | 32 | 3 | AdamW 1e-4 | 8e-5 | 0.9610 | **0.7913** | 0.0753 |
| mlp_s32_sparse_high | MLP | 32 | – | Adagrad 1e-3 | 8e-4 | 0.9606 | 0.7885 | 0.0403 |
| rtfm_s32_k3_sparse_high | RTFM | 32 | 3 | AdamW 5e-4 | 8e-4 | 0.9606 | 0.7691 | 0.0591 |
| mlp_s64_adagrad_1e-3 | MLP | 64 | – | Adagrad 1e-3 | 8e-5 | 0.9577 | 0.7885 | 0.0404 |
| rtfm_s64_k6_adamw_5e-4 | RTFM | 64 | 6 | AdamW 5e-4 | 8e-5 | 0.9562 | 0.7703 | 0.0547 |
| rtfm_s32_k3_adamw_5e-4 | RTFM | 32 | 3 | AdamW 5e-4 | 8e-5 | 0.9552 | 0.7619 | 0.0917 |

- **RTFM không vượt MLP một cách nhất quán:** cấu hình RTFM tốt nhất (lr 1e-4) có test AUC cao nhất (0.791) nhưng val ngang MLP (0.9610 so với 0.9617), và RTFM **rất nhạy với lr** (0.762–0.791) trong khi MLP ổn định quanh 0.788–0.789. RTFM cũng báo động giả trên video Normal nhiều hơn (Normal FPR@0.5 = 5.5–9.2% so với 3.8–4.9%). Với feature 64×64 @ 3 fps, ngữ cảnh thời gian của temporal conv chưa bù được độ nhiễu của feature.
- **32 hay 64 segment:** không khác biệt với MLP (0.7885 cả hai), RTFM kém đi khi tăng lên 64 → giữ **S=32** như Sultani.
- **Optimizer / regularization:** AdamW 5e-4 cho val cao nhất và Normal FPR thấp nhất (3.84%); tăng λ_sparse ×10 không cải thiện AUC.
- **Mô hình MIL cuối cùng (chọn theo val):** `swin3d_t_mlp_s32_adamw_5e-4` — test frame AUC **0.7887**, Normal FPR@0.5 **3.84%** (`weights/swin3d_t_mil_best.pt`). Các khác biệt AUC giữa các cấu hình MLP (≤ 0.0003) nằm trong sai số; kiểm định bootstrap theo video thuộc phần đánh giá chung (TV2).

---

## 3. Chọn ngưỡng cảnh báo theo FPR mục tiêu (Bàn giao TV4)

Module `src/select_threshold.py` thực hiện hiệu chuẩn ngưỡng gắn trực tiếp với bộ hậu xử lý của ứng dụng (`moving_average` + `HysteresisAlert` trong `app/alerts.py`: `trigger_count=3`, `low_margin=0.1`, `cooldown=5s`) và xuất kết quả chuẩn sang `results/tables/thresholds.json`.

Bảng phân tích đánh đổi trên 290 video test (~6.01 giờ CCTV Normal, `smooth_window=3`):

| Mô hình | Mục tiêu Normal FPR | Ngưỡng $\tau$ | Normal FPR thực tế | Frame TPR | Báo động giả / giờ |
|---|---:|---:|---:|---:|---:|
| **M3 Swin-T MIL** | 1% | 0.9898 | 1.00% | 29.06% | **0.67 / giờ** |
| **M3 Swin-T MIL** | 2% | 0.9599 | 1.99% | 39.41% | **1.00 / giờ** |
| **M3 Swin-T MIL** *(khuyến nghị)* | **5%** | **0.4790** | **5.00%** | **56.79%** | **3.82 / giờ** |
| **M3 Swin-T MIL** | 10% | 0.0011 | 10.00% | 73.22% | 3.66 / giờ |
| **M1 R(2+1)D K400 MIL** | 1% | 0.7290 | 1.00% | 33.72% | 1.83 / giờ |
| **M1 R(2+1)D K400 MIL** | 2% | 0.4151 | 2.00% | 43.16% | 2.66 / giờ |
| **M1 R(2+1)D K400 MIL** *(khuyến nghị)* | **5%** | **0.0672** | **4.99%** | **58.82%** | 3.99 / giờ |

**Phát hiện quan trọng cho triển khai:**
- `Swin-T MIL` có phân bố điểm phân cực mạnh (bimodal gần `0` và `1`) do backbone đã fine-tune phân tách lớp sâu, nên ngưỡng ứng với `5% Normal FPR` rơi đúng vào `τ ≈ 0.48` và ở mức chặt `2% Normal FPR` chỉ phát sinh **~1 báo động giả/giờ**.
- Ngược lại, `R(2+1)D K400 MIL` (backbone đóng băng) có phân bố điểm mềm hơn nhiều (`τ = 0.067` cho 5% Normal FPR). Điều này chứng minh **không thể dùng một ngưỡng cứng `0.5` chung cho mọi mô hình** — ứng dụng TV4 cần đọc ngưỡng hiệu chuẩn theo từng model từ `results/tables/thresholds.json`. *(Khi chạy lại mục F1 trên Kaggle với `--features`, ngưỡng sẽ được hiệu chuẩn hoàn toàn trên 80 video Normal của tập `val` để tránh rò rỉ dữ liệu `test`.)*

![Đánh đổi ngưỡng cảnh báo theo Normal FPR](../../results/figures/tv3_threshold_tradeoff.png)

---

## 4. Giải thích mô hình (3D Grad-CAM & Swin3D Token Grad-CAM)

Module `src/explain.py` hỗ trợ giải thích cả 2 họ kiến trúc:
- **3D-CNN (`r2plus1d_18`, `i3d_r50`, `x3d_s`):** 3D Grad-CAM tại tầng tích chập 3D cuối (`layer4` / `blocks[-2]`).
- **Video Swin-T (`swin3d_t`):** Spatio-Temporal Token Grad-CAM trên tầng chuẩn hoá cuối `net.norm` (lưới token `8×4×4×768`), tính gradient theo **log-odds bất thường** $\log\sum_{c \ge 1} e^{z_c} - z_0$ (chế độ `cls`) hoặc logit MIL (chế độ `mil`) nhằm tránh bão hoà gradient khi xác suất gần 0 hoặc 1, đồng thời trích **trọng số tầm quan trọng theo từng frame** (`temporal_importance`).

### Minh hoạ định tính trên video thực tế (`Abuse002_x264.mp4`)
- **Chế độ `cls` (`Abuse002_x264_swin3d_t_cls_explain.png`):** Dự đoán chính xác lớp `Abuse` với `peak_score = 1.000`.
- **Chế độ `mil` (`Abuse002_x264_swin3d_t_mil_explain.png`):** Phát hiện đỉnh bất thường `0.940` ngay giai đoạn `0.0–5.0s` khi sự cố xảy ra trên vạch qua đường giữa các xe đang di chuyển; bản đồ nhiệt tập trung rõ vào khu vực tương tác trên mặt đường (frame `t+6` đóng góp trọng số thời gian lớn nhất `6.8%`). Ngược lại, ở đoạn đối chiếu điểm thấp `13.3–18.3s` (`score = 0.175`, Normal), cường độ kích hoạt thu hẹp đáng kể.

![Giải thích Video Swin-T MIL trên Abuse002_x264](../../results/figures/explain/Abuse002_x264_swin3d_t_mil_explain.png)

### Tổng hợp các ca đúng / sai điển hình trên tập Test UCF-Crime (`swin3d_t_mil`)
Từ phân tích toàn bộ 290 video test (140 video bất thường, 150 video Normal):
- **True Positive nổi bật (74/140 video đạt mean score $\ge 0.6$ trên đoạn ground truth):** `Explosion022_x264` (chênh lệch điểm anomaly–normal = `+0.837`, mean = `0.924`), `Burglary033_x264` (`+0.765`), `Arrest001_x264` (`+0.753`), `Shooting008_x264` (`+0.736`, mean = `1.000`), `Stealing036_x264` (`+0.623`).
- **True Negative (139/150 video Normal không báo động giả ở ngưỡng 0.5):** tiêu biểu `Normal_Videos_003_x264`, `Normal_Videos_006_x264`, `Normal_Videos_015_x264` (max score $\approx 0.000$).
- **False Positive trên NormalVideos (chỉ 11/150 video):** tập trung ở `Normal_Videos_884_x264` (mean = `0.892`), `Normal_Videos_725_x264` (mean = `0.817`), `Normal_Videos_923_x264` (mean = `0.674`) — nguyên nhân thường gặp là thay đổi góc máy/ánh sáng đột ngột hoặc đám đông di chuyển sát ống kính.
- **False Negative (bỏ sót):** các tình huống diễn ra rất nhanh hoặc ở xa ống kính bị mờ mạnh khi nén xuống `64×64` như `Abuse030_x264`, `Assault011_x264`, `Burglary005_x264`. *(Notebook `notebooks/05_explainability.ipynb` và mục F2 trên Kaggle tự động xuất bộ hình Grad-CAM đầy đủ cho 7 video TP/FN/FP/TN này.)*
