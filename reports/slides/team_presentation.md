---
marp: true
theme: default
paginate: true
---

# Hệ thống Cảnh báo Bạo lực & Bất thường từ Camera Giám sát
### Đồ án Deep Learning — Track 1 (Application), Đề tài 7

- **Dataset:** UCF-Crime (1.900 video CCTV, 13 lớp bất thường + Normal) · Cross-dataset: RWF-2000
- **Mô hình:** R(2+1)D-18 · I3D-R50 · Video Swin-T · X3D-S · MobileNetV3-GRU
- **Nhóm thực hiện:** TV1 · TV2 · TV3 (`quocnv214926`) · TV4

---

## 1. Đặt bài toán & Mục tiêu sản phẩm *(Cả nhóm / TV1)*

- **Vấn đề thực tế:** Nhân viên an ninh theo dõi nhiều camera đồng thời dễ bỏ sót sự cố bạo lực, cháy nổ, trộm cắp.
- **Mục tiêu hệ thống end-to-end:**
  1. Nhận video upload / webcam / RTSP camera.
  2. Chấm điểm bất thường theo thời gian thực (snippet 16 frame ~1–2 giây) + phân loại loại sự kiện.
  3. Hậu xử lý (moving average + hysteresis) → cảnh báo, lưu ảnh/clip & nhật ký SQLite.
- **Tiêu chí đánh giá:** Frame-level ROC-AUC ($\ge 75\text{–}80\%$), Normal Video FPR ($\le 5\text{–}10\%$), FPS real-time ($\ge 25$ FPS), latency (ms), VRAM/RAM.

---

## 2. Dữ liệu UCF-Crime & Tiền xử lý *(TV1 — Placeholder ghép)*

- **Bản Kaggle (`odins0n/ucf-crime-dataset`):** 1.377.653 ảnh PNG `64×64`, lấy mẫu 1/10 frame (~3 fps), 127.6 giờ CCTV.
- **Split cố định theo video:** 1.449 Train · 161 Val · 290 Test (111.308 frame test, 7.68% frame bất thường).
- **Lệch miền triển khai:** App thu nhỏ frame video thật về `64×64` trước khi resize lên `112×112` để khớp tuyệt đối lúc train.
- *(TV1 chèn hình EDA: `results/figures/eda/class_distribution.png`, `sample_frames.png`)*

---

## 3. Phương pháp & Training Framework dùng chung *(TV3)*

- **Giao thức thống nhất (`configs/base.yaml`, `src/train.py`, `src/utils/model_io.py`):**
  - Mọi backbone dùng chung split, transform Kinetics, AdamW + warmup + cosine, AMP FP16, grad accumulation, early stopping, checkpoint `format: 1`.
- **So sánh 2 chế độ huấn luyện trên cùng backbone:**
  1. **Clip Classification (`cls`):** Fine-tune 14 lớp → $s = 1 - P(\text{Normal})$, đồng thời cho biết **loại sự kiện** cho app.
  2. **Weakly-Supervised MIL (`mil`):** Trích đặc trưng snippet → gộp $S$ segment → tối ưu **MIL Ranking Loss** (Sultani 2018):
     $$\mathcal{L}_{\text{MIL}} = \max(0, 1 - \max s_a + \max s_n) + \lambda_1 \text{Smooth}(s_a) + \lambda_2 \text{Sparse}(s_a)$$
  3. **Mở rộng RTFM (`RTFMMILHead`):** Multi-scale Dilated Temporal Conv ($d=1,2,4$) + Top-$k$ + Feature Magnitude Separability.

---

## 4. Mô hình M3: Video Swin-T (`swin3d_t`) *(TV3)*

- **Kiến trúc:** 3D Shifted-Window Self-Attention pretrained Kinetics-400 (27.86M params, 768-d), tự động quy đổi chuẩn hoá Kinetics ↔ ImageNet bên trong `Swin3DBackbone`.
- **Tối ưu tài nguyên:** `batch_size=8 × grad_accum=2`, `lr=5e-5`, AMP FP16 → chỉ tốn **2.94 GB VRAM** khi train trên T4.
- **Tốc độ suy luận (Tesla T4, FP32, batch=1):** **19.19 ms/snippet** (p95 = 19.43 ms) · **834 FPS** · 219 MB VRAM.

![Quá trình huấn luyện Swin-T & MIL](../../results/figures/tv3_training_curves.png)

---

## 5. Kết quả M3 Video Swin-T: Fine-tune `cls` vs. `MIL` *(TV3)*

| Mô hình / Chế độ | Frame AUC ↑ | FPR@0.5 ↓ | Normal FPR@0.5 ↓ | FPR@TPR90 ↓ |
|---|---:|---:|---:|---:|
| M1 R(2+1)D-18 K400 (MIL baseline) | 0.7831 | **0.1163** | **0.0184** | 0.5248 |
| M3 Video Swin-T (`cls`, epoch 4) | 0.7728 | 0.2841 | 0.1084 | 0.5242 |
| **M3 Video Swin-T (`mil`)** | **0.7885** | 0.1921 | 0.0488 | **0.5003** |

- **MIL trên feature đã fine-tune:** tăng **+1.56% AUC**, giảm hơn **2× Normal FPR** (`10.84% → 4.88%`), **139/150 (92.7%)** video CCTV bình thường không báo động giả.
- Cải thiện mạnh nhất ở các lớp khó: `Robbery` (+11.3%), `Shoplifting` (+6.8%), `Fighting` (+3.8%).

![AUC 13 lớp bất thường](../../results/figures/tv3_per_class_auc.png)

---

## 5b. Ablation Swin-T & MIL head *(TV3)*

| Thí nghiệm | Biến thể | Frame AUC |
|---|---|---:|
| Fine-tune backbone (MIL) | Frozen K400 → **Full fine-tune** | 0.754 → **0.789** |
| Chống overfit (`cls`) | Full → **Partial stage 3–4 + label smoothing 0.1** | 0.773 → **0.784** |
| MIL head (chọn theo val) | **MLP S=32 AdamW** / RTFM S=32 / RTFM S=64 | **0.789** / 0.762–0.791 / 0.770 |

- Chọn cấu hình **chỉ theo val** → MLP S=32 AdamW 5e-4: AUC 0.789, **Normal FPR@0.5 = 3.8%**.
- RTFM (temporal conv + top-k) nhạy lr, không vượt MLP nhất quán trên feature 64×64 @ 3 fps; 64 segment không giúp.

---

## 6. Chọn ngưỡng cảnh báo theo FPR & Bàn giao TV4 *(TV3)*

- Hiệu chuẩn ngưỡng (`src/select_threshold.py`) đồng bộ **Moving Average (`sw=3`) + Hysteresis (`trigger=3`)** của `app/alerts.py`:
  - **Swin-T MIL:** `τ = 0.479` → Normal FPR = **5.0%**, Frame TPR = **56.8%**, **3.82 cảnh báo giả/giờ** (siết `τ = 0.960` → **1.00 cảnh báo giả/giờ** ở 2% FPR).
  - **R(2+1)D K400 MIL:** phân bố điểm mềm hơn → `τ = 0.067` cho 5% Normal FPR.
- **Kết luận triển khai:** Không dùng ngưỡng cứng 0.5 chung — app đọc ngưỡng theo model từ `results/tables/thresholds.json`.

![Đánh đổi ngưỡng cảnh báo](../../results/figures/tv3_threshold_tradeoff.png)

---

## 7. Giải thích mô hình: Swin3D Token Grad-CAM *(TV3)*

- Trích **Spatio-Temporal Token Grad-CAM** trên `net.norm` (lưới `8×4×4`) theo log-odds bất thường (tránh bão hoà gradient) + trọng số từng frame.
- Trên `Abuse002_x264.mp4`: `cls` dự đoán đúng lớp `Abuse` (1.000), `mil` đạt đỉnh `0.940` đúng đoạn sự cố (`0–5s`) với heatmap tập trung chính xác vào vùng tương tác trên mặt đường; đoạn bình thường (`13–18s`, `0.175`) kích hoạt suy giảm rõ rệt.

![Grad-CAM Video Swin-T MIL](../../results/figures/explain/Abuse002_x264_swin3d_t_mil_explain.png)

---

## 8. So sánh tổng hợp 5 mô hình & Biểu đồ Pareto *(TV2 — Placeholder ghép)*

- *(TV2 chèn bảng tổng hợp 5 model × {cls, mil} × {FP32, FP16, ONNX}: AUC · FPR · FPS · Latency · VRAM · Size)*
- *(TV2 chèn biểu đồ Pareto AUC vs. FPS + khoảng tin cậy Bootstrap + kết quả Cross-dataset RWF-2000)*

---

## 9. Hệ thống ứng dụng, Tối ưu ONNX & Demo *(TV4 — Placeholder ghép)*

- **Pipeline realtime:** `VideoSource` (thread đọc file/webcam/RTSP) → `SlidingWindowInference` → `HysteresisAlert` → `EventRecorder` (SQLite + clip WebM + Telegram) → Streamlit Dashboard v2.
- **Tối ưu triển khai:** Export ONNX FP32/FP16 + INT8 quantization (`src/export_onnx.py`), đóng gói `Dockerfile`.
- *(TV4 trình chiếu video demo 3–5 phút & kết quả đo độ trễ cảnh báo / số báo động giả/giờ)*

---

## 10. Hạn chế, Đạo đức & Hướng phát triển *(Cả nhóm)*

- **Hạn chế:** Ảnh huấn luyện `64×64 @ 3fps` gây khó khăn cho hành vi tinh vi/ở xa (`Robbery`, `Shoplifting`, `Fighting`); một số cảnh rung lắc/ánh sáng gây báo động giả (11/150 video Normal).
- **Đạo đức & quyền riêng tư:** Chỉ đóng vai trò **hỗ trợ nhân viên an ninh** (human-in-the-loop), không nhận dạng danh tính khuôn mặt, chỉ lưu đoạn clip sự kiện có giới hạn thời gian.
- **Hướng mở rộng:** Huấn luyện trên video độ phân giải cao hơn (224px), kết hợp kiến trúc RTFM/UR-DMU & đa phương thức (âm thanh/ngữ cảnh).
