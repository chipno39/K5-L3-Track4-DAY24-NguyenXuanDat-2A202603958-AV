# Báo cáo Day 24 · Nhánh AV (Hợp nhất Cảm biến & Dự đoán Quỹ đạo)

- **Họ và tên:** Nguyễn Xuân Đạt
- **MSSV:** `2A202603958` · **Lớp:** L3 · **Nhánh:** AV (mô phỏng 2D FusionNight)
- **Môi trường chạy:** Python `3.12.10`, NumPy `2.5.4`, pytest `9.2.0` (Windows)
- **Commit chạy thí nghiệm A/B/C/diagnose:** `4a4051f` · **`solution_sha`:** `58c24b2dc635` (đồng nhất trên mọi bước `check`, `predict`, `A`, `B`, `C`, `diagnose`, `reveal`)
- **Commit chẩn đoán trước reveal:** `cd044a8` (`docs: record diagnosis before reveal`)
- **Tệp kết quả:**
  - `src/av/results.json`
  - `src/av/results/A.csv`
  - `src/av/results/B.csv`
  - `src/av/results/C.csv`
  - `src/av/results/runs.csv`
- **Tổng hợp verifier (`python verify.py --mssv 2A202603958 --rerun`):** **`60/60 mục PASS` (`0 FAIL`, `0 WARN`)**, `pytest` đạt `30 passed, 1 skipped`, tái lập A/B/C/diagnose trong dung sai `0.0001` — vượt toàn bộ 9/9 ngưỡng eval (trung vị eval trong verifier: `rmse_pos = 0.61340 m ≤ 0.894 m`, `mota = 0.89497 ≥ 0.677`, `HOTA = 0.71867 ≥ 0.560`, `IDF1 = 0.92158 ≥ 0.703`, `nis_in_band = 0.95891 ≥ 0.762`, `NIS/dof = 1.05717 ∈ [0.6, 1.6]`, `nees_in_band = 0.77056 ≥ 0.540`, `fde6 = 1.23017 m ≤ 1.775 m`, `diagnosis_accuracy = 0.75000 ≥ 0.75`).
- **Khai báo sử dụng AI:** Công cụ AI (Antigravity) hỗ trợ rà soát công thức Jacobian cực, kiểm thử đơn vị, tổng hợp số liệu và rà soát trình bày báo cáo; toàn bộ mã nguồn trong `src/av/av_lab/solution.py`, quy trình chạy và giải thích kỹ thuật đều đã được kiểm chứng trực tiếp bằng `pytest` và `verify.py`.

---

## A · Lag và độ tươi

### 1. Dự đoán trước thí nghiệm
- **Dấu thời gian ghi nhận:** `2026-12-10T11:27:40.761048+07:00` (`prediction_sha = 0b8ae7157c98`, ghi trước thời điểm chạy TN A `2026-12-10T11:28:57.801245+07:00`).
- **Nội dung đã ghi:**
  > "Trong mo phong 2D FusionNight, xu ly theo thoi diem den (arrival, khong bu lag) se lam tang RMSE vi tri theo tich v*dt (~1.65 m o 11 m/s voi lag 0.15 s), tang NIS/dof va giam MOTA/HOTA; nguoc lai sap xep theo time stamp dung giup giam manh RMSE vi tri, dua nis_in_band ve vung tin cay va tang MOTA/HOTA, dong thoi n_late tang theo lag."
- **Cơ chế & điều kiện:** Trong mô phỏng 2D FusionNight (3 cảm biến LiDAR 10 Hz độ trễ `0.10 s`, Radar 20 Hz độ trễ `0.05 s`, Camera 10 Hz độ trễ `0.08 s`), gán thời điểm đến (`arrival`) làm mốc đo gây lệch không gian theo vận tốc mục tiêu; dùng `stamp` đúng nhưng tăng bộ đệm `lag` làm tăng thời gian ngoại suy từ mốc cập nhật cuối tới hiện tại $t_k$.

### 2. Bảng kết quả theo cấu hình × split × metric

*(Trung bình trên 4 seed `tuning` sạch và 4 seed `eval` có lỗi ẩn của MSSV `2A202603958` từ `src/av/results/A.csv`)*

| Split | Nguồn thời gian (`time_source`) | `lag` (s) | `rmse_pos` (m) | `rmse_vel` (m/s) | `mota` | `HOTA` | `IDF1` | `nis_in_band` | `nis_mean` (NIS/dof) | `nees_in_band` | `id_switches` (TB/seed) | `n_late` (số đo bỏ) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `tuning` | **`stamp` (chọn)** | **0.00** | **0.577** | 0.431 | **0.879** | **0.745** | **0.929** | 0.959 | 1.061 | 0.745 | **0.25** | 0.0 |
| `tuning` | `stamp` | 0.05 | 0.578 | 0.436 | 0.862 | 0.741 | 0.923 | 0.959 | 1.057 | **0.749** | 1.25 | 0.0 |
| `tuning` | `stamp` | 0.10 | 0.584 | **0.404** | 0.874 | 0.743 | 0.927 | **0.961** | **0.998** | 0.738 | 1.25 | 0.0 |
| `tuning` | `stamp` | 0.15 | 0.593 | 0.413 | 0.872 | 0.736 | 0.926 | **0.961** | **0.998** | 0.718 | 0.75 | 0.0 |
| `tuning` | `stamp` | 0.25 | 0.614 | 0.427 | 0.859 | 0.721 | 0.921 | **0.961** | **0.998** | 0.699 | 0.75 | 0.0 |
| `tuning` | `stamp` | 0.40 | 0.654 | 0.446 | 0.853 | 0.699 | 0.916 | **0.961** | 0.999 | 0.695 | 0.75 | 0.0 |
| `tuning` | `arrival` | 0.15 | 0.624 | 0.421 | 0.871 | 0.695 | 0.925 | 0.959 | 1.078 | 0.605 | 0.25 | 0.0 |
| `eval` | **`stamp` (chốt)** | **0.00** | **0.771** | 0.518 | **0.753** | **0.626** | **0.796** | **0.953** | **1.086** | **0.687** | 2.75 | 0.0 |

- **Tiêu chí chọn trên `tuning`:** Chọn cấu hình cực tiểu hoá `rmse_pos` (kết hợp độ ổn định `HOTA`, `MOTA` và `nees_in_band`) trên 4 seed `tuning` không lỗi. Cấu hình `{'time_source': 'stamp', 'lag': 0.0}` đạt `rmse_pos = 0.577 m` (thấp nhất), `HOTA = 0.745` (cao nhất), `MOTA = 0.879` (cao nhất), `IDF1 = 0.929` (cao nhất) nên được chốt để chạy `eval` cho TN A, đồng thời làm `lag = 0.0 s` dùng tiếp cho TN B và TN C.
- **Kết quả `eval`:** Ngay cả khi tập `eval` chứa lỗi cảm biến ẩn (chưa sửa ở TN A), cấu hình chốt vẫn đạt `rmse_pos = 0.771 m`, `mota = 0.753`, `HOTA = 0.626`, `IDF1 = 0.796`, `nis_in_band = 0.953`, `nis_mean = 1.086`, `nees_in_band = 0.687`.

### 3. Phép tính $v \cdot \Delta t$, liên hệ số đo bị bỏ (`n_late`) và đối chiếu dự đoán
- **Phép tính độ dịch chuyển theo độ trễ:** Với xe mục tiêu chuyển động ở tốc độ $v = 11\text{ m/s}$:
  - Ở $\Delta t = 0.15\text{ s}$: $\Delta s = v \cdot \Delta t = 11 \times 0.15 = 1.65\text{ m}$.
  - Ở độ trễ vật lý của LiDAR ($\Delta t = 0.10\text{ s}$): $v \cdot \Delta t = 1.10\text{ m}$; Camera ($\Delta t = 0.08\text{ s}$): $0.88\text{ m}$; Radar ($\Delta t = 0.05\text{ s}$): $0.55\text{ m}$.
  - Khi dùng `arrival` thay vì `stamp` (cùng `lag = 0.15 s` trên `tuning`), vị trí đo bị gán nhầm vào thời điểm muộn hơn $0.05\text{–}0.10\text{ s}$ so với thực tế (tương ứng sai lệch hệ thống $0.55\text{–}1.10\text{ m}$ nếu không được lọc giảm nhẹ qua nhiễu), khiến `rmse_pos` tăng từ `0.593 m` lên `0.624 m` (+0.031 m), `HOTA` giảm từ `0.736` xuống `0.695` (-0.041), `nis_mean` tăng từ `0.998` lên `1.078`, và đặc biệt **`nees_in_band` giảm mạnh từ `0.718` xuống `0.605`** (-0.113) do hiệp phương sai EKF không phản ánh được sai số lệch pha thời gian (bộ lọc trở nên quá tự tin).
  - Khi dùng `stamp` đúng nhưng tăng bộ đệm `lag` từ `0.00 s` lên `0.40 s` trên `tuning`, bộ lọc không còn lệch pha khi cập nhật (nên `nis_mean ≈ 0.998` và `nis_in_band = 0.961` rất ổn định), nhưng để xuất ước lượng ở thời điểm hiện tại $t_k$, hàm `tracker.tracks(tk)` phải ngoại suy mở (open-loop prediction) thêm một khoảng $\Delta t = \text{lag}$. Khi xe chuyển làn hoặc đổi tốc trong khoảng $0.40\text{ s}$ (quãng đường $11 \times 0.40 = 4.40\text{ m}$), sai số ngoại suy tích luỹ làm `rmse_pos` tăng đơn điệu từ `0.577 m` (`lag = 0.00 s`) lên `0.654 m` (`lag = 0.40 s`, +0.077 m) và `HOTA` giảm từ `0.745` xuống `0.699` (-0.046).
- **Vì sao `n_late = 0` ngay cả khi `lag = 0.00 s`?**
  - Trong `avsim/runner.py`, ở bước mô phỏng 20 Hz ($dt = 0.05\text{ s}$), Radar (20 Hz, trễ `0.05 s`) chụp tại $t = 0.10\text{ s}$ đến ở $t_k = 0.15\text{ s}$ làm `tracker.t = 0.10 s`. Đến bước kế tiếp $t_k = 0.20\text{ s}$, LiDAR (10 Hz, trễ `0.10 s`) và Camera (10 Hz, trễ `0.08 s`) chụp tại $t = 0.10\text{ s}$ cùng sẵn sàng với Radar chụp tại $t = 0.15\text{ s}$. Do `runner.py` sắp xếp nhóm `ready` theo `(ts, sensor)` (`sorted(scans.items())`), các phép đo $t = 0.10\text{ s}$ được đưa vào **trước** Radar $t = 0.15\text{ s}$; lúc đó $t = 0.10\text{ s} == \text{tracker.t}$ (không thoả điều kiện bỏ $t < \text{tracker.t} - 10^{-9}$), nên không có phép đo nào bị bỏ (`n_late = 0`). Chỉ khi một cảm biến có độ trễ vượt quá chênh lệch 1 chu kỳ bước $dt$ (như thử nghiệm Bonus B2 bên dưới với độ trễ Camera `0.25 s`, `n_late` nhảy lên `790` phép đo bị bỏ nếu không dùng bộ đệm hoặc `oosm_reprocess`).
- **Đối chiếu dự đoán A:**
  - *Đúng:* Dùng `stamp` tốt hơn rõ rệt so với `arrival` trên `tuning` (cùng `lag = 0.15 s`: `rmse_pos` `0.593 m` vs `0.624 m`, `HOTA` `0.736` vs `0.695`, `nees_in_band` `0.718` vs `0.605`, `nis_mean` `0.998` vs `1.078`).
  - *Sai/Cần điều chỉnh so với dự đoán:* (1) Biên độ tăng `rmse_pos` của `arrival` tại `lag = 0.15 s` chỉ là `+0.031 m` thay vì xấp xỉ `1.65 m` vì độ trễ vật lý thực tế của cảm biến chỉ `0.05–0.10 s` (nhỏ hơn `0.15 s`) và EKF kết hợp LiDAR/Radar/Camera làm trơn bớt sai số tức thời; (2) dự đoán cho rằng `n_late` tăng theo `lag` là **ngược cơ chế** — thực tế `n_late` chỉ tăng khi `lag` quá nhỏ hơn chênh lệch độ trễ cảm biến, còn ở bộ `tuning` sạch hiện tại thì `n_late = 0` trên mọi mức `lag` do chênh lệch LiDAR–Radar bằng đúng `0.05 s = 1` bước 20 Hz.

---

## B · Quỹ đạo và quyết định

### 1. Dự đoán trước thí nghiệm
- **Dấu thời gian ghi nhận:** `2026-12-10T11:27:42.225366+07:00` (`prediction_sha = f3fe0b482782`, trước thời điểm chạy TN B `2026-12-10T11:29:07.829360+07:00`).
- **Nội dung đã ghi:**
  > "Tren quy dao duong cong va doi lan trong mo phong 2D, du doan CV co FDE@6s va miss rate lon nhat do di thang khi xe re; CTRV giam FDE@6s o doan cong nhung khong mo ta duoc y dinh doi lan roi rac; du doan da mode bam lan cho minFDE@6s va brier-minFDE thap nhat. Do chi phi bo lo xe cat dau lon hon nhieu chi phi phanh nham, nguong p* toi uu tren tuning se nho hon 0.5 va nam quanh muc 0.1-0.2 de giam tong chi phi phanh."

### 2. Bảng tổng hợp dự đoán quỹ đạo cho 3 mô hình (`cv`, `ctrv`, `multi`)

*(Trung bình trên 4 seed `tuning` và 4 seed `eval`, sử dụng `lag = 0.0 s` chốt ở TN A, từ `src/av/results/B.csv`)*

| Split | Mô hình | `ADE` (m) | `FDE@1s` (m) | `FDE@3s` (m) | `FDE@6s` (m) | `minFDE@6s` (m) | `brier-minFDE@6s` | `miss_rate` (tỉ lệ) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `tuning` | `cv` | 1.248 | 0.597 | 1.149 | 2.107 | 2.107 | 2.107 | 0.326 |
| `tuning` | `ctrv` | 2.252 | 0.656 | 1.865 | 4.627 | 4.627 | 4.627 | 0.568 |
| `tuning` | **`multi` (chọn)** | **0.693** | **0.365** | **0.629** | **1.150** | **0.773** | **0.910** | **0.173** |
| `eval` | `cv` | 1.485 | 0.768 | 1.375 | 2.424 | 2.424 | 2.424 | 0.360 |
| `eval` | `ctrv` | 2.721 | 0.861 | 2.281 | 5.460 | 5.460 | 5.460 | 0.593 |
| `eval` | **`multi` (chốt)** | **0.798** | **0.482** | **0.737** | **1.246** | **0.835** | **0.991** | **0.192** |

### 3. Bảng chi phí cảnh báo phanh của mô hình đa mode (`multi`) theo ngưỡng $p^*$

*(Đánh giá bài toán quyết định cảnh báo xe cắt đầu làn trên `tuning` và cấu hình chốt $p^* = 0.20$ trên `eval`, từ `src/av/results/B.csv`)*

| Split | Ngưỡng $p^*$ | Chi phí TB (`cost`) | Tổng chi phí (4 seed) | Báo nhầm TB (`false_alarms`) | Tần suất báo nhầm (`fa_per_min`, lần/phút) | Số seed cảnh báo đúng (`warned`) | Thời gian báo trước TB (`lead`, s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `tuning` | 0.05 | 9.50 | 38.0 | 9.50 | 15.83 | 4/4 | 1.00 |
| `tuning` | 0.10 | 1.25 | 5.0 | 1.25 | 2.08 | 4/4 | 0.50 |
| `tuning` | **`0.20` (chọn)** | **0.50** | **2.0** | **0.50** | **0.83** | **4/4** | **0.25** |
| `tuning` | 0.30 | 0.50 | 2.0 | 0.50 | 0.83 | 4/4 | 0.13 |
| `tuning` | 0.50 | 1.50 | 6.0 | 0.50 | 0.83 | 3/4 | 0.13 |
| `eval` | **`0.20` (chốt)** | **1.50** | **6.0** | **1.50** | **2.50** | **4/4** | **0.24** |

### 4. Phân tích cơ chế, đối chiếu metric với quyết định phanh và đối chiếu dự đoán
- **Tại sao `multi` vượt trội rõ rệt về cả ADE/FDE lẫn `brier-minFDE`?**
  - Trên `tuning` (`lag = 0.0 s`), `multi` giảm `ADE` xuống `0.693 m` (giảm `44.5%` so với `cv` `1.248 m` và `69.2%` so với `ctrv` `2.252 m`), giảm `FDE@6s` xuống `1.150 m` (so với `2.107 m` của `cv`), và giảm `miss_rate` xuống `0.173` (gần bằng một nửa `cv` `0.326`). Trên `eval`, `multi` giữ vững ưu thế với `FDE@6s = 1.246 m ≤ 1.775 m` (đạt ngưỡng verifier), `minFDE@6s = 0.835 m` và `brier-minFDE@6s = 0.991`.
  - Cơ chế: `predict_multimodal` chiếu trạng thái lên hệ toạ độ đường Frenet $(s, d)$ bằng `road.project`, nên các quỹ đạo sinh ra bám theo độ cong của mặt đường và mô tả 3 giả thuyết rời rạc (giữ làn, đổi trái, đổi phải theo đa thức smoothstep bậc 5) thay vì ngoại suy tuyến tính tự do ra khỏi làn.
- **Đối chiếu `ADE`/`FDE`, `miss_rate`, `minFDE` và `brier-minFDE` với chi phí cảnh báo:**
  - `minFDE@6s` (`0.773 m` trên `tuning`, `0.835 m` trên `eval`) chỉ đo độ chính xác hình học của mode *tốt nhất* trong tập 3 mode, bất kể xác suất gán cho mode đó lớn hay nhỏ. Nếu chỉ tối ưu `minFDE`, mô hình có thể đặt xác suất rất thấp cho mode cắt đầu nhưng vẫn có `minFDE` đẹp — khi đó bộ quyết định phanh sẽ bỏ lỡ cảnh báo!
  - `brier-minFDE@6s = minFDE@6s + (1 - p_best)^2` gắn thêm phạt hiệu chỉnh xác suất. Chênh lệch `brier_min_fde6 - min_fde6` chỉ là `0.910 - 0.773 = 0.137` trên `tuning` và `0.991 - 0.835 = 0.156` trên `eval` (tương ứng $p_{\text{best}}$ trung bình khoảng $1 - \sqrt{0.15} \approx 0.61\text{–}0.63$), cho thấy xác suất hậu nghiệm từ vận tốc ngang $v_d$ (`sigma_vd = 0.4 m/s`, `v_lat = 0.6 m/s`) được hiệu chỉnh đủ tốt để nâng xác suất mode đổi làn lên vượt $p^* = 0.20$ ngay khi xe bắt đầu dịch ngang, giúp đạt `warned = 4/4` trên cả `tuning` lẫn `eval`.
- **So sánh $p^*$ chọn trên `tuning` với mốc `0.20`:**
  - Trong `av_lab/experiments.py`, chi phí 1 lần báo nhầm (false alarm) là $C_{\text{FP}} = 1.0$, chi phí bỏ lỡ 1 lần xe cắt đầu là $C_{\text{FN}} = 4.0$ (thấy rõ ở seed 3 `tuning`, khi $p^* = 0.50$ có `warned = False`, `false_alarms = 0` và `cost = 4.0`). Theo quyết định Bayes, ngưỡng tối ưu lý thuyết là:
    $$p^*_{\text{Bayes}} = \frac{C_{\text{FP}}}{C_{\text{FP}} + C_{\text{FN}}} = \frac{1}{1 + 4} = 0.20.$$
  - Thực nghiệm trên `tuning` khớp chính xác lý thuyết: $p^* = 0.20$ và $p^* = 0.30$ cùng đạt tổng chi phí tối thiểu `2.0` (`mean_cost = 0.50`, `warned = 4/4`), nhưng $p^* = 0.20$ cho thời gian cảnh báo sớm gấp đôi (`lead = 0.25 s` so với `0.13 s` ở `0.30`) mà không tăng báo nhầm (`0.83 lần/phút`). Ở $p^* = 0.05$, báo nhầm bùng phát (`15.83 lần/phút`, `mean_cost = 9.50`); ở $p^* = 0.50$, một kịch bản bị bỏ lỡ (`warned = 3/4`, `mean_cost = 1.50`).
  - **Điều kiện cảnh báo đúng & độ hiệu chỉnh:** Bộ quyết định chỉ cảnh báo đúng khi (i) xác suất mode đổi làn được hiệu chỉnh tương thích với tỉ lệ chi phí $1:4$ (nếu mô hình quá tự tin vào prior giữ làn `0.8` thì $p_{\text{cut-in}}$ vượt `0.20` quá trễ làm `lead → 0 s`), và (ii) ước lượng vận tốc ngang $v_d$ từ EKF đủ sạch để phân biệt dịch ngang thực với nhiễu đo (trên `eval` khi chưa sửa lỗi cảm biến ở TN B, `fa_per_min` tăng từ `0.83` trên `tuning` lên `2.50 lần/phút` trên `eval` dù vẫn giữ được `warned = 4/4`, `lead = 0.24 s`).
- **Đối chiếu dự đoán B:**
  - *Đúng:* `multi` đạt `ADE`, `FDE@6s`, `minFDE@6s`, `brier-minFDE@6s` và `miss_rate` thấp nhất trên cả `tuning` và `eval`; ngưỡng $p^*$ tối ưu trên `tuning` bằng đúng `0.20` (< 0.5).
  - *Sai so với dự đoán:* Dự đoán ban đầu kỳ vọng `ctrv` tốt hơn `cv` ở đoạn cong, nhưng thực tế **`ctrv` kém hơn `cv` rất nhiều** (`tuning` `FDE@6s = 4.627 m` so với `cv` `2.107 m`; `eval` `5.460 m` so với `2.424 m`; `miss_rate` `0.568` so với `0.326`). Nguyên nhân là `estimate_turn_rate` tính tốc độ góc $\omega$ từ sai phân hướng vận tốc EKF trong cửa sổ 1 s — nhiễu ước lượng vận tốc nhỏ tạo ra $\hat{\omega} \neq 0$, khi tích phân 6 s với tốc độ $v \approx 11\text{ m/s}$ tạo ra độ lệch ngang tăng nhanh theo bình phương thời gian ($\sim \tfrac{1}{2} v \hat{\omega} t^2$), bẻ cong quỹ đạo văng khỏi đường.

---

## C · Chẩn đoán lỗi cảm biến

### 1. Dự đoán trước thí nghiệm & bằng chứng trình tự 2 commit
- **Dấu thời gian dự đoán C:** `2026-12-10T11:27:43.792801+07:00` (`prediction_sha = d68dbf1c4a57`).
- **Nội dung đã ghi:**
  > "Khi mot cam bien gap loi (bias, latency hoac dropout) trong mo phong 2D, bo loc chua sua se co pre_nis_mean tang vot vuot xa 1 va pre_mota giam manh; chan doan leave-one-out GLR ket hop quet do tre NIS va khoi phuc (tru bias/scale, bu tau hoac loai cam bien dropout) se tim dung cam bien, loai loi va onset, keo nis_mean ve gan 1 va cai thien ro ret MOTA cung nhu RMSE vi tri sau sua."
- **Chuỗi thời gian & commit chẩn đoán trước reveal:**
  - Chạy TN C (chọn `{'refine_tau': True}` trên `tuning` — đạt `4/4` đúng): `2026-12-10T11:30:57.432814+07:00`
  - Chạy `diagnose` trên 4 seed `eval`: `2026-12-10T11:30:57.493750+07:00` (`solution_sha = 58c24b2dc635`)
  - **Commit chẩn đoán trước reveal:** `cd044a8` (`docs: record diagnosis before reveal`)
  - Chạy `reveal` mở ground truth & metric sau sửa trên `eval`: `2026-12-10T11:32:47.550884+07:00` (`solution_sha = 58c24b2dc635`, không đổi mã nguồn sau `diagnose`).

### 2. Bảng đối chiếu 4 dòng `eval` từ `src/av/results/C.csv` (với `lag = 0.0 s`, `refine_tau = True`)

| Seed (`eval`) | Lỗi thật (sau `reveal`) | Chẩn đoán (`diagnosis`) | `correct` | `onset_error` (s) | `pre_nis_mean` → `nis_mean` | `pre_mota` → `mota` | `pre_rmse_pos` → `rmse_pos` (m) | `pre_HOTA` → `HOTA` | `pre_IDF1` → `IDF1` |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| `7530332487714185813` | `radar bias`, onset `8.41 s` (`dr=+0.8`, `db=-0.07`) | `radar bias`, onset `8.45 s`, score `212.81` (`bias=[0.735, -0.068, -0.064]`) | **True** | **0.04** | `1.192 → 1.115` | **`0.424 → 0.881`** | **`1.291 → 0.689`** | **`0.372 → 0.701`** | **`0.607 → 0.900`** |
| `14289430151101658169` | `lidar dropout`, onset `8.86 s` (3 cửa sổ) | `lidar dropout`, onset `8.80 s`, score `3.10` | **True** | **0.06** | `1.081 → 1.079` | `0.963 → 0.943` | `0.557 → 0.559` | `0.768 → 0.760` | `0.963 → 0.954` |
| `1148299481519638255` | `lidar dropout`, onset `11.76 s` (3 cửa sổ) | `lidar dropout`, onset `18.70 s`, score `3.00` | **True** | 6.94 | `1.039 → 1.035` | `0.909 → 0.909` | `0.582 → 0.578` | `0.738 → 0.737` | `0.943 → 0.943` |
| `16870498702052159176` | `radar dropout`, onset `11.46 s` (3 cửa sổ) | `camera bias`, onset `0.15 s`, score `4.02` | **False** | — | `1.030 → 1.016` | `0.717 → 0.729` | `0.653 → 0.649` | `0.626 → 0.627` | `0.672 → 0.673` |
| **Trung bình `eval`** | — | **Độ đúng chẩn đoán = 3/4 (75.0%)** | **0.75** | **2.35** | **`1.086 → 1.061`** | **`0.753 → 0.866`** | **`0.771 → 0.619`** | **`0.626 → 0.706`** | **`0.796 → 0.868`** |

*(Trên tập `tuning` 4 kịch bản `radar bias`, `camera latency`, `lidar dropout`, `camera bias` ở `onset = 10.0 s`: chẩn đoán đúng **4/4 = 100%**, trong đó `refine_tau = True` tinh chỉnh độ trễ Camera bằng `estimate_time_offset` (TODO 5) từ `0.315 s` xuống `0.225 s`, cải thiện `rmse_pos` của seed `camera latency` từ `0.709 m` xuống `0.688 m` và `HOTA` từ `0.684` lên `0.700`.)*

### 3. Phân tích sai sót chẩn đoán, giới hạn xử lý `dropout` và đối chiếu dự đoán
- **Tác động lớn nhất ở lỗi `bias` (`seed 7530332487714185813`):** Khi Radar có lệch hệ thống `d_range = +0.8 m`, `d_bearing = -0.07 rad` từ `t = 8.41 s`, `diagnose` (TODO 8) dùng thống kê GLR trên innovation bỏ-một-cảm-biến (`loo_innovations`) đạt `score = 212.81`, bắt đúng `onset = 8.45 s` (`onset_error = 0.04 s`) và ước lượng sát tham số thật (`bias = [+0.735 m, -0.068 rad, -0.064 m/s]`). Sau khi trừ bias, `mota` tăng vọt từ `0.424` lên `0.881` (+0.457), `rmse_pos` giảm gần một nửa từ `1.291 m` xuống `0.689 m` (-0.602 m), `HOTA` tăng từ `0.372` lên `0.701`, và `nis_mean` hạ từ `1.192` về `1.115` (`nees_in_band` tăng từ `0.385` lên `0.559`).
- **Phân tích 2 trường hợp sai/lệch thời điểm trên `eval`:**
  1. *Lệch thời điểm (`seed 1148299481519638255`, `lidar dropout`, `onset_error = 6.94 s`):* Kịch bản có 3 cửa sổ mất tín hiệu `[11.76, 14.47]` (`2.71 s`), `[18.76, 21.63]` (`2.87 s`), `[25.76, 28.00]` (`2.24 s`). Hàm `diagnose` chọn `argmax(gaps)` (khoảng trống lớn nhất) nên chọn cửa sổ thứ hai tại `18.70 s` thay vì cửa sổ đầu tiên vượt ngưỡng `1.0 s` (`11.76 s`). Cải tiến hợp lý cho phiên bản sau là lấy khoảng trống *đầu tiên* vượt ngưỡng `> 1.0 s` để xác định `onset` và dùng tổng/cực đại độ dài khoảng trống để tính điểm tin cậy.
  2. *Đoán nhầm cảm biến/loại lỗi (`seed 16870498702052159176`, `radar dropout` bị đoán thành `camera bias`):* Ba cửa sổ mất Radar có độ dài cực đại `~2.7 s`, nên điểm `dropout` tính trực tiếp theo giây (`score = best_gap ≈ 2.7`) bị điểm GLR `camera bias` nhiễu nhẹ (`score = 4.02` tại `onset = 0.15 s`) vượt qua. Nguyên nhân gốc là thang điểm hai loại giả thuyết chưa đồng nhất: một khoảng trống liên tục > 2 s của cảm biến 20 Hz là sự kiện xác suất ngẫu nhiên gần như bằng 0 (cần quy đổi về log-likelihood hoặc nhân hệ số tương đương với ngưỡng $\chi^2$ của GLR thay vì để nguyên giá trị giây).
- **Giới hạn của cách xử lý `dropout`:** Khác với `bias` (có thể trừ bù tham số) hoặc `latency` (có thể dịch ngược time stamp $\hat{\tau}$), khi một cảm biến bị `dropout` thì **dữ liệu vật lý hoàn toàn biến mất** trong cửa sổ lỗi. Bộ lọc chỉ có thể tiếp tục chạy bằng hai cảm biến còn lại hoặc duy trì quỹ đạo bằng dự đoán mở (coast tối đa `max_coast = 1.5 s` trong `Tracker.prune`). Do đó, như thấy trên cả `tuning` (`seed 8052891274168308426`) lẫn 2 seed `lidar dropout` trên `eval`, `mota` và `rmse_pos` sau sửa gần như không thể tăng vượt mức trước sửa (chỉ cải thiện được trong tình huống ngăn bộ lọc áp dụng nhầm phép sửa khác lên cảm biến lành).
- **Đối chiếu dự đoán C:**
  - *Đúng:* Chẩn đoán leave-one-out GLR + tinh chỉnh `estimate_time_offset` đạt `4/4` trên `tuning` và `3/4` trên `eval`, đồng thời cải thiện mạnh `mota` (`0.753 → 0.866`), `rmse_pos` (`0.771 m → 0.619 m`), `HOTA` (`0.626 → 0.706`) và kéo `nis_mean` gần `1.0` (`1.086 → 1.061`).
  - *Khác dự đoán ban đầu:* Dự đoán cho rằng `pre_nis_mean` sẽ "tăng vọt vượt xa 1" ở mọi kịch bản lỗi, nhưng thực tế `pre_nis_mean` trên cả 4 seed `eval` chỉ nằm trong `[1.030, 1.192]`! Nguyên nhân sâu xa là **cơ chế gating $\chi^2$ (`gate_prob = 0.99`) đã tự động loại bỏ các phép đo có $d^2 > \text{gate}$ trước khi ghi vào chuỗi NIS của tracker** — khi cảm biến lệch nặng (như `radar bias`), nhiều phép đo bị cắt bỏ ngoài cổng nên `pre_mota` tụt thảm xuống `0.424` dù `pre_nis_mean` của các phép đo *còn lọt vào cổng* chỉ là `1.192`. Vì thế muốn phát hiện lỗi nhất thiết phải dùng `loo_innovations` với cổng rộng (`monitor_gate = 60.0`) như trong `scaffold.py`.

---

## Giới hạn, Bonus và Tái lập

### 1. Ba giới hạn chính & điều kiện áp dụng kết luận
1. **Nhiễu radar mô phỏng so với thực tế (sim-to-real gap):** Mô phỏng 2D FusionNight giả định nhiễu đo Radar (khoảng cách, góc phương vị, range-rate) tuân theo phân phối Gauss độc lập theo từng lần quét và không có phản xạ đa đường (multipath), mục tiêu giả (ghost detections) từ lan can/gầm cầu hay clutter mật độ cao trong mưa đêm. Do đó, kết luận rằng cổng $\chi^2(0.99)$ kết hợp Hungarian + EKF đơn giả thuyết giữ được `MOTA = 0.866` và `NIS/dof ≈ 1.06` chỉ áp dụng khi tỉ lệ clutter thấp và nhiễu gần Gauss; trên xe thật cần bộ lọc chịu nhiễu đuôi nặng (Huber/Student-t hoặc JPDA/GM-PHD) và tiền lọc clutter Radar trước khi ghép.
2. **Mô hình động học 2D & giả thuyết chuyển động đơn giản:** Bộ lọc sử dụng mô hình CV 4 trạng thái `[x, y, vx, vy]` và mô hình dự đoán đa mode giả định vận tốc dọc $v_s$ không đổi dọc theo làn đường, không xét tương tác giữa các xe (nhường đường, phanh gấp nối đuôi) hay hình học phức tạp (ngã tư, vòng xuyến). Kết luận `multi` đạt `FDE@6s = 1.246 m` và `p* = 0.20` cảnh báo `4/4` chỉ đúng cho bối cảnh đường cao tốc/đường nhiều làn ít giao cắt trong FusionNight.
3. **Giả định lỗi đơn lẻ và thang điểm hợp nhất trong `diagnose`:** Hệ thống giả định tại mỗi kịch bản chỉ có tối đa một cảm biến lỗi và các khoảng lỗi không đồng thời xảy ra trên hai cảm biến. Khi áp dụng vào hệ thống thực tế có thể phát sinh lỗi đồng thời hoặc trôi đồng hồ chậm, việc chuẩn hoá chung thang điểm giữa `dropout` và `GLR` (như đã thấy ở seed `16870498702052159176`) và bổ sung phát hiện trực tuyến (CUSUM) là bắt buộc.

### 2. Bằng chứng phần Bonus (B1, B2, B3 trong `src/av/av_lab/solution.py`)

Cả 3 hàm Bonus đều vượt qua unit test trong `pytest` (`test_bonus_covariance_intersection_is_consistent`, `test_bonus_oosm_reprocess_inserts_late_scan_in_order`, `test_bonus_cusum_alarms_after_shift`) và được kiểm chứng định lượng thêm:

- **B1 · Covariance Intersection (`ci_fuse`, +3):**
  - Thử nghiệm Monte Carlo `2,000` mẫu hợp nhất hai ước lượng 2D tương quan mạnh ($\rho = 0.75$) với $P_a = \text{diag}(1, 4)$, $P_b = \text{diag}(4, 1)$:
    - Tìm lưới `n_grid = 101` chọn $\omega^* = 0.50$, $\text{tr}(P_{\text{CI}}) = 3.20 \le \min(\text{tr}(P_a), \text{tr}(P_b)) = 5.00$, đồng thời $P_{\text{CI}} - P_{\text{KF}} \succeq 0$ ($\text{tr}(P_{\text{KF}}) = 1.60$).
    - **Độ nhất quán NEES (kỳ vọng $\le \text{dof} = 2.0$):** KF ngây thơ giả định độc lập cho `mean NEES = 2.93` (**mất nhất quán / quá tự tin**), trong khi `ci_fuse` cho `mean NEES = 1.47 ≤ 2.0` (**bảo toàn tính nhất quán** dù không biết hiệp phương sai chéo).
- **B2 · Out-of-Sequence Measurement Reprocessing (`oosm_reprocess`, +3):**
  - Kiểm chứng qua `scaffold.ReprocessTracker` trên kịch bản `tuning` seed 0 (`16457063405676971185`) khi trễ Camera được tăng nhân tạo lên `0.25 s` (phát sinh phép đo đến muộn ở `lag = 0.0 s`):

| Phương pháp (Camera trễ `0.25 s`) | `lag` (s) | `n_late` (bỏ) | `n_reprocessed` (chạy lại) | `rmse_pos` (m) | Nhận xét |
|---|---:|---:|---:|---:|---|
| `Tracker` chuẩn (bỏ phép đo trễ) | 0.00 | 790 | 0 | 0.547 | Bỏ toàn bộ 790 phép đo Camera đến muộn |
| **`ReprocessTracker` (`oosm_reprocess`)** | **0.00** | **0** | **345** | **0.550** | Không bỏ phép đo, giữ độ tươi cao hơn bộ đệm `0.25 s` (`0.550 m` vs `0.595 m`) |
| `Tracker` + bộ đệm sắp xếp lại | 0.25 | 0 | 0 | 0.595 | Không bỏ phép đo nhưng `rmse_pos` tăng `+0.045 m` do ngoại suy trễ `0.25 s` |

- **B3 · Phát hiện thay đổi trực tuyến CUSUM (`cusum`, +3):**
  - Chạy trên chuỗi NIS/dof leave-one-out của Radar trên `tuning` seed 0 (`radar bias` bắt đầu tại `onset = 10.0 s`):
    - Với tham số mặc định $\nu = 1.5, h = 4.5$: kịch bản có lỗi kích hoạt báo động tại chỉ số `693`, thời điểm **`t_alarm = 10.10 s`** (**độ trễ phát hiện chỉ `0.10 s`** sau onset, `max g = 2053.48`).
    - Với $h = 8.0$: báo động tại **`t_alarm = 10.15 s`** (độ trễ **`0.15 s`**), so với `max g = 91.85` trên chuỗi sạch (cho thấy có thể chỉnh $\nu, h$ theo trade-off giữa tỉ lệ báo nhầm ARL$_0$ và độ trễ phát hiện).

### 3. Ghi chú kỹ thuật phục vụ bảo vệ miệng
- **Vì sao NIS sau gating có thể lệch thấp?** Gating $\chi^2$ cắt cụt đuôi phải của phân phối $\chi^2(m)$ bằng cách loại bỏ mọi phép đo có $d^2 > \chi^2_{0.99}(m)$ (ví dụ `9.21` với $m=2$, `11.34` với $m=3$). Trung bình của phân phối $\chi^2$ bị cắt đuôi trên luôn nhỏ hơn bậc tự do $m$, đồng thời khi cảm biến bị lệch nặng, các điểm lỗi bị loại ra ngoài cổng nên NIS của các điểm *còn lại* không tăng vọt như kỳ vọng.
- **Khi `lag = 0`, Radar và LiDAR đến theo thứ tự nào?** Tại $t_k = 0.15\text{ s}$, Radar (`t = 0.10 s`, trễ `0.05 s`) đến trước và đưa `tracker.t = 0.10 s`; tại $t_k = 0.20\text{ s}$, LiDAR (`t = 0.10 s`, trễ `0.10 s`) và Radar (`t = 0.15 s`, trễ `0.05 s`) cùng vào hàng đợi `ready` trong `avsim/runner.py`, và lệnh `sorted(scans.items())` xử lý `(0.10, lidar)` trước `(0.15, radar)` nên `n_late = 0`.
- **Đoạn mã chọn độ trễ $\hat{\tau}$:** Trong `src/av/av_lab/solution.py`, hàm `estimate_time_offset` (TODO 5) quét lưới `taus = 0.00..0.60 s` (bước `0.05 s`), tính trung vị `np.median` của NIS/dof thụ động (bền vững với ngoại lai), chọn điểm cực tiểu lưới `best` rồi nội suy parabol bậc 2 (`np.polyfit(..., 2)`) qua 3 điểm `[best-1, best, best+1]` với đỉnh $\hat{\tau} = -b/(2a)$ khi $a > 0$.

### 4. Lệnh tái lập & kiểm định

```powershell
cd src/av
pytest -v
python run_lab.py check --mssv 2A202603958
# (ghi predict A, predict B, predict C trước khi chạy thí nghiệm)
python run_lab.py all --mssv 2A202603958
# git commit solution.py + results.json + results/ trước khi reveal
python run_lab.py reveal --mssv 2A202603958
python verify.py --mssv 2A202603958 --rerun
```
