# wine-quality-analysis-prediction

Dự án này xây dựng mô hình **Decision Tree (CART)** để dự đoán **chất lượng rượu vang đỏ** dựa trên các thuộc tính hoá học. Toàn bộ quy trình bao gồm: EDA, tiền xử lý, xử lý mất cân bằng lớp, feature engineering, huấn luyện mô hình, **pruning**, và **tuning** siêu tham số để tối ưu hiệu năng.

> Tài liệu phân tích chi tiết và kết quả thực nghiệm được tổng hợp trong `wine_quality_report.pdf`.

---

## 1) Mục tiêu dự án
- **Input:** Các chỉ số hoá học của rượu vang đỏ (fixed acidity, volatile acidity, sulphates, alcohol, …)
- **Output:** **Chất lượng rượu** (*quality*) theo thang điểm (trong dataset thực tế tập trung ở các mức 3–8)
- **Bài toán:** Supervised Learning – **Classification** với mô hình **DecisionTreeClassifier (CART)**

---

## 2) Dataset
File dữ liệu: `winequality-red.csv`

### 2.1. Thông tin tổng quan
- Số dòng: **1599**
- Số cột: **12**
  - **11** thuộc tính hoá học (feature)
  - **1** cột nhãn: `quality` (target)

> Lưu ý: file CSV được ngăn cách bằng dấu `;` (semicolon), khi đọc bằng Pandas cần `sep=';'`.

### 2.2. Danh sách thuộc tính
- `fixed acidity`: axit cố định
- `volatile acidity`: axit bay hơi
- `citric acid`: axit citric
- `residual sugar`: đường dư
- `chlorides`: lượng muối
- `free sulfur dioxide`: SO₂ tự do
- `total sulfur dioxide`: tổng SO₂
- `density`: tỷ trọng
- `pH`: độ pH
- `sulphates`: sulphates
- `alcohol`: nồng độ cồn
- `quality`: chất lượng (nhãn)

### 2.3. Phân phối nhãn (mất cân bằng)
`quality` tập trung chủ yếu ở mức **5–6**, các mức **3, 8** rất ít mẫu → gây mất cân bằng lớp và dễ bias mô hình.

---

## 3) Quy trình thực hiện (Pipeline)

### Bước 1 — EDA (Exploratory Data Analysis)
Thực hiện:
- Kiểm tra phân phối từng feature (histogram)
- Heatmap tương quan (correlation)
- Kiểm tra outlier theo IQR (boxplot)

Nhận định chính (tóm tắt từ EDA):
- Nhiều feature có phân phối lệch và tồn tại outlier (đặc biệt nhóm acid, sulfur dioxide, chlorides, residual sugar…)
- Một số feature có tương quan đáng chú ý với `quality`:
  - **Tương quan dương:** `alcohol`, `sulphates`, `citric acid`
  - **Tương quan âm:** `volatile acidity`, `total sulfur dioxide`, `density`, `chlorides`

> Trong notebook, nhóm quyết định **giữ outliers** do dataset không lớn và không có giá trị null; đồng thời dùng kỹ thuật scale phù hợp để giảm ảnh hưởng outlier.

---

### Bước 2 — Feature Engineering
Trong `wine-quality.ipynb`, project tạo thêm một số biến để tăng khả năng học của mô hình, ví dụ:
- **Tỷ lệ sulfur:**  
  `free_sulfur_ratio = free sulfur dioxide / total sulfur dioxide`
- **SO₂ liên kết:**  
  `bound_sulfur = total sulfur dioxide - free sulfur dioxide`
- **Biến tương tác (interaction):**
  - `fixed_volatile_acidity_interaction = fixed acidity * volatile acidity`
  - `citric_residual_sugar_interaction = citric acid * residual sugar`
- **Binning nồng độ cồn:**  
  `alcohol_bins` theo các ngưỡng quantile (rất thấp → rất cao)

Ngoài ra, project có bước kiểm tra đa cộng tuyến/tương quan cao và loại bỏ các feature trùng lặp thông tin (ngưỡng |corr| > 0.7).

---

### Bước 3 — Xử lý mất cân bằng (Imbalanced Data)
Do phân phối nhãn lệch, project áp dụng:
- **SMOTETomek** (kết hợp SMOTE + Tomek Links)
  - SMOTE: sinh mẫu thiểu số
  - Tomek Links: loại bỏ điểm lớp đa số nằm gần biên lớp → cải thiện ranh giới phân lớp

Mục tiêu: giảm bias, tăng độ ổn định khi dự đoán các lớp ít mẫu.

---

### Bước 4 — Scaling dữ liệu
- Dùng **RobustScaler** để giảm ảnh hưởng của outlier (không nhạy như StandardScaler trong bối cảnh dữ liệu có nhiều giá trị cực trị).

---

### Bước 5 — Xây dựng mô hình cơ bản (Baseline CART)
Model:
- `DecisionTreeClassifier(random_state=42)`
Train/Test split:
- 80/20, stratify theo nhãn, đảm bảo phân phối lớp giữa train và test hợp lý

Đánh giá:
- Accuracy
- Classification report (Precision / Recall / F1-score)
- Confusion matrix

Kết quả baseline (theo báo cáo):
- Accuracy khoảng **90%** và các lớp **3/4/7/8** thường dự đoán tốt hơn các lớp trung bình **5/6**. (Chi tiết trong `wine_quality_report.pdf`)

---

### Bước 6 — Pruning (Cost Complexity Pruning)
Vấn đề chính của Decision Tree: **overfitting**.
Project áp dụng **post-pruning** bằng `ccp_alpha`:
- Lấy `cost_complexity_pruning_path`
- Thử nhiều giá trị `ccp_alpha`
- Chọn `ccp_alpha` tối ưu dựa trên điểm test

Kết quả (theo báo cáo):
- Accuracy tăng nhẹ (~0.2%)
- Cải thiện rõ nhất ở các lớp trung bình (đặc biệt lớp 5 và 6)
- Mô hình tổng quát tốt hơn, giảm nguy cơ overfitting

---

### Bước 7 — Hyperparameter Tuning (RandomizedSearchCV)
Dùng **RandomizedSearchCV** để tìm cấu hình tốt hơn, ví dụ:
- `max_depth`: 2 → 20  
- `min_samples_leaf`: 1 → 15  
- `min_samples_split`: 2 → 15  
- `criterion`: `gini` hoặc `entropy`  
- `splitter`: `best` hoặc `random`  
- Cross-validation: **cv=6**
- Scoring: `accuracy`
- `n_iter=100`

Kết quả (theo báo cáo):
- Baseline: **0.9029**
- Sau pruning: **0.9042**
- Sau RandomizedSearchCV: **0.9055**

---

## 4) Kết quả nổi bật (Highlights)
- Mô hình CART sau tối ưu đạt **~90.55% Accuracy**
- Các lớp chất lượng cực trị (rất thấp hoặc rất cao) có xu hướng dễ phân biệt hơn
- Nhóm lớp trung bình (đặc biệt 5 và 6) thường gây nhầm lẫn → đã được cải thiện sau pruning + tuning

Chi tiết đầy đủ về:
- confusion matrix,
- classification report theo từng lớp,
- phân tích thay đổi giữa baseline/pruning/tuning  
xem tại `wine_quality_report.pdf`.

---

## 5) Feature Importance (Giải thích mô hình)
Decision Tree có ưu điểm dễ diễn giải nhờ:
- Feature importance
- Rule-based splits (tương tự các nhánh if/else)

Notebook có phần trích xuất `feature_importances_` và trực quan hoá bằng bar chart để xác định các biến đóng góp lớn nhất cho quyết định dự đoán.

---

## 6) Tech Stack
- Python
- NumPy, Pandas
- Matplotlib, Seaborn
- Scikit-learn
- Imbalanced-learn (SMOTETomek)
- (Optional) Joblib (lưu model/scaler)

---

## 7) Cách chạy project (run locally)

### Bước 1: Tạo môi trường và cài thư viện
```
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS/Linux
source .venv/bin/activate

pip install -U pip
pip install numpy pandas matplotlib seaborn scikit-learn imbalanced-learn joblib jupyter
```
### Bước 2: Chạy notebook
```
jupiter notebook
```
Mở file `wine-quality.ipynb` và chạy lần lượt từ trên xuống.

---

## Bước 8: Tái lập kết quả (Reproducibility)
Để kết quả ổn định khi chạy lại, nên cố định random_state trong:
- Train/Test split (ví dụ: train_test_split(..., random_state=42, stratify=y))
- SMOTETomek (nếu có tham số seed/random_state)
- DecisionTreeClassifier (random_state=42)
- RandomizedSearchCV (random_state=42)

Ngoài ra, nên ghi rõ:
- tỷ lệ split (80/20),
- số fold CV (ví dụ cv=6),
- metric dùng để tối ưu (accuracy hoặc macro-F1),
- tập tham số (search space) và số lần thử n_iter.

---

## 9. Hạn chế và hướng phát triển
### Hạn chế
- Decision Tree dễ overfitting, cần pruning/tuning để tổng quát tốt.
- Dữ liệu mất cân bằng lớp (quality tập trung ở 5–6) làm mô hình dễ thiên lệch nếu chỉ tối ưu accuracy.
- Các lớp trung bình (5–6) thường gây nhầm lẫn, cần đánh giá thêm bằng macro-F1 hoặc confusion matrix theo lớp.

### Hướng phát triển đề xuất
- Thử các mô hình mạnh hơn: Random Forest, Gradient Boosting / XGBoost / LightGBM / CatBoost
- Tối ưu theo macro-F1 (phù hợp bài toán nhiều lớp mất cân bằng).
- Chuẩn hóa pipeline bằng sklearn.pipeline.Pipeline để tránh leakage (scale/SMOTE chỉ fit trên train).
- Thêm interpretability: permutation importance, partial dependence (nếu cần)
- Đóng gói demo: lưu model/scaler bằng joblib; xây UI đơn giản bằng Streamlit (nhập feature → dự đoán quality)

---

## 10) Tài liệu liên quan
- wine-quality.ipynb: toàn bộ code và thực nghiệm (EDA → preprocessing → modeling → evaluation)
- wine_quality_report.pdf: báo cáo phân tích insight, kết quả đánh giá, và so sánh baseline/pruning/tuning
- winequality-red.csv: dữ liệu đầu vào
