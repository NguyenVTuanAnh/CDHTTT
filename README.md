# Hệ thống gợi ý nhạc theo lịch sử nghe

Dự án xây dựng hệ thống gợi ý bài hát **dựa trên hành vi nghe nhạc** của người dùng (Collaborative Filtering), kèm giao diện demo đơn giản.

---

## 1. Tổng quan

- **Mục tiêu**: Gợi ý bài hát cho user dựa trên lịch sử nghe (user_id, song_id, play_count), không phụ thuộc nội dung bài hát (title, artist) để tính tương đồng.
- **Phương pháp chính**:
  - **User-User Collaborative Filtering**: Tìm user có thói quen nghe giống nhau → gợi ý bài họ nghe mà user hiện tại chưa nghe.
  - **Item-Item Collaborative Filtering**: “User nghe bài A cũng hay nghe bài B” → từ bài user đã nghe, tìm bài tương tự (theo nhóm user nghe) rồi gợi ý.
- **Bổ trợ**: Popularity-Based (bài phổ biến), Content-Based (TF-IDF + title/artist/album) — có trong notebook, không dùng trong demo UI.

---

## 2. Công nghệ sử dụng

| Công nghệ | Phiên bản gợi ý | Vai trò |
|-----------|------------------|--------|
| **Python** | 3.8+ | Ngôn ngữ lập trình |
| **pandas** | ≥1.3 | Đọc CSV, merge, pivot, xử lý DataFrame |
| **NumPy** | ≥1.20 | Tính toán số, mảng |
| **scikit-learn** | ≥1.0 | `cosine_similarity`, `TfidfVectorizer` (content-based) |
| **Streamlit** | ≥1.28 | Giao diện web demo (chọn user, xem bài đã nghe, gợi ý) |
| **Jupyter** | - | Notebook phân tích và thử nghiệm mô hình |

---

## 3. Kiến thức nền tảng

### 3.1 Collaborative Filtering (Lọc cộng tác)

- Gợi ý dựa trên **hành vi tương tác** (ai nghe/đánh giá cái gì), không bắt buộc dùng đặc trưng nội dung (metadata bài hát).
- **User-User**: Coi mỗi user là vector (play_count cho từng bài). User “giống nhau” nếu vector tương tự → gợi ý bài mà user tương tự đã nghe.
- **Item-Item**: Coi mỗi bài là vector (play_count từng user). Bài “giống nhau” nếu được cùng nhóm user nghe → gợi ý bài tương tự với những bài user đã nghe.

### 3.2 Ma trận User–Item / Item–User

- **User-Item** (hàng = user, cột = song): ô (u, s) = số lần user u nghe bài s (play_count). Dùng để tính độ tương đồng giữa các **user** (theo hàng).
- **Item-User** (hàng = song, cột = user): ô (s, u) = play_count. Dùng để tính độ tương đồng giữa các **bài hát** (theo hàng).

### 3.3 Cosine Similarity (Độ tương đồng cosine)

- Đo góc giữa hai vector: \(\cos(\theta) = \frac{A \cdot B}{\|A\| \|B\|}\). Giá trị từ -1 đến 1; càng gần 1 càng giống nhau.
- Dùng để: (1) tìm user tương đồng (User-User), (2) tìm bài tương đồng (Item-Item).

### 3.4 Cách tính điểm gợi ý

- **User-User**: Với từng bài chưa nghe, điểm = **trung bình play_count** của các user tương đồng (đã chuẩn hóa qua similarity nếu cần). User nghe nhiều bài đó thì ảnh hưởng mạnh hơn.
- **Item-Item**: Với từng bài chưa nghe s, điểm = \(\sum_{h \in \text{đã nghe}} \text{sim}(s, h) \times \text{play\_count}(h)\). Bài giống bài user thích và được nghe nhiều thì điểm cao.

---

## 4. Cấu trúc dự án

```
CDHTTT/
├── README.md              # File này — mô tả công nghệ, kiến thức, các bước
├── requirements.txt      # pandas, numpy, scikit-learn, streamlit
├── song_data.csv         # Thông tin bài hát (song_id, title, Release, Artist_name, year)
├── count_data.csv        # Tương tác (user_id, song_id, play_count)
├── app.ipynb             # Notebook: EDA, lọc dữ liệu, User-User, Item-Item, Popularity, Content-Based
├── demo_ui.py            # Ứng dụng Streamlit: chọn user → xem bài đã nghe → gợi ý thêm
├── create_sample_data.py # Script tạo dữ liệu mẫu (song_data, count_data)
└── add_more_data.py      # Script thêm bài hát / user vào CSV
```

---

## 5. Dữ liệu

### 5.1 `song_data.csv`

| Cột | Mô tả |
|-----|--------|
| song_id | ID duy nhất của bài hát |
| title | Tên bài hát |
| Release | Tên album phát hành |
| Artist_name | Tên nghệ sĩ |
| year | Năm phát hành |

### 5.2 `count_data.csv`

| Cột | Mô tả |
|-----|--------|
| user_id | ID duy nhất của người dùng |
| song_id | ID bài hát |
| play_count | Số lần nghe (càng cao càng thể hiện mức độ yêu thích) |

Dữ liệu mẫu trong repo: khoảng 50 user, 200 bài hát. Có thể mở rộng bằng `create_sample_data.py` và `add_more_data.py`.

---

## 6. Các bước thực hiện (pipeline)

### Bước 1: Chuẩn bị dữ liệu

1. Đọc `count_data.csv` và `song_data.csv`.
2. Merge hai bảng theo `song_id` (left join) để mỗi dòng có: user_id, song_id, play_count, title, Release, Artist_name, year.
3. Xử lý missing: điền "Unknown" cho title, Artist_name, Release nếu thiếu.
4. Loại bỏ trùng: `song_df.drop_duplicates(subset='song_id')` trước khi merge.

### Bước 2: Lọc dữ liệu (filter)

- Giữ **user** đã nghe **ít nhất 3 bài** (tránh user quá ít tương tác).
- Giữ **bài hát** được nghe bởi **ít nhất 3 user** (tránh bài quá lạ, khó gợi ý).
- Kết quả: `df_final` dùng cho toàn bộ mô hình và demo.

### Bước 3: Xây dựng metadata và ma trận

- **song_meta**: Bảng tra cứu `song_id` → `title`, `Artist_name` (dùng khi hiển thị gợi ý).
- **user_item_matrix**: Pivot từ `df_final`: index = user_id, columns = song_id, values = play_count, fillna(0).
- **item_user_matrix**: Pivot tương tự với index = song_id, columns = user_id.

### Bước 4: User-User Collaborative Filtering

1. Tính **user_sim**: `cosine_similarity(user_item_matrix)` → ma trận similarity giữa các user.
2. Với user đích: lấy top-k user tương đồng nhất (bỏ chính user đó).
3. Lấy danh sách bài user đích **chưa nghe** (play_count = 0).
4. Với mỗi bài chưa nghe: điểm = **trung bình play_count** của k user tương đồng.
5. Sắp xếp theo điểm, lấy top-n bài → merge với `song_meta` để có title, Artist_name.

### Bước 5: Item-Item Collaborative Filtering

1. Tính **item_sim**: `cosine_similarity(item_user_matrix)` → ma trận similarity giữa các bài.
2. Với user đích: lấy danh sách bài **đã nghe** (và play_count từng bài).
3. Với mỗi bài **chưa nghe**: điểm = \(\sum_{\text{h đã nghe}} \text{sim}(s, h) \times \text{play\_count}(h)\).
4. Sắp xếp theo điểm, lấy top-n → merge với `song_meta` để hiển thị.

### Bước 6: Giao diện demo (Streamlit)

1. Load dữ liệu và xây ma trận (dùng `@st.cache_data` để cache).
2. **Chọn User ID**: dropdown từ danh sách user trong `df_final`.
3. **Hiển thị bài đã nghe**: lọc `df_final[user_id == ...]`, hiển thị title, Artist_name, play_count.
4. **Nút “Gợi ý thêm bài hát”**: gọi hàm User-User hoặc Item-Item (tùy chọn), trả về DataFrame song_id, title, Artist_name, score.
5. Hiển thị bảng gợi ý (chỉ bài chưa nghe).

---

## 7. Cách chạy

### Yêu cầu

- Python 3.8 trở lên.
- Các thư viện trong `requirements.txt`.

### Cài đặt

```bash
cd CDHTTT
pip install -r requirements.txt
```

### Chạy Notebook (phân tích & thử nghiệm)

```bash
jupyter notebook app.ipynb
```

Hoặc mở `app.ipynb` trong VS Code / Cursor và chạy từng cell.

### Chạy giao diện demo

```bash
cd CDHTTT
streamlit run demo_ui.py
```

Mở trình duyệt theo địa chỉ hiển thị (ví dụ `http://localhost:8501`). Thao tác: chọn User ID → xem bài đã nghe → chọn số bài gợi ý và phương pháp (User-User / Item-Item) → bấm **Gợi ý thêm bài hát** → xem bảng kết quả.

---

## 8. Tóm tắt công nghệ & kiến thức

- **Công nghệ**: Python, pandas, NumPy, scikit-learn (cosine_similarity, TF-IDF), Streamlit, Jupyter.
- **Kiến thức**: Collaborative Filtering (User-User, Item-Item), ma trận User-Item / Item-User, Cosine Similarity, xử lý và lọc dữ liệu, pivot table, gợi ý theo play_count.
- **Các bước**: Load & merge dữ liệu → Lọc user/song → Pivot ma trận → Tính similarity → Tính điểm gợi ý (User-User / Item-Item) → Hiển thị trong Streamlit.

Nếu bạn mở rộng dữ liệu (thêm user/bài) hoặc thêm phương pháp (Popularity, Content-Based) vào UI, có thể bổ sung vào README theo cùng cấu trúc trên.
