# Hướng dẫn chạy demo

Demo là một ứng dụng Streamlit (`app.py`) gồm hai trang: **Cửa hàng** (mô phỏng mua sắm, có chế độ thuyết trình) và
**Đánh giá** (số liệu test). Demo cần hai thứ:

| File | Có trong Git? | Tạo bằng |
|---|---|---|
| `artifacts/models.pkl` (~530 MB, mọi mô hình đã huấn luyện) | Không (quá lớn) | `src/build_artifacts.py` (mục 2) |
| `results/summary.json` (số liệu trang Đánh giá) | Có | `src/make_summary.py` (chỉ cần nếu chạy lại thí nghiệm) |

Nếu máy đã có `artifacts/models.pkl` thì chỉ cần làm mục 1 rồi nhảy sang mục 3.

## 1. Cài đặt môi trường

Dùng **Python 3.12**. Với Python 3.13/3.14, `gensim` không cài được.

```bash
git clone https://github.com/toantd181/recommender_system_ecommerce.git
cd recommender_system_ecommerce
git checkout duong-als-fixes

# cách 1: uv (nhanh, tự tải Python 3.12 nếu máy chưa có)
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt

# cách 2: venv thường (máy đã có python3.12)
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## 2. Dữ liệu và huấn luyện mô hình (chỉ làm một lần)

**Tải dữ liệu.** Tải bộ dữ liệu REES46 *eCommerce behavior data from multi category store* trên Kaggle, được file
`archive.zip` (chứa `2019-Oct.csv` và `2019-Nov.csv`). Đặt file ở thư mục gốc của repo; không cần giải nén.

**Lấy mẫu 5% người dùng.** Script đọc thẳng từ zip và lấy mẫu theo hash `user_id`, nên hai tháng giữ cùng một nhóm
người dùng:

```bash
mkdir -p data
.venv/bin/python src/make_sample.py archive.zip 2019-Nov.csv data/nov_u5.parquet --pct 5
.venv/bin/python src/make_sample.py archive.zip 2019-Oct.csv data/oct_u5.parquet --pct 5

# gộp tháng 10 + 11 (dùng cho luật mua kèm FP-Growth)
.venv/bin/python -c "import pandas as pd; pd.concat([pd.read_parquet('data/oct_u5.parquet'), pd.read_parquet('data/nov_u5.parquet')], ignore_index=True).to_parquet('data/octnov_u5.parquet', index=False)"
```

Kết quả đúng: `nov_u5` khoảng 3,39 triệu dòng, `oct_u5` khoảng 2,13 triệu dòng, `octnov_u5` khoảng 5,52 triệu dòng.

**Huấn luyện mọi mô hình** (ALS, content-based, bộ định tuyến, mô-đun nhắc lại, co-visitation click→mua, Item2Vec,
LightGBM re-ranker, FP-Growth). Tham số và luật định tuyến lấy từ các file `results/*.json` đã có trong Git:

```bash
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 .venv/bin/python src/build_artifacts.py \
    --nov data/nov_u5.parquet --octnov data/octnov_u5.parquet
# → artifacts/models.pkl, mất khoảng 5–10 phút; thêm --no-ltr để bỏ LightGBM và build nhanh hơn
```

## 3. Chạy demo

```bash
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 .venv/bin/streamlit run app.py --client.toolbarMode viewer
```

Sau đó mở trình duyệt:

| Đường dẫn | Nội dung |
|---|---|
| http://localhost:8501 | Trang Cửa hàng |
| http://localhost:8501/?present=1 | Chế độ thuyết trình 7 bước, có nút Trước / Tiếp |
| http://localhost:8501/?scene=5 | Mở thẳng trạng thái của bước 5 (bước 1–7), không hiện khung thuyết trình |
| http://localhost:8501/danh-gia | Trang Đánh giá |

Lần mở đầu tiên phải chờ vài giây để nạp `models.pkl`; sau đó mỗi gợi ý chỉ mất vài mili giây.
`--client.toolbarMode viewer` ẩn nút Deploy của Streamlit để màn hình gọn hơn khi trình chiếu.

## 4. Dùng demo khi thuyết trình

Chọn vai ở đầu trang Cửa hàng:

- **Khách vãng lai.** Bấm **Xem** trên một thẻ để ghi lượt xem vào phiên, các kệ gợi ý xếp lại ngay theo phiên
  (mặc định LightGBM re-ranker). Bấm 🛒 để thêm vào giỏ; cột giỏ hàng bên phải hiện gợi ý **Mua kèm** (FP-Growth)
  và nút **Mua ngay** (mô phỏng thanh toán, giỏ được làm trống).
- Nút **Xoá phiên + giỏ** ở góc trên bên phải xoá các sản phẩm đã xem và giỏ hàng nhưng giữ nguyên vai, nên dùng khi
  chuyển giữa các vai người dùng để mỗi vai bắt đầu từ trạng thái sạch.
- **Đăng ký thành viên với phiên này.** Khách trở thành *thành viên mới*, hồ sơ content-based dựng từ các sản phẩm vừa xem.
- **Thành viên cũ.** Chọn tài khoản nhiều / ít / chưa có lịch sử. Bộ định tuyến chọn mô-đun theo nhóm; nhãn tím trên
  thẻ là thứ hạng của sản phẩm trong từng mô hình thành phần (ALS, nội dung, thịnh hành, nhắc lại, co-vis click→mua).
- Khung **"Hệ thống đã làm gì"** cho biết nhóm người dùng → luật định tuyến → mô-đun → nguồn ứng viên, kèm thời gian chạy.

Chế độ thuyết trình đi lần lượt: khách chưa xem gì → khách có phiên → giỏ hàng → đăng ký → thành viên nhiều lịch sử →
ít lịch sử → trang Đánh giá. Mỗi bước tự đặt trạng thái và hiện ý chính kèm số liệu; giữa các bước vẫn bấm thử tự do được.

## 5. Cho người khác xem

**Cùng mạng LAN hoặc Wi-Fi:** cho server nghe trên mọi địa chỉ, rồi gửi địa chỉ *Network URL* mà Streamlit in ra
(dạng `http://192.168.x.x:8501`):

```bash
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 .venv/bin/streamlit run app.py --client.toolbarMode viewer --server.address 0.0.0.0
```

**Qua Internet:** dùng một đường hầm tạm, ví dụ `cloudflared tunnel --url http://localhost:8501`, rồi gửi link
`https://….trycloudflare.com` mà lệnh in ra. Ai có link cũng vào được, nên tắt đường hầm (Ctrl+C) khi xem xong.

## 6. Kiểm tra nhanh

```bash
PYTHONPATH=src .venv/bin/python -m pytest -q tests   # 27 test, khoảng 10 giây
```

## 7. Lỗi thường gặp

| Hiện tượng | Cách xử lý |
|---|---|
| `Port 8501 is not available` | Đã có một demo khác đang chạy: mở luôn http://localhost:8501, hoặc chạy thêm `--server.port 8502`. Muốn tắt server cũ: `pkill -f "streamlit run app.py"` |
| `FileNotFoundError: artifacts/models.pkl` | Chưa huấn luyện mô hình, làm mục 2 |
| Trang Đánh giá báo thiếu số liệu | Thiếu `results/summary.json`: `git checkout results/summary.json` hoặc chạy `.venv/bin/python src/make_summary.py` |
| `pip install` lỗi ở `gensim` | Đang dùng Python 3.13/3.14, tạo lại `.venv` bằng Python 3.12 (mục 1) |
| Huấn luyện chậm hoặc máy treo | Giữ `OPENBLAS_NUM_THREADS=1` (tránh xung đột luồng với ALS); đóng bớt ứng dụng khi build (đã build được trên máy 14 GB RAM với mẫu 5%) |
| Lần đầu mở trang rất lâu | Bình thường: đang nạp `models.pkl` (~530 MB); các lần sau nhanh |
