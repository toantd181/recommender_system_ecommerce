# Tổng hợp kết quả – Nhóm 7 (IT4613), hệ gợi ý lai trên REES46, tháng 11/2019

Tất cả số liệu lấy từ các file trong `results/` (đường dẫn ghi ở từng mục). Chia dữ liệu theo thời gian: **validation 17–23/11**
(chọn mô-đun, trọng số), **test 24–30/11** (chạy một lần). Chỉ số: HitRate@10 (hit@10) và NDCG@10, khoảng tin cậy 95% bootstrap;
so sánh giữa hai hệ dùng bootstrap ghép cặp.

## 0. Phạm vi dữ liệu của từng kết quả

| Phần | Dữ liệu | Ghi chú |
|---|---|---|
| Người dùng có / chưa có lịch sử (router, nhắc lại) | **Cả tháng 11**: 67.501.979 sự kiện, 3.696.117 người dùng | train 55,75 triệu sự kiện trước 24/11, test 203.462 người dùng |
| Khách (theo phiên), mua kèm (FP-Growth), chưa có lịch sử | **Mẫu 5% người dùng** (3,39 triệu sự kiện) | chưa chạy cả tháng |
| Tinh chỉnh ALS / content-based | Mẫu 5% | cấu hình giữ nguyên khi chạy cả tháng (`results/router.json`) |

Dữ liệu **không có cờ đăng nhập**: "khách" được suy ra từ `user_id` chưa từng xuất hiện trước đó (`src/visitor_type.py`).

## Các phương pháp đã dùng

### Mô hình gợi ý

| Phương pháp | Dùng cho | Cách hoạt động | Tham số chính | Mã nguồn |
|---|---|---|---|---|
| Thịnh hành 7 ngày (`PopularRecent`) | đối chứng; nhóm chưa có lịch sử | xếp sản phẩm theo số tương tác trong 7 ngày gần nhất | cửa sổ 7 ngày | `baselines.py` |
| Phổ biến theo danh mục (`PopularByCategory`) | đối chứng | sản phẩm phổ biến trong danh mục người dùng đã quan tâm; nhóm chưa lịch sử rơi về thịnh hành | cửa sổ 7 ngày | `baselines.py` |
| ALS cho phản hồi ngầm | thành viên có lịch sử | phân rã ma trận người dùng × sản phẩm; rating = log(1 + min(Σview, 3) + Σcart/purchase), trọng số view 1 / cart 3 / purchase 5, giảm theo tuổi sự kiện | 128 chiều, điều chuẩn 0,2, α = 20 (độ tin cậy c = 1 + α·r), bán rã 7 ngày, sản phẩm < 3 sự kiện bị bỏ, không lọc sản phẩm đã xem | `als.py`, `run_als.py` |
| Theo nội dung (`ContentBased`) | thành viên mới / ít lịch sử | vector one-hot (danh mục \| thương hiệu \| nhóm giá) chuẩn hoá L2; hồ sơ người dùng = tổng vector sản phẩm; điểm = cosine + β·độ phổ biến | trọng số thương hiệu 1,0, giá 0,5 (10 khoảng log giá), β = 1, 5.000 sản phẩm phổ biến 7 ngày | `content_based.py` |
| Kết hợp thứ hạng (`RankFusion`) | ghép các mô-đun | điểm = Σ w_m / (10 + hạng_m), mỗi mô-đun đóng góp 50 sản phẩm đầu | c = 10, độ sâu 50, trọng số chọn trên validation | `router.py` |
| Bộ định tuyến (`HybridRouter`) | chọn mô-đun theo nhóm | nhóm theo số sự kiện trước tuần test: chưa có (0) / ít (1–4) / nhiều (≥5); mỗi nhóm một mô-đun chọn bằng ndcg@10 trên validation | ngưỡng nhiều lịch sử = 5 | `router.py`, `run_router*.py` |
| **Nhắc lại** (`RepeatModel`) | thành viên có lịch sử | xếp sản phẩm người dùng đã chạm (31 ngày gần nhất) theo P(cart/purchase lại trong 7 ngày \| loại sự kiện mạnh nhất, nhóm độ mới); bảng xác suất học trong tập huấn luyện (cặp tính đến T−7 ngày, nhãn 7 ngày cuối), làm mượt về tỉ lệ nền; đưa vào RankFusion như một thành viên | 5 nhóm độ mới [0,1) [1,3) [3,7) [7,14) [14,31) ngày; tiên nghiệm 100; 30 sản phẩm / người dùng; trọng số 2 (ít LS), 3 (nhiều LS) | `timetype.py`, `run_timetype.py` |
| **Co-visitation tách loại sự kiện** (`TypedCoVisit`, kiểu OTTO) | thành viên có lịch sử (sản phẩm mới) | cặp click→mua: A (sự kiện bất kỳ) và B (cart/purchase) của cùng người dùng trong 24 giờ, ≤ 20 bước, nhân hệ số độ mới 1→4; truy vấn = sản phẩm 31 ngày gần nhất, trọng số loại × 0,5^(tuổi/3 ngày); bỏ sản phẩm đã tương tác; một thành viên nữa của RankFusion | 40 láng giềng / sản phẩm, chuẩn hoá tổng 1; 40 sản phẩm truy vấn; trọng số 1 (ít LS), 2 (nhiều LS); ma trận mua→mua (14 ngày) không dùng vì kém hơn trên validation | `typed_covis.py`, `run_typed_covis.py` |
| `RecentIntent` (chỉ thử trên mẫu 5%) | thành viên có lịch sử | co-visitation từ các sự kiện gần nhất, trọng số = trọng số loại sự kiện × 0,5^(tuổi/3 ngày) | 14 ngày, 8 sự kiện cuối | `timetype.py` |
| Co-visitation | khách (theo phiên) | đếm cặp sản phẩm cách nhau ≤ 3 bước trong phiên, phiên gần đây nặng hơn; truy vấn từ sản phẩm gần nhất | cửa sổ 3, giảm 0,7 / bước, 3 sản phẩm cuối, 50 láng giềng, có trọng số thời gian | `item2vec.py` |
| Item2Vec | khách (theo phiên) | Word2Vec trên chuỗi sản phẩm của phiên, thêm token danh mục và thương hiệu | 64 chiều; truy vấn 5 sản phẩm cuối; hybrid dành 2 chỗ cho Item2Vec | `item2vec.py` |
| LightGBM xếp hạng lại | khách (theo phiên) | LambdaRank xếp lại ứng viên (30 co-visitation + 30 Item2Vec + 10 xem lại) bằng 14 đặc trưng: hạng/điểm co-visitation, độ tương đồng/hạng Item2Vec, xem lại, số bước kể từ lần xem, cùng danh mục, cùng thương hiệu, tỉ lệ giá, độ phổ biến, tỉ lệ thêm giỏ, độ dài phiên, số ứng viên | học từ 72.552 truy vấn tuần validation; candidate recall 0,527 | `ltr_session.py` |
| LightGBM gộp tín hiệu (chỉ offline, mẫu 5%) | khách (theo phiên) | như trên, thêm ứng viên ALS (top-10 người dùng + 10 láng giềng sản phẩm cuối) và 21 đặc trưng mới (tổng 35): ALS (5), loại sự kiện (4), thời điểm (8), ý định phiên (4) | học từ toàn bộ 81.043 phiên validation (chỉ giữ truy vấn có nhãn trong ứng viên); 500 cây, 63 lá | `ltr_plus.py`, `ltr_als.py`, `ltr_ev_time.py` |
| FP-Growth (mua kèm) | giỏ hàng | luật kết hợp trên giỏ (sản phẩm thêm giỏ/mua cùng phiên); thứ tự: luật theo sản phẩm → phổ biến cùng danh mục → luật theo danh mục → thịnh hành | mlxtend; cấu hình cuối: ngưỡng đếm 2, luật khai thác từ tháng 10–11 | `fbt.py`, `run_fbt.py` |

### Phương pháp đánh giá và thống kê

| Thành phần | Nội dung |
|---|---|
| Chia dữ liệu | theo thời gian: huấn luyện trước 17/11, validation 17–23/11 (chọn siêu tham số, mô-đun, trọng số), test 24–30/11 chạy **một lần** sau khi huấn luyện lại trên dữ liệu trước 24/11 |
| Nhãn dương | sản phẩm được thêm giỏ hoặc mua trong tuần đánh giá |
| Độ đo | HitRate@10 (có ít nhất một sản phẩm đúng trong top-10), NDCG@10 (chuẩn hoá theo số nhãn, tối đa 10) |
| Giao thức chuẩn | nhãn gồm cả sản phẩm người dùng đã tương tác trước đó |
| Giao thức "chỉ sản phẩm mới" | loại sản phẩm đã tương tác khỏi cả nhãn lẫn danh sách gợi ý, danh sách bổ sung cho đủ 10 (đo khả năng khám phá) |
| Nhóm người dùng | theo số sự kiện trước tuần đánh giá (0 / 1–4 / ≥5); "khách" = phiên mà `user_id` chưa từng xuất hiện (`visitor_type.py`) |
| Khoảng tin cậy | bootstrap 95%, gom theo phiên khi các truy vấn tương quan |
| So sánh hai hệ | bootstrap ghép cặp trên cùng người dùng: Δ, CI, p |
| Leave-one-out (giỏ hàng) | bỏ một sản phẩm khỏi giỏ, kiểm tra hệ có gợi ý lại được nó không |
| Truy vấn theo phiên | mọi tiền tố của 20.000 phiên test → sản phẩm kế tiếp (89.460 truy vấn) |
| Chạy cả tháng trên 14 GB RAM | mã hoá từ điển cột chuỗi, băm `user_session`, cắt theo vị trí thời gian, gom theo khối (ALS, nhắc lại, phổ biến theo danh mục, chấm điểm), hai giai đoạn ở hai tiến trình riêng |

### Mô-đun được chọn cho từng nhóm (cả tháng 11, trên validation)

| Nhóm | Theo giao thức chuẩn | Theo giao thức "chỉ sản phẩm mới" | + nhắc lại (trọng số) |
|---|---|---|---|
| Chưa có lịch sử | thịnh hành 7 ngày | thịnh hành 7 ngày | không |
| Ít lịch sử (1–4) | ALS + content (1 : 1) | ALS + thịnh hành (1 : 1) | 2 |
| Nhiều lịch sử (≥5) | ALS ×2 + content | ALS + content + thịnh hành (1 : 1 : 1) | 3 |

Nhóm chưa có lịch sử nhưng đã xem sản phẩm trong phiên: demo dùng gợi ý theo phiên (co-visitation) thay cho thịnh hành (mục 4).

## 1. Người dùng có lịch sử – cả tháng 11 (n = 203.462)

Nhóm theo số sự kiện trước tuần test: chưa có lịch sử (0, 66.435 người), ít (1–4, 23.147), nhiều (≥5, 113.880).

### 1.1 Bộ định tuyến so với đối chứng, giao thức chuẩn (`results/full_users.txt`)

| Hệ | hit@10 [CI 95%] | NDCG@10 | chưa lịch sử | ít | nhiều |
|---|---|---|---|---|---|
| Router (chọn theo giao thức chuẩn) | 0,2623 [0,2604; 0,2642] | 0,1428 | 0,192 | 0,215 | 0,313 |
| Router (chọn theo "sản phẩm mới") | 0,2632 [0,2614; 0,2651] | 0,1389 | 0,192 | 0,242 | 0,309 |
| ALS | 0,2540 | 0,1367 | 0,192 | 0,197 | 0,302 |
| Content-based | 0,2343 | 0,1255 | 0,192 | 0,200 | 0,266 |
| Phổ biến theo danh mục | 0,1877 | 0,0926 | 0,192 | 0,165 | 0,190 |
| Thịnh hành 7 ngày | 0,1730 | 0,0804 | 0,192 | 0,175 | 0,162 |

- Router (std) hơn ALS +0,0083 và hơn phổ biến theo danh mục +0,0745 (p < 0,001). Hơn ALS chỉ khoảng 0,01: ALS là phần chính.
- Mô-đun được chọn trên validation: *chưa lịch sử* → thịnh hành 7 ngày; *ít lịch sử* → ALS + xu hướng (giao thức sản phẩm mới) hoặc ALS + content (giao thức chuẩn);
  *nhiều lịch sử* → ALS + content + xu hướng (hoặc ALS×2 + content).

### 1.2 Chỉ tính sản phẩm chưa từng tương tác (n = 168.370)

Bỏ các sản phẩm người dùng đã tương tác khỏi cả nhãn và danh sách gợi ý. Trên mẫu 5%, 58% lần router đoán đúng là sản phẩm cũ.

| Hệ | hit@10 | NDCG@10 |
|---|---|---|
| **Router (chọn theo sản phẩm mới)** | **0,1754** | 0,0846 |
| Router (chọn theo giao thức chuẩn) | 0,1572 | 0,0773 |
| Thịnh hành 7 ngày | 0,1529 | 0,0724 |
| ALS | 0,1484 | 0,0726 |

- Router mới − router cũ: **+0,0182** [+0,0171; +0,0192]; Router mới − thịnh hành: +0,0225; router cũ − thịnh hành chỉ +0,0043 (p < 0,001).
- Giao thức chuẩn: Router mới − router cũ chỉ +0,0010 (p = 0,02). Chọn lại mô-đun giúp phần sản phẩm mới mà gần như không mất ở giao thức chuẩn.

## 2. Dùng loại sự kiện và thời điểm: mô-đun nhắc lại (`src/timetype.py`)

**Động cơ** (đo trên mẫu 5%, nhãn test so với sự kiện trước đó trên cùng sản phẩm): xác suất quay lại cart/purchase sau chỉ view 0,12%, sau cart chưa mua 1,38%,
sau purchase 2,64%; sự kiện cách < 1 ngày 1,29% so với 0,06% khi cách 14–31 ngày. Sản phẩm mà người dùng sẽ cart/mua trong test: 80,3% chưa từng thấy,
10,5% chỉ từng view, 5,1% đã mua, 4,0% đã cart chưa mua.

**Mô-đun**:
- `RepeatModel`: xếp sản phẩm người dùng đã chạm theo P(quay lại trong 7 ngày | loại sự kiện mạnh nhất, độ mới). Bảng xác suất học bên trong tập train (cặp tính đến T−7 ngày, nhãn 7 ngày cuối), làm mượt về tỉ lệ nền. Hợp nhất với module nền bằng rank fusion.
- `RecentIntent`: co-visitation từ các sự kiện gần nhất, trọng số theo loại và tuổi sự kiện. Chỉ thử trên mẫu 5%; không đưa vào bản cả tháng (co-visitation Python thuần quá nặng, đóng góp nhỏ).

### 2.1 Cả tháng 11 (`results/timetype_full.{txt,json}`, trọng số validation: ít lịch sử 2, nhiều lịch sử 3)

| hit@10 | Router cũ | + nhắc lại | Chênh lệch |
|---|---|---|---|
| Tất cả (giao thức chuẩn, n = 203.462) | 0,2632 | **0,3176** [0,3156; 0,3195] | **+0,0543** [+0,0528; +0,0557], p < 0,001 |
| Nhiều lịch sử | 0,3092 | 0,4010 | |
| Ít lịch sử | 0,2417 | 0,2676 | |
| Chưa lịch sử | 0,1919 | 0,1919 | 0 |
| Chỉ sản phẩm mới (n = 168.370) | 0,1754 | 0,1754 | 0 |

NDCG@10 (chuẩn): 0,1389 → 0,1846 (+0,0457). Chỉ riêng `RepeatModel`: hit@10 0,2166 (nhiều lịch sử 0,360, ít lịch sử 0,133).

### 2.2 Co-visitation tách loại sự kiện, cả tháng 11 (`results/typed_covis_full.{txt,json}`)

Thêm `TypedCoVisit` vào router + nhắc lại. Quy tắc chọn (đặt trước): ndcg@10 "chỉ sản phẩm mới" cao nhất trên validation, với ndcg@10 chuẩn không giảm quá 0,002. Chọn: trọng số 1 (ít lịch sử), 2 (nhiều lịch sử).

| hit@10 (test) | Router + nhắc lại | + co-vis tách loại | Chênh lệch |
|---|---|---|---|
| Chỉ sản phẩm mới (n = 168.370) | 0,1754 | **0,1887** [0,1868; 0,1904] | **+0,0133** [+0,0124; +0,0143], p < 0,001 |
| — nhiều lịch sử | 0,1615 | 0,1859 | |
| — ít lịch sử | 0,1764 | 0,1892 | |
| Chuẩn (n = 203.462) | 0,3176 | **0,3236** [0,3216; 0,3256] | **+0,0060** [+0,0052; +0,0068], p < 0,001 |
| — nhiều lịch sử | 0,4010 | 0,4104 | |
| — ít lịch sử | 0,2676 | 0,2745 | |

NDCG@10: chuẩn 0,1846 → 0,1872 (+0,0025); sản phẩm mới 0,0846 → 0,0926 (+0,0080). Chỉ riêng `TypedCoVisit`: chuẩn 0,0903, sản phẩm mới 0,1091 (nhiều lịch sử 0,1830).
Mẫu 5% (`results/typed_covis.*`, chọn trong click→mua / RecentIntent / cả hai): sản phẩm mới +0,0066 (p < 0,001), chuẩn +0,0012 (p = 0,20).
Với sản phẩm chưa từng tương tác, router giờ hơn thịnh hành +0,036 (trước đó +0,0225).

### 2.3 Mẫu 5% (đối chiếu)

| Cấu hình | Chuẩn: router cũ → mới | Chỉ sản phẩm mới |
|---|---|---|
| Lưới trọng số 0–2 + RecentIntent (`timetype.*`) | 0,2572 → 0,3097 (+0,0525) | 0,1705 → 0,1692 (−0,0013) |
| Lưới trọng số 0–4 (`timetype_grid.*`) | 0,2572 → 0,3090 (+0,0518) | 0,1705 → 0,1692 |
| Chọn trọng số theo "sản phẩm mới" (`timetype_selnew.*`) | 0,2572 → 0,2531 (−0,0041) | 0,1705 → 0,1726 (+0,0021, p = 0,074, không có ý nghĩa) |

**Kết luận**: mức tăng đến từ dự đoán sản phẩm người dùng sẽ **quay lại**; nó không cải thiện việc khám phá sản phẩm mới. Trọng số repeat bão hòa ở 2–3.

## 3. Khách (chỉ có phiên) – mẫu 5%, dự đoán sản phẩm tiếp theo (`results/ltr_session.txt`)

89.460 truy vấn từ 20.000 phiên test.

| Hệ | hit@10 [CI 95%] |
|---|---|
| Co-visitation (chọn trên validation, có trọng số thời gian) | 0,2615 [0,2570; 0,2662] |
| Co-visitation → Item2Vec | 0,2764 |
| + 3 sản phẩm xem lại lên đầu | 0,3151 |
| **LightGBM re-ranker (14 đặc trưng)** | **0,3446** [0,3392; 0,3496] |

- LightGBM − co-visitation: **+0,0827** (p < 0,001). Ứng viên bao phủ 0,527 nhãn, đây là trần của mọi bộ xếp hạng lại.
- Đặc trưng quan trọng nhất: `steps_back` (0,217), `cv_rank` (0,151), `cv_score_rel` (0,151).

**Thêm loại sự kiện và thời điểm vào LightGBM** (`src/ltr_ev_time.py`, `results/ltr_ev_time.txt`): cùng 89.460 truy vấn, ranker học trên tuần validation.

| Cấu hình | hit@10 [CI 95%] | So với 14 đặc trưng |
|---|---|---|
| 14 đặc trưng (chạy lại) | 0,3436 [0,3382; 0,3485] | — |
| + loại sự kiện (`last_w`, `max_w`, `n_cart`, `cand_w`) | 0,3451 [0,3400; 0,3501] | +0,0016 [+0,0006; +0,0025], p = 0,001 |
| + thời điểm (`dt_last`, `sess_age`, `hour`, `pop_7d`, `cart_rate_7d`, `trend`, `item_age`, `days_unseen`) | 0,3445 [0,3394; 0,3494] | +0,0009 [−0,0007; +0,0023], p = 0,12 |
| + cả hai | **0,3459** [0,3407; 0,3511] | **+0,0023** [+0,0011; +0,0038], p < 0,001 |

- Có ý nghĩa thống kê nhưng nhỏ (≈ 0,7% tương đối). Khác với nhóm có lịch sử (mục 2), trong một phiên loại sự kiện và thời điểm gần như không thêm thông tin so với `steps_back`.
- Bản 14 đặc trưng chạy lại cho 0,3436 thay vì 0,3446 do môi trường mới (Python 3.12, gói cài lại); một seed.
- **Mở rộng ứng viên** (`src/ltr_candidates.py`, mẫu nhỏ 6.000 / 8.000 phiên): tăng từ 30/30/10 lên 100/100/10 nâng candidate recall 0,528 → 0,659 nhưng hit@10 chỉ 0,3384 → 0,3398 (+0,0013, p = 0,094). Giới hạn hiện tại nằm ở bộ xếp hạng, không chỉ ở tập ứng viên.
**Thêm ALS cho nhánh phiên** (`src/ltr_als.py`, `results/ltr_als.txt`): phiên của khách vẫn thường thuộc một user_id đã có lịch sử trước tuần test (71,7% phiên test, 73,4% truy vấn). ALS (cấu hình của `results/router.json`) được dùng theo hai cách: 5 đặc trưng (`als_u` điểm người dùng–ứng viên, `als_u_rank`, `als_i` tương đồng ALS giữa ứng viên và sản phẩm vừa xem, `user_known`, `log_hist`) và thêm ứng viên (top-10 ALS của người dùng, 10 láng giềng ALS của sản phẩm cuối). Ứng viên mới nâng candidate recall 0,527 → 0,547.

| Cấu hình (ranker học trên 15.000 phiên validation) | hit@10 [CI 95%] | So với 14 đặc trưng |
|---|---|---|
| 14 đặc trưng | 0,3443 [0,3391; 0,3493] | — |
| + đặc trưng ALS | 0,3481 [0,3431; 0,3530] | +0,0038 [+0,0026; +0,0051], p < 0,001 |
| + đặc trưng ALS + ứng viên ALS | 0,3497 [0,3446; 0,3547] | +0,0055 [+0,0041; +0,0069], p < 0,001 |

**Gộp mọi tín hiệu và tăng dữ liệu huấn luyện** (`src/ltr_plus.py`): 14 đặc trưng + ALS + loại sự kiện + thời điểm + 4 đặc trưng ý định phiên (`cat_share`, `brand_share` tỉ lệ phiên cùng danh mục / thương hiệu với ứng viên, `cat_last2`, `price_vs_sess` giá so với giá trung bình phiên). Cùng 89.460 truy vấn test; so sánh ghép cặp với bản 14 đặc trưng của cùng lần chạy.

| Cấu hình | hit@10 [CI 95%] | So với 14 đặc trưng, 15k phiên |
|---|---|---|
| 14 đặc trưng, 15k phiên | 0,3448 [0,3396; 0,3497] | — |
| Mọi tín hiệu, 15k phiên | 0,3512 [0,3462; 0,3563] | +0,0064 [+0,0047; +0,0082] |
| Mọi tín hiệu trừ ý định phiên, 15k | 0,3501 [0,3450; 0,3550] | +0,0053 [+0,0037; +0,0069] |
| Mọi tín hiệu, 45k phiên | 0,3559 [0,3508; 0,3609] | +0,0111 [+0,0094; +0,0128] |
| Mọi tín hiệu, 45k, cây lớn hơn (127 lá, tối đa 2.000 cây) | 0,3559 [0,3507; 0,3610] | +0,0110 [+0,0093; +0,0128] |
| **Mọi tín hiệu, toàn bộ 81.043 phiên validation** | **0,3562** [0,3510; 0,3615] | **+0,0129** [+0,0110; +0,0147] |
| Mọi tín hiệu, 81k, tối đa 1.500 cây | 0,3563 [0,3510; 0,3613] | so với 500 cây: −0,0002 [−0,0011; +0,0006], p = 0,70 |

(`results/ltr_plus.txt` cho bốn dòng 15k/45k; `results/ltr_plus_all.txt` và `results/ltr_plus_trees.txt` cho dòng 81k, trong hai lần chạy đó bản 14 đặc trưng được 0,3433 vì lấy ngẫu nhiên 15k phiên khác.)

- Kết quả tốt nhất của nhánh phiên: **hit@10 ≈ 0,356** (hai lần huấn luyện 81k cho 0,3562 và 0,3565 do LightGBM đa luồng không tất định), hơn bản 14 đặc trưng +0,013 và hơn co-visitation khoảng +0,095.
- Đóng góp chính: ALS (đặc trưng `als_i` đứng thứ 4 về gain, 0,065) và số phiên huấn luyện (15k → 45k: +0,0047; 45k → 81k: +0,001). Ý định phiên chỉ +0,0011 [−0,0001; +0,0024], p = 0,035. Cây lớn hơn hoặc nhiều cây hơn không giúp.
- Đặc trưng quan trọng nhất (81k): `steps_back` 0,183, `cv_score_rel` 0,147, `cv_rank` 0,112, `als_i` 0,065, `revisit` 0,064.
- Nhánh phiên đã bão hoà ở khoảng 0,356; trần là candidate recall 0,547 (46% truy vấn không có sản phẩm đúng trong tập ứng viên).
- Demo vẫn dùng bản 14 đặc trưng (`SessionLTR`); bản gộp tín hiệu chỉ có trong thí nghiệm offline.
- **Đặc trưng tách loại sự kiện** (`src/ltr_typed.py`, `results/ltr_typed.*`): thêm co-visitation click→mua, mua→mua (từ 5 sản phẩm cuối của phiên) và độ tương đồng Item2Vec có token loại sự kiện (`e:cart`, `e:purchase`) vào bản 35 đặc trưng, 81k phiên: 0,3569 → 0,3577, +0,0008 [−0,0003; +0,0019], p = 0,08, không có ý nghĩa. Gain: `tc_c2b` 0,018, `i2v_ev` 0,018, `tc_b2b` 0,000.
- Theo loại phiên (`results/visitor_type.txt`): 16,3% phiên là lần đầu ghé. LightGBM đạt 0,353 trên phiên lần đầu và 0,343 trên phiên quay lại; LightGBM − co-visitation +0,076 và +0,084.

## 4. Người dùng chưa có lịch sử nhưng có xem sản phẩm – mẫu 5% (`results/unseen.txt`)

Truy vấn = sản phẩm đã xem trong tuần test trước lần thêm giỏ đầu; nhãn = sản phẩm thêm giỏ/mua từ đó.

| Chỉ sản phẩm mới (n = 672) | hit@10 [CI 95%] |
|---|---|
| Thịnh hành (router hiện tại) | 0,1845 [0,1577; 0,2158] |
| Co-visitation | 0,3795 [0,3452; 0,4196] |
| LightGBM re-ranker | 0,4048 [0,3720; 0,4420] |

- Co-visitation − thịnh hành: +0,195 [+0,156; +0,234], p < 0,001 (gấp khoảng 2 lần). Cỡ mẫu nhỏ (672 người).
- Với mọi nhãn (n = 3.393), đưa 3 sản phẩm vừa xem lên đầu đạt 0,993: đúng nhưng hiển nhiên, nên demo tách riêng hàng "Xem lại".

## 5. Mua kèm theo giỏ hàng (FP-Growth) – mẫu 5%

Leave-one-out trên 1.833 giỏ của tuần test (4.242 truy vấn), `results/experiments.txt` mục 2c. Cấu hình chọn trên validation: ngưỡng đếm 2, luật khai thác từ tháng 10–11 (3.323 luật theo sản phẩm), thứ tự "luật theo sản phẩm → phổ biến cùng danh mục → luật theo danh mục".

| Hệ | hit@10 [CI 95%] |
|---|---|
| **FP-Growth (phổ biến cùng danh mục trước luật danh mục)** | **0,3121** [0,2934; 0,3314] |
| Phổ biến cùng danh mục | 0,2482 [0,2295; 0,2649] |
| FP-Growth (luật danh mục trước) | 0,2315 [0,2144; 0,2514] |
| Phổ biến toàn cục | 0,1346 [0,1210; 0,1507] |

- FP-Growth − phổ biến cùng danh mục: **+0,0639** [+0,0529; +0,0765], p < 0,001 (+26% tương đối).
- Chỉ dùng lịch sử tháng 11 cho 0,308 so với 0,247 (con số đang ghi trên slide); thêm tháng 10 tăng không đáng kể trên test (0,312).
- Các số 0,2557 / 0,2697 ghi trước đây ở mục này là số trên **validation** (ngưỡng 3), không phải test.
- 98,3% gợi ý của FP-Growth cùng danh mục với sản phẩm truy vấn, trong khi giỏ thật chỉ 66,6%: hệ thiên về sản phẩm thay thế hơn sản phẩm bổ sung.

## 6. Hạn chế và lưu ý khi báo cáo

- Đánh giá offline trên một tuần, chưa có A/B test; sản phẩm chưa tương tác bị coi là không phù hợp nên điểm có thể thấp hơn thực tế.
- Phần khách, mua kèm và chưa-có-lịch-sử chỉ chạy trên mẫu 5%; không trình bày như kết quả cả tháng.
- Thiên lệch độ phổ biến: khoảng 90% gợi ý thuộc 1% sản phẩm phổ biến nhất; độ phủ danh mục khoảng 2,6%.
- Phần lớn lợi thế của nhóm có lịch sử đến từ gợi ý lại sản phẩm đã biết; với sản phẩm chưa từng tương tác, router chỉ hơn thịnh hành +0,0225 và mô-đun nhắc lại không cải thiện phần này; thêm co-visitation tách loại sự kiện nâng lên +0,036 (hit@10 0,189).
- Nhóm chưa có lịch sử: phần "sản phẩm mới" dựa trên 672 người dùng.
- Không có tên / ảnh sản phẩm; demo hiển thị thương hiệu và danh mục.
- Nhánh phiên bão hoà ở hit@10 ≈ 0,356: thêm đặc trưng, ứng viên, dữ liệu hay mô hình lớn hơn đều tăng ≤ 0,0013 ở bước cuối; demo chưa dùng bản gộp tín hiệu.

## 7. Tái lập

```bash
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python src/run_full.py --nov data/nov_full.parquet --out results/full_users      # §1
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python src/run_timetype.py --nov data/nov_full.parquet \
    --routing results/full_users.json --no-intent --stage 1 --out results/timetype_full                               # §2.1 (rồi --stage 2)
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python src/run_typed_covis.py --nov data/nov_full.parquet \
    --routing results/full_users.json --members typed --w-repeat 2,3 --out results/typed_covis_full                   # §2.2 (~50 phút)
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python src/run_typed_covis.py                                                   # §2.2, mẫu 5%
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python src/run_timetype.py                                                      # §2.3, mẫu 5%
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python src/run_visitor_type.py ; python src/run_unseen.py                       # §3, §4
PYTHONPATH=src python src/experiments.py                                   # §5 (và cấu hình co-visitation cho §3)
PYTHONPATH=src python src/ltr_ev_time.py data/nov_u5.parquet               # §3, loại sự kiện + thời điểm cho LightGBM
PYTHONPATH=src python src/ltr_candidates.py data/nov_u5.parquet            # §3, mở rộng ứng viên
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python src/ltr_als.py data/nov_u5.parquet   # §3, ALS cho nhánh phiên
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python src/ltr_plus.py data/nov_u5.parquet  # §3, gộp tín hiệu, 15k/45k
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python src/ltr_plus.py data/nov_u5.parquet --pos-only --train-sessions 100000 \
    --configs "all signals, 81k;all signals, 81k, 1500 trees" --out results/ltr_plus_trees.json            # §3, 81k (~9 GB RAM)
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python src/ltr_typed.py data/nov_u5.parquet  # §3, đặc trưng tách loại (dùng cache của ltr_plus)
```

Kiểm tra môi trường: chạy lại `run_full.py` trên mẫu 5% bằng Python 3.14 cho đúng 22/22 dòng số của lần chạy trước (`results/check_u5b.txt` so với `check_u5c.txt`).
