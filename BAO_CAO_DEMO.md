# Báo cáo: kiểm thử, sửa lỗi và thiết kế lại demo Streamlit

Nhánh: `duong-als-fixes` (dựa trên `duong-als`). Phạm vi: demo `app.py` và một lỗi trong `src/ltr_session.py`.
**Không thay đổi mô hình, tham số hay số liệu đánh giá** trong `results/`.

## 1. Nhánh của Dương đã có gì

| Commit | Nội dung |
|---|---|
| `a549f11` | ALS cho thành viên cũ (`src/als.py`, `src/run_als.py`): trọng số sự kiện, suy giảm theo thời gian, giới hạn lượt xem lặp, fallback phổ biến |
| `7e3a914` | Content-based (`src/content_based.py`), bộ định tuyến + hợp nhất thứ hạng (`src/router.py`, `src/run_router.py`) |
| `d5e3472` | Thiết kế lại demo Streamlit, tab Đánh giá đọc `results/summary.json` |

Kết quả test (tuần 24–30/11, 10.101 người dùng có thêm giỏ/mua):

| Mô hình | HitRate@10 | NDCG@10 |
|---|---|---|
| **Router** | **0,259** | **0,143** |
| ALS | 0,253 | 0,137 |
| ContentBased | 0,233 | 0,125 |
| PopularByCategory | 0,187 | 0,093 |

- Router hơn PopularByCategory +0,072 HitRate@10 (CI 95%: +0,066 … +0,079); hơn ALS chỉ +0,006.
- Nhóm chưa có lịch sử (34% người dùng test) nhận đúng kết quả baseline vì router gửi họ sang "thịnh hành 7 ngày".
- Độ phủ catalog 2,6%; ≈90% gợi ý thuộc top 1% sản phẩm phổ biến.

## 2. Cách kiểm thử

- `pytest -q tests`: 17 passed, 1 skipped (test demo bị bỏ qua vì chưa build artifacts) → build `artifacts/models.pkl` rồi chạy lại: 18 passed.
- Chạy demo trên Chrome, thử mọi vai trò, tab, giỏ hàng.
- Script quét mô hình: mọi lời gọi mô hình mà demo dùng, trên mẫu 1.500/12.795 sản phẩm, 200 phiên nhiều sản phẩm, 261 tài khoản demo
  (kiểm tra lỗi, danh sách rỗng, thiếu, trùng, gợi ý lại chính sản phẩm/giỏ).
- Script quét giao diện bằng `streamlit.testing.AppTest`: ~40 bước trên giao diện cũ, 127 trạng thái trên giao diện mới.
- Đo thời gian phản hồi trên trình duyệt và profile (`cProfile`) một lần chạy lại script.

## 3. Lỗi tìm thấy và cách sửa

### 3.1 Crash ở mô hình theo phiên mặc định (LightGBM re-ranker)
- **Hiện tượng**: phiên khách chỉ có sản phẩm `4201519` (hoặc `9001912`) → trang hiện traceback `IndexError`.
  9 sản phẩm demo bị ảnh hưởng (2 hiện mặc định, 7 khi bật "sản phẩm chưa phân loại").
- **Nguyên nhân**: sản phẩm không có hàng xóm co-visitation và không có vector Item2Vec → `build()` tạo bảng ứng viên rỗng,
  cột `qid` thành kiểu `object` và phép index numpy ở `src/ltr_session.py` lỗi trước khi tới nhánh fallback có sẵn.
- **Sửa**: tạo `qid` với dtype `int64`; fallback "thịnh hành" chạy đúng. Thêm test hồi quy trong `tests/test_item2vec.py`
  (test thất bại với code cũ, đạt với code mới).

### 3.2 Mỗi lần bấm mất ~2,8 s
- **Nguyên nhân**: `meta()` dùng `@lru_cache`, nhưng Streamlit chạy lại toàn bộ `app.py` sau mỗi tương tác nên hàm được định nghĩa
  lại với cache rỗng → ~23.000 lần tra `catalog.loc` mỗi lần bấm (3,4 s trên 4,2 s khi profile). Mô hình chỉ tốn < 0,05 s.
- **Sửa**: cache trong `st.cache_resource`; danh sách chọn sản phẩm, `HAS_RULE`, `POP_PCT` và các lời gọi mô hình cũng được cache.

### 3.3 Thành viên mới chỉ nhận một danh mục
- **Hiện tượng**: chọn electronics + apparel chỉ ra điện thoại Samsung; 24/78 cặp danh mục chỉ ra một danh mục;
  chọn riêng "stationery" ra 0/10 sản phẩm stationery (sport, accessories, medicine chỉ 20%).
- **Nguyên nhân**: (1) một hồ sơ trung bình cho mọi danh mục để danh mục lớn chiếm hết chỗ; (2) điểm cộng phổ biến (`beta=1`)
  kéo điện thoại vào danh mục nhỏ; (3) content-based chỉ chấm điểm pool 5.000 sản phẩm phổ biến gần đây, pool này có
  0–14 sản phẩm của các danh mục nhỏ.
- **Sửa (ở tầng hiển thị, không đổi mô hình)**: mỗi danh mục xếp riêng, giữ sản phẩm đúng danh mục lên đầu, bù bằng sản phẩm bán chạy
  của danh mục khi pool thiếu, rồi xen kẽ giữa các danh mục.
- **Kết quả**: 13/13 danh mục cho 100% sản phẩm đúng danh mục; 0/78 cặp chỉ ra một danh mục.

### 3.4 Lỗi khác
- Toast "đã thêm vào giỏ" gọi trong callback khi đang ở hộp thoại xem nhanh làm **trắng trang** (Streamlit không hỗ trợ vẽ phần tử
  trong callback khi chạy lại một fragment) → callback chỉ ghi thông báo, toast hiện lúc vẽ trang.
- Chuyển vai trò giữ nguyên tab con đang mở; trục biểu đồ khó đọc; nhãn số trên biểu đồ không thấy ở theme tối → đã sửa.

## 4. Thiết kế lại giao diện

Mục tiêu: demo phản ánh đúng câu chuyện của hệ lai – mỗi loại người dùng được phục vụ bởi mô-đun phù hợp, và chuyển giao khi họ
có thêm dữ liệu.

| Trước | Sau |
|---|---|
| Phiên khách chọn từ ô 12.795 sản phẩm | Bấm **Xem** trên thẻ → hộp xem nhanh + ghi vào phiên (chip bỏ được); mọi kệ xếp lại ngay |
| Tab Trang sản phẩm / Giỏ hàng lặp lại ở mỗi vai trò | Hộp xem nhanh (Item2Vec + FP-Growth) và cột giỏ hàng cố định với "Mua kèm" |
| Định tuyến chỉ là một dòng nhãn | Khung **"Hệ thống đã làm gì"**: nhóm người dùng → luật định tuyến → mô-đun → nguồn ứng viên, thời gian chạy |
| Khách và thành viên mới tách rời | **Đăng ký thành viên với phiên này**: hồ sơ content-based dựng từ phiên (cold-start hand-off) |
| Thẻ thành viên cũ: Đã xem / Mới | Thêm thứ hạng của sản phẩm trong ALS và content-based (thành phần của phép hợp nhất) |
| Tab Đánh giá: bảng thô | Trang riêng: thẻ số liệu chính (mỗi phần so với baseline), biểu đồ theo nhóm, khoảng tin cậy 95% |
| Người thuyết trình tự nhớ thứ tự thao tác | **Chế độ thuyết trình** 7 bước (nút "Thuyết trình" hoặc `?present=1`): mỗi bước đặt sẵn vai trò/phiên/giỏ/tài khoản, ghi chỗ cần nhìn và ý chính kèm số liệu từ `results/summary.json` |

Chi tiết giao diện: lưới thẻ co giãn theo bề ngang, thẻ cao bằng nhau, luôn đủ K sản phẩm mới, nhãn bằng chứng giống nhau ở mọi thẻ
gộp vào chú thích, thanh bên thu gọn mặc định, theme + phông Be Vietnam Pro (`.streamlit/config.toml`), hoạt động ở theme sáng và tối.

**Hiệu năng trên trình duyệt**

| Thao tác | Ban đầu | Sau sửa cache | Sau thiết kế lại |
|---|---|---|---|
| Thêm vào giỏ | 2,8 s | 0,75 s | 0,29 s |
| Mở xem nhanh | – | – | 0,34 s |

## 5. Kết quả kiểm thử cuối

- `pytest -q tests`: **23 passed** (`tests/test_app.py` viết lại cho luồng mới và trang Đánh giá; test hồi quy cho lỗi 3.1).
- Quét giao diện: **127 trạng thái, 0 lỗi** (3 vai trò × K × 4 mô hình theo phiên × các phiên gây crash cũ, 13 danh mục,
  61 tài khoản, xem nhanh, tìm kiếm).
- Kiểm tra thủ công trên Chrome ở theme sáng và tối.

## 6. Đánh giá bổ sung: chỉ tính sản phẩm mới

Nhãn test gồm cả sản phẩm người dùng đã tương tác trước tuần test, nên mô hình được thưởng khi gợi ý lại. Giao thức mới
(`evalkit.new_only`, `evaluate(..., only_new=True)`): bỏ các sản phẩm đó khỏi **nhãn** và khỏi **danh sách gợi ý** (mỗi mô hình
được xin thêm 100 sản phẩm để bù chỗ trống); người dùng chỉ mua lại sản phẩm cũ bị loại; người chưa có lịch sử giữ nguyên.

`src/run_new_items.py` dựng lại các mô hình test với cấu hình đã chọn trên validation (`results/router.json`), **không chọn
gì trên tuần test**, chấm cả hai giao thức → `results/new_items.{txt,json}`. Giao thức tiêu chuẩn tái tạo đúng
`results/router.txt` (Router 0,2589 so với 0,2590; ALS có ngẫu nhiên nhỏ giữa các lần chạy).

- 19,7% cặp (người dùng, sản phẩm) dương ở tuần test là sản phẩm đã biết; 16,6% người dùng chỉ mua lại sản phẩm cũ.
- **58,4% gợi ý đúng trong top-10 của Router là sản phẩm người dùng đã tương tác.**

| HitRate@10 | Tiêu chuẩn (10.101 người) | Chỉ sản phẩm mới (8.429 người) |
|---|---|---|
| Router | 0,259 | 0,155 |
| ALS | 0,253 | 0,146 |
| ContentBased | 0,233 | 0,152 |
| PopularByCategory | 0,187 | 0,134 |
| PopularRecent (thịnh hành 7 ngày) | 0,172 | 0,153 |

| Router − … (hit@10, bootstrap ghép cặp) | Tiêu chuẩn | Chỉ sản phẩm mới |
|---|---|---|
| PopularRecent | +0,087 [+0,079; +0,095] | **+0,001 [−0,006; +0,008], p = 0,39** |
| PopularByCategory | +0,072 [+0,065; +0,079] | +0,020 [+0,015; +0,026] |
| ALS | +0,006 [+0,003; +0,009] | +0,009 [+0,006; +0,012] |

**Kết luận**: phần lớn lợi thế của Router đến từ việc gợi ý lại sản phẩm đã biết. Với sản phẩm mới, Router **không hơn
thịnh hành 7 ngày một cách có ý nghĩa**; vẫn hơn phổ biến theo danh mục. Theo nhóm: *nhiều lịch sử* Router 0,131 > thịnh hành
0,125; *ít lịch sử* thịnh hành 0,148 > Router 0,137. Bộ định tuyến được chọn trên validation theo giao thức tiêu chuẩn
(và ALS được chọn với `filter_seen: null`, tức cố ý gợi ý lại) – chọn lại trên validation theo giao thức này là bước tiếp theo.

### 6.1 Chọn lại bộ định tuyến theo giao thức "chỉ sản phẩm mới"

`src/run_router_new.py`: trên tuần **validation** (17–23/11) chấm mọi ứng viên bằng giao thức chỉ sản phẩm mới, chọn mô-đun tốt nhất
mỗi nhóm theo ndcg@10 (cùng tiêu chí với `run_router.py`); ứng viên gồm các mô-đun cũ cộng các phép hợp nhất với thịnh hành
7 ngày. Cấu hình ALS / content-based giữ nguyên. Test chạy **một lần** → `results/router_new.{txt,json}`.

- Validation chọn: *chưa có lịch sử* → thịnh hành 7 ngày (không đổi); *ít* và *nhiều lịch sử* →
  **ALS + content-based + thịnh hành** (hợp nhất thứ hạng 1:1:1), thay cho ALS×2 + content-based.

| Test, HitRate@10 | Tiêu chuẩn | Chỉ sản phẩm mới |
|---|---|---|
| **Router chọn lại** | 0,257 | **0,171** |
| Router cũ | 0,259 | 0,155 |
| Thịnh hành 7 ngày | 0,172 | 0,153 |

- Chỉ sản phẩm mới: Router chọn lại hơn Router cũ **+0,016** [+0,011; +0,021] và hơn thịnh hành **+0,017** [+0,011; +0,023],
  đều p < 0,001.
- Giao thức tiêu chuẩn: hit@10 −0,002 (không có ý nghĩa, p = 0,79), ndcg@10 −0,006. Nhóm *ít lịch sử* tăng ở cả hai giao thức
  (tiêu chuẩn 0,246 so với 0,226).
- **Demo dùng bộ định tuyến chọn lại**: `src/build_artifacts.py` đọc `routing` từ `results/router_new.json` nếu có
  (tham số `--routing`), không thì dùng `results/router.json`; cấu hình ALS / content-based vẫn từ `results/router.json`
  (file của `run_router.py` không bị sửa tay). Thẻ thành viên cũ có thêm nhãn "Thịnh hành #k"; trang Đánh giá ghi rõ demo
  đang dùng bộ nào.

Trang **Đánh giá** của demo có mục "Chỉ tính sản phẩm mới" hiển thị các số liệu trên (đọc từ `results/summary.json`).

### 6.1b Dùng loại sự kiện và thời điểm: mô-đun nhắc lại (`src/timetype.py`)

`event_type` và `event_time` đã được dùng (trọng số 1/3/5, giảm theo thời gian, chia train/test) nhưng chưa dùng để dự đoán
**người dùng sẽ quay lại sản phẩm nào**. Đo trên mẫu 5% (nhãn test, quan hệ với sự kiện trước đó trên cùng sản phẩm):
tỉ lệ quay lại sau chỉ view 0,12%, sau cart chưa mua 1,38%, sau purchase 2,64%; sự kiện cách < 1 ngày 1,29% so với 0,06% khi cách 14–31 ngày.

- `RepeatModel`: xếp các sản phẩm user đã chạm theo P(cart/purchase lại trong 7 ngày | loại sự kiện mạnh nhất, độ mới).
  Bảng xác suất học **bên trong tập huấn luyện** (cặp tính đến T−7 ngày, nhãn là 7 ngày cuối), làm mượt về tỉ lệ nền.
  Chạy theo chunk nên vừa 67,5 triệu sự kiện.
- `RecentIntent`: co-visitation từ các sự kiện gần nhất, trọng số theo loại và tuổi sự kiện. Chỉ thử trên mẫu 5%
  (co-visitation Python thuần quá nặng cho cả tháng; đóng góp nhỏ, trọng số chọn = 0 ở nhóm nhiều lịch sử).
- `src/run_timetype.py`: trọng số của các mô-đun trong `RankFusion` chọn trên validation (ndcg@10, giao thức tiêu chuẩn), test **một lần**.
  Stage 1 và 2 chạy ở hai tiến trình (`--stage`) để khỏi hết RAM.

Cả tháng 11 (`results/timetype_full.{txt,json}`, 203.462 người dùng test; trọng số nhắc lại: ít lịch sử 2, nhiều lịch sử 3):

| Test, HitRate@10 | Router cũ | + nhắc lại | Chênh lệch |
|---|---|---|---|
| Tiêu chuẩn, tất cả | 0,2632 | **0,3176** | +0,0543 [+0,0528; +0,0557], p < 0,001 |
| Nhiều lịch sử | 0,3092 | 0,4010 | |
| Ít lịch sử | 0,2417 | 0,2676 | |
| Chỉ sản phẩm mới | 0,1754 | 0,1754 | 0 (mô-đun chỉ xếp lại sản phẩm đã tương tác) |

Mẫu 5% (`results/timetype.*`, `timetype_grid.*`, `timetype_selnew.*`): +0,052 ở giao thức tiêu chuẩn; chọn trọng số theo giao thức
"chỉ sản phẩm mới" cho +0,002 (p = 0,074), không có ý nghĩa. Mức tăng nằm ở bài toán "đoán sản phẩm quay lại", không ở khám phá
sản phẩm mới. **Demo dùng mô-đun này** cho nhóm ít và nhiều lịch sử: `src/build_artifacts.py` đọc trọng số từ `results/timetype_full_chosen.json` (`--timetype`), ghép `RankFusion([module nền, RepeatModel], [1, w])` đúng như lúc đánh giá; pipeline "Hệ thống đã làm gì" ghi thêm "nhắc lại theo loại sự kiện và thời gian" và trang Đánh giá có mục "Dùng loại sự kiện và thời điểm" (đọc `results/timetype_full.json` qua `make_summary.py`). Trong demo, công tắc "Ẩn sản phẩm đã mua" mặc định bật nên các sản phẩm đã mua mà mô-đun đẩy lên đầu sẽ bị ẩn. Artifacts dựng bằng Python 3.12 (gensim chưa có cho 3.14).

**Co-visitation tách theo loại sự kiện** (`src/typed_covis.py`, kiểu lời giải OTTO) cũng đã vào demo: `build_artifacts.py` đọc trọng số từ `results/typed_covis_full.json` (`--typed`; ít lịch sử 1, nhiều lịch sử 2) và ghép `RankFusion([module nền, RepeatModel, TypedCoVisit], [1, w_r, w_t])` đúng như `run_typed_covis.py`. Mô-đun chỉ trả về sản phẩm người dùng chưa tương tác; trên thẻ có nhãn tím “Co-vis click→mua #hạng”. Trang Đánh giá có mục "Co-visitation tách theo loại sự kiện" và ô Thành viên hiển thị kết quả cả tháng 11 của cấu hình đang chạy (HitRate@10 0,324 so với 0,188 của phổ biến theo danh mục; chỉ sản phẩm mới 0,175 → 0,189).

### 6.2 Nhóm chưa có lịch sử: thịnh hành → gợi ý theo phiên

Bộ định tuyến chỉ nhìn lịch sử trước tuần test nên **34%** người dùng test (chưa có lịch sử) luôn nhận danh sách thịnh hành,
dù họ đã xem sản phẩm trong tuần. `src/run_unseen.py` đánh giá đúng tình huống của trang khách trong demo:

- truy vấn = các sản phẩm đã xem trong tuần **trước lần thêm giỏ đầu tiên** (bỏ lặp liên tiếp); nhãn = sản phẩm thêm giỏ/mua
  từ lúc đó; hai giao thức "mọi nhãn" và "chỉ sản phẩm mới" (bỏ sản phẩm có trong truy vấn khỏi nhãn và gợi ý);
- mô hình theo phiên được chọn trên validation (17–23/11) theo ndcg@10 "chỉ sản phẩm mới" → **co-visitation**; test chạy một lần.
  LightGBM re-ranker học trên phiên tuần validation (như demo) nên chỉ được đo trên test, không tham gia bước chọn.

Tuần test: 3.393 người chưa có lịch sử có thêm giỏ/mua; **99,5%** đã xem ít nhất một sản phẩm trước đó (trung vị 2) và
**99,6%** trong số đó thêm giỏ đúng sản phẩm vừa xem.

| HitRate@10 (test) | Mọi nhãn (n = 3.393) | Chỉ sản phẩm mới (n = 672) |
|---|---|---|
| Thịnh hành (router hiện tại) | 0,188 | 0,185 |
| Co-visitation (chọn trên validation) | 0,093 | **0,379** |
| Co-visitation → Item2Vec | 0,098 | 0,372 |
| Lai + đưa 3 sản phẩm vừa xem lên đầu | **0,993** | 0,372 |
| LightGBM re-ranker | 0,117 | 0,405 |

- Chỉ sản phẩm mới: co-visitation hơn thịnh hành **+0,195** [+0,156; +0,234], LightGBM **+0,220** [+0,180; +0,260], p < 0,001
  (gấp ~2 lần).
- Mọi nhãn: chỉ cần đưa sản phẩm vừa xem lên đầu là đạt 0,99. Đúng nhưng hiển nhiên; các mô hình theo phiên thuần thì
  thấp hơn thịnh hành vì không gợi ý lại sản phẩm vừa xem. Vì vậy demo tách **hàng "Xem lại"** khỏi **gợi ý mới**, đúng với
  hai kết quả trên.
- Kết luận: với nhóm chưa có lịch sử, ngay khi có một lượt xem nên chuyển từ thịnh hành sang gợi ý theo phiên (trang khách
  đã làm như vậy; tài khoản thành viên chưa có lịch sử nay cũng chuyển sang gợi ý theo phiên khi có lượt xem). Trang **Đánh giá** có mục "Người dùng chưa có lịch sử" hiển thị các số liệu này.

### 6.3 Nhận diện khách vãng lai: trường `visitor_type`

REES46 **không có cờ đăng nhập**: mọi sự kiện đều có `user_id` (0 giá trị thiếu) và mỗi phiên thuộc đúng một người dùng,
nên không lọc được "khách vãng lai" trực tiếp từ dữ liệu. `src/visitor_type.py` tạo trường suy ra cho mỗi phiên:

- `first_visit`: `user_id` chưa từng xuất hiện trước đó (xét cả tháng 10 và 11) → hệ thống không biết gì về người này
  = **đại diện cho khách vãng lai**;
- `returning`: đã có sự kiện trước đó.

Đây là trường đại diện: phiên lần đầu vẫn có thể là thành viên vừa đăng ký, và người quay lại chưa chắc đã đăng nhập.

Tuần test: **16,3%** số phiên (22.337 / 136.977) là lần đầu ghé, 34,8% người dùng trong tuần có một phiên lần đầu; tỉ lệ
phiên có thêm giỏ/mua 8,7% (lần đầu) so với 12,0% (quay lại). `src/run_visitor_type.py` chấm lại mô-đun khách trên đúng
20.000 phiên test của `ltr_session.py`, tách theo trường này:

| HitRate@10 | Tất cả (89.460 truy vấn) | Lần đầu ghé (11.093) | Quay lại (78.367) |
|---|---|---|---|
| Co-visitation | 0,262 | 0,277 | 0,259 |
| Co-visitation → Item2Vec | 0,277 | 0,298 | 0,274 |
| + 3 sản phẩm xem lại lên đầu | 0,315 | 0,331 | 0,313 |
| **LightGBM re-ranker** | **0,344** | **0,353** [0,339; 0,367] | **0,343** |

- Mô hình theo phiên **không cần lịch sử của người dùng**: kết quả trên phiên lần đầu ghé ngang (thậm chí nhỉnh hơn) phiên
  quay lại; LightGBM vẫn hơn co-visitation +0,076 (p < 0,001) trên phiên lần đầu.
- Hàng "Tất cả" tái lập kết quả đã công bố (0,344 so với 0,345; chênh lệch nhỏ do Item2Vec huấn luyện đa luồng không
  hoàn toàn tất định).

## 7. Hạn chế còn lại và việc nên làm tiếp

1. Chỉnh tiếp tham số ALS (`filter_seen`, `alpha`) và trọng số hợp nhất theo giao thức mới trên validation.
2. **Nhóm chưa có lịch sử** (mục 6.2): đã chứng minh gợi ý theo phiên tốt hơn thịnh hành; còn lại là gộp vào một đánh giá
   chung với router (nhãn của hai giao thức đang khác nhau) và thử giao thức cắt ở nhiều thời điểm, không chỉ lần thêm giỏ đầu.
3. **Thiên lệch phổ biến**: thử xếp lại có đa dạng (MMR), báo cáo đánh đổi độ chính xác – độ phủ – độ mới.
4. **Hợp nhất ALS + content-based chỉ thêm +0,006**: tinh chỉnh theo nhóm hoặc trình bày rõ ALS là phần chính.
5. **Trần candidate recall 0,527** của bộ xếp hạng lại theo phiên: cải thiện bước sinh ứng viên.
6. Demo: phông tải từ Google Fonts (không có mạng thì dùng phông mặc định).

## 8. Danh sách commit

| Commit | Nội dung |
|---|---|
| `394acec` | Sửa crash LightGBM, cache `meta()`, trộn danh mục cho thành viên mới, tab/biểu đồ |
| `42817b0` | Thiết kế lại: phiên từ thao tác xem, đăng ký từ phiên, khung định tuyến, hai trang |
| `4df9118` | Theme, header, lưới thẻ co giãn, khung pipeline |
| `cd733a8` | Trang Đánh giá, đủ K thẻ, thẻ cao bằng nhau, thanh bên thu gọn |
| `29dd2e1` | README: cách cài đặt hiện tại và mô tả demo mới |
| `e395745` | Thêm báo cáo này |
| `4c5c24c` | Giao thức "chỉ sản phẩm mới" và kết quả |
| `e1960dd` | Chọn lại mô-đun bộ định tuyến theo giao thức đó |
| `e4635f8` | Demo dùng bộ định tuyến chọn lại |
| `e5d7fb6` | Nhóm chưa có lịch sử: thịnh hành so với gợi ý theo phiên (mục 6.2) |
| `14b3428` | Chế độ thuyết trình 7 bước |
| `df6ae7e` | Thành viên chưa có lịch sử dùng phiên; ô số liệu Router hiện bộ đang chạy |
| `1227cd4` | Slide Beamer tiếng Việt |
| (commit này) | Trường `visitor_type` (khách vãng lai = lần đầu ghé) và đánh giá theo trường này (mục 6.3) |

