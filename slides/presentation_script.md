# Kịch bản thuyết trình — Hệ gợi ý lai cho sàn thương mại điện tử

Nhóm 7 · IT4613 Hệ gợi ý · Slide: `slides/main.pdf` (30 trang) · Demo: `HUONG_DAN_CHAY_DEMO.md`

## Tổng quan

**Thời lượng:** khoảng 21–22 phút trình bày (gần 19 phút slide và khoảng 3 phút demo trực tiếp), sau đó là phần hỏi đáp. Thời
gian ghi cạnh mỗi slide là ước lượng theo tốc độ nói vừa phải; nếu bị giới hạn 15–17 phút, xem mục *Rút gọn* ở cuối.

| Phần | Slide | Người nói | Thời gian |
|---|---|---|---|
| Mở đầu: bài toán, vấn đề, dữ liệu | 1–6 | Toàn | 3′20″ |
| Đặc điểm dữ liệu, xử lý, phương pháp, kiến trúc | 7–13 | Dương | 4′40″ |
| Các nhánh gợi ý và kết quả | 14–22 | Khôi | 6′40″ |
| Gợi ý mua kèm | 23 | Toàn | 0′45″ |
| Minh hoạ và demo trực tiếp | 24–25 + demo | Dương | 3′30″ |
| Kết luận, hạn chế, phân công, kết thúc | 26–30 | Toàn | 2′40″ |

Cách chia này để mỗi người trình bày phần mình làm chính (xem slide 29). Câu in nghiêng ở cuối mỗi phần là câu chuyển lượt.

### Chuẩn bị trước buổi thuyết trình (10 phút trước)

1. Bật demo: `PYTHONPATH=src OPENBLAS_NUM_THREADS=1 .venv/bin/streamlit run app.py --client.toolbarMode viewer`.
2. Mở http://localhost:8501/?present=1 một lần cho mô hình nạp xong (lần đầu mất vài giây), rồi để sẵn tab đó.
   Mở thêm một tab http://localhost:8501/danh-gia.
3. Mở `slides/main.pdf` ở chế độ trình chiếu. Tập chuyển qua lại giữa PDF và trình duyệt (Alt+Tab) cho quen.
4. Cắm sạc, tắt chế độ ngủ, đóng bớt ứng dụng để còn RAM. Trình duyệt để zoom 100–110% cho chữ đủ to.
5. Nếu demo gặp sự cố khi đang trình bày, đừng sửa tại chỗ: quay về slide 24–25 (ảnh chụp demo) và nói tiếp.

---

## Phần 1 — Toàn (slide 1–6)

### Slide 1 — Giới thiệu (15″)

Kính chào thầy cô và các bạn. Nhóm 7 xin trình bày đề tài *Hệ gợi ý lai cho sàn thương mại điện tử*. Ý tưởng chính của
nhóm là: người dùng ở những giai đoạn khác nhau cung cấp những tín hiệu khác nhau, nên hệ thống sẽ chọn cách gợi ý phù
hợp với thông tin đang có.

### Slide 2 — Nội dung (15″)

Bài trình bày gồm chín phần, đi theo trình tự của báo cáo: giới thiệu bài toán, các vấn đề cần giải quyết, bộ dữ liệu và
đặc điểm của nó, cách xử lý dữ liệu, các phương pháp nền tảng, thuật toán nhóm đề xuất, kết quả, và cuối cùng là kết luận
cùng các nhược điểm.

### Slide 3 — Giới thiệu bài toán (50″)

Một khách vừa vào sàn chỉ có vài lượt xem trong phiên. Thành viên mới có thể có danh mục yêu thích nhưng chưa có lịch sử
mua hàng. Thành viên quay lại thì đã có lịch sử tương tác. Ngoài ra, khi người dùng có sản phẩm trong giỏ, hệ thống cần
gợi ý món mua kèm.

Nhóm phát biểu bài toán như sau: đầu vào là nhật ký xem, thêm giỏ và mua hàng, có thời điểm và mã phiên. Tại một thời
điểm t và một ngữ cảnh — người dùng đã biết, phiên đang diễn ra hoặc giỏ hàng — hệ thống trả về mười sản phẩm. Danh sách
được coi là tốt nếu chứa sản phẩm người dùng thực sự thêm giỏ hoặc mua sau đó; với phiên, đó là sản phẩm được xem tiếp.
Dữ liệu chỉ có hành vi, không có điểm đánh giá, nên đây là bài toán phản hồi ngầm.

### Slide 4 — Vấn đề cần giải quyết (50″)

Từ dữ liệu, nhóm thấy bảy vấn đề chính. Quan trọng nhất là lượng thông tin rất khác nhau giữa người dùng: một phần năm
người dùng chỉ có đúng một sự kiện, và một phần ba người mua hàng trong tuần kiểm tra chưa có lịch sử trước đó. Dữ liệu
chỉ có phản hồi ngầm, rất thưa và lệch mạnh về sản phẩm phổ biến. Ngoài ra, 80% sản phẩm được mua là sản phẩm người dùng
chưa từng thấy, nên cần đo riêng khả năng khám phá thay vì chỉ gợi ý lại. Dữ liệu không có cờ đăng nhập, khá lớn so với
máy 14 GB RAM, và mọi lựa chọn phải được chốt trên tập xác thực.

Vì không mô hình đơn lẻ nào hợp với cả bốn tình huống, nhóm xây một hệ gợi ý lai, trong đó bộ định tuyến chọn mô-đun theo
nhóm người dùng.

### Slide 5 — Bộ dữ liệu (35″)

Nhóm dùng bộ dữ liệu hành vi thương mại điện tử REES46 trong tháng 10 và tháng 11 năm 2019. Mỗi dòng ghi lại thời gian,
người dùng, phiên truy cập, sản phẩm và một trong ba hành động: xem, thêm vào giỏ hoặc mua.

Bảng bên dưới là một phiên ví dụ: người dùng xem vài điện thoại, thêm một sản phẩm vào giỏ rồi mua. Chuỗi hành động như
vậy là đầu vào quan trọng cho mô hình gợi ý theo phiên.

### Slide 6 — Ý nghĩa các trường (35″)

Nhóm không dùng cả chín trường theo cùng một cách. Thời gian giúp chia dữ liệu và giữ đúng thứ tự tương tác. Mã người
dùng phục vụ mô hình dựa trên lịch sử; mã phiên phục vụ mô hình theo phiên và bài toán mua kèm. Danh mục, thương hiệu và
giá là thông tin mô tả sản phẩm.

Đáng chú ý, `category_code` và `brand` có dữ liệu thiếu. Vì vậy, mô hình theo nội dung dựa chủ yếu vào `category_id`,
vốn luôn có trong dữ liệu.

*Chuyển lượt:* “Tiếp theo, bạn Dương sẽ trình bày các đặc điểm của dữ liệu và cách nhóm xử lý.”

---

## Phần 2 — Dương (slide 7–13)

### Slide 7 — Đặc điểm của bộ dữ liệu (40″)

Bảng bên trái được tính trên toàn bộ 67,5 triệu sự kiện của tháng 11. Hơn 94% là lượt xem, chỉ 1,4% là mua. Có 3,7 triệu
người dùng và khoảng 190 nghìn sản phẩm, nhưng mật độ ma trận người dùng–sản phẩm chỉ khoảng 5 phần trăm nghìn. Một phần
trăm sản phẩm phổ biến nhất chiếm gần một nửa số sự kiện.

Biểu đồ bên phải cho thấy lưu lượng thường ngày khoảng 1,7 triệu sự kiện, nhưng ba ngày 15 đến 17 tháng 11 tăng khoảng
3,7 lần.

### Slide 8 — Đặc điểm hành vi và hệ quả cho thiết kế (50″)

Về hành vi: cứ 100 lượt xem có khoảng 5 lượt thêm giỏ, và 30% lượt thêm giỏ dẫn đến mua. Phiên thường ngắn, và phần lớn
phiên có nhiều sản phẩm chỉ nằm trong một danh mục, tức người dùng đang so sánh các sản phẩm thay thế nhau. Loại sự kiện
và độ mới dự báo tốt việc quay lại: sản phẩm đã mua hoặc đã thêm giỏ có xác suất được mua lại cao hơn hẳn sản phẩm chỉ
xem, và sự kiện càng gần thì xác suất càng cao.

Từ đó nhóm rút ra bốn hệ quả cho thiết kế: cần nhánh riêng cho người chưa có lịch sử; trọng số phải phân biệt loại sự
kiện và giảm theo thời gian; gợi ý lại là tín hiệu mạnh nhưng phải đo riêng khả năng khám phá; và mô hình nội dung nên
dựa vào mã danh mục, thương hiệu, giá.

### Slide 9 — Xử lý dữ liệu (40″)

Tệp CSV được đọc theo khối và ghi sang Parquet; nhóm mã hoá các cột chuỗi và băm mã phiên, nên dữ liệu tháng 11 chỉ còn
khoảng 908 MB. Mẫu 5% được lấy theo người dùng chứ không theo dòng, để giữ trọn lịch sử, phiên và giỏ hàng của người
được chọn.

Khi làm sạch, nhóm giữ đợt tăng lưu lượng giữa tháng vì bỏ đi thì ALS kém hơn trên tập xác thực; không dùng
category_code trong mô hình; bỏ sản phẩm quá hiếm; và gộp các lượt xem lặp liên tiếp. Các loại sự kiện được quy đổi
thành trọng số 1, 3, 5 cho xem, thêm giỏ và mua, có giảm theo thời gian với chu kỳ bán rã 7 ngày.

### Slide 10 — Chia dữ liệu theo thời gian (40″)

Dữ liệu được chia theo thời gian: học trên giai đoạn đầu, chọn cấu hình trên tuần 17 đến 23 tháng 11, rồi huấn luyện lại
và kiểm tra một lần trên tuần 24 đến 30 tháng 11. Mỗi nhánh dùng một dạng dữ liệu riêng: ma trận người dùng–sản phẩm cho
ALS và nội dung, chuỗi phiên cho các mô hình theo phiên, và giỏ hàng cho FP-Growth.

Dữ liệu tháng 10 làm ALS kém đi nhưng giúp FP-Growth có thêm luật, nên nhóm chỉ dùng tháng 10 cho phần mua kèm. Để chạy
cả tháng 11 trên máy 14 GB RAM, nhóm cắt dữ liệu theo vị trí và tính theo từng khối.

### Slide 11 — Các phương pháp liên quan (45″)

Bảng này tóm tắt các phương pháp nền tảng. Gợi ý phổ biến là đối chứng mạnh và là phương án dự phòng. ALS cho phản hồi
ngầm học vector ẩn của người dùng và sản phẩm, trong đó mỗi tương tác có một độ tin cậy. Gợi ý theo nội dung so khớp
thuộc tính sản phẩm với hồ sơ người dùng. Với phiên, co-visitation đếm các cặp sản phẩm xuất hiện gần nhau, còn Item2Vec
học vector sản phẩm như Word2Vec học vector từ.

LightGBM với mục tiêu LambdaRank học cách xếp lại ứng viên. Hệ lai kết hợp các phương pháp bằng cách chuyển đổi theo
tình huống hoặc kết hợp thứ hạng. Cuối cùng, FP-Growth tìm luật kết hợp cho bài toán mua kèm.

### Slide 12 — Kiến trúc hệ thống (35″)

Đây là kiến trúc tổng thể. Với tín hiệu trong phiên, hệ thống dùng co-visitation và Item2Vec để tạo ứng viên, sau đó
LightGBM xếp hạng lại. Với hồ sơ sản phẩm hoặc danh mục yêu thích, hệ thống dùng mô hình theo nội dung. Với người đã có
lịch sử, hệ thống kết hợp ALS, mô hình theo nội dung và xu hướng gần đây.

Bài toán mua kèm đi qua một nhánh riêng: FP-Growth tìm luật kết hợp, rồi dùng sản phẩm phổ biến cùng danh mục để bổ sung
khi cần.

### Slide 13 — Phương pháp theo nhóm (30″)

Bảng này tóm tắt quyết định của bộ định tuyến. Người chưa có lịch sử trước tuần kiểm tra cần một phương án dự phòng theo
xu hướng. Khi họ bắt đầu xem sản phẩm trong phiên hiện tại, hệ thống có thể dùng ngay tín hiệu theo phiên.

Với người có một đến bốn sự kiện lịch sử, nhóm kết hợp ALS với xu hướng. Với người có ít nhất năm sự kiện, nhóm thêm mô
hình theo nội dung. Các lựa chọn này được chốt trên tuần xác thực.

*Chuyển lượt:* “Bạn Khôi sẽ trình bày chi tiết từng nhánh và kết quả đánh giá.”

---

## Phần 3 — Khôi (slide 14–22)

### Slide 14 — Gợi ý theo phiên (40″)

Ở nhánh theo phiên, co-visitation đếm những sản phẩm thường xuất hiện gần nhau trong chuỗi xem. Item2Vec học biểu diễn
sản phẩm từ các chuỗi đó và bổ sung thông tin danh mục, thương hiệu. Hai mô hình tạo tập ứng viên; LightGBM dùng các đặc
trưng như thứ hạng, độ phổ biến và độ tương đồng để xếp lại.

Bản dùng trong demo có 14 đặc trưng. Trong thí nghiệm ngoại tuyến, nhóm làm thêm một bản mở rộng: thêm tín hiệu ALS của
người dùng, loại sự kiện, thời điểm và ý định của phiên, tổng cộng 35 đặc trưng, và học trên toàn bộ phiên của tuần xác
thực. Kết quả của hai bản được trình bày ở phần Kết quả.

### Slide 15 — Thành viên mới (35″)

Trong demo, thành viên mới có thể chọn danh mục yêu thích hoặc tiếp tục từ những sản phẩm vừa xem. Hệ thống dựng hồ sơ
từ danh mục, thương hiệu và khoảng giá, rồi ưu tiên các sản phẩm vừa phù hợp vừa đủ phổ biến.

Cần phân biệt tính năng này với kết quả ngoại tuyến: điểm HitRate@10 bằng 0,234 của mô hình theo nội dung được đo trên
**toàn bộ người dùng kiểm tra**, chưa phải phép đo riêng cho thành viên mới đăng ký. Dữ liệu REES46 không ghi nhận lựa
chọn danh mục lúc đăng ký.

### Slide 16 — Thành viên có lịch sử: kết hợp năm mô-đun (60″)

Với thành viên có lịch sử, ALS học từ lượt xem, thêm giỏ và mua hàng, trong đó hành động mua có trọng số cao hơn. Mô hình
theo nội dung bổ sung tín hiệu về sản phẩm tương tự; xu hướng gần đây giúp đưa thêm sản phẩm đang được quan tâm.

Mô-đun nhắc lại xếp các sản phẩm người dùng đã tương tác theo xác suất họ quay lại thêm giỏ hoặc mua, học từ loại sự kiện
và độ mới. Mô-đun thứ năm, co-visitation tách theo loại sự kiện, lấy ý tưởng từ các lời giải cuộc thi OTTO: nếu nhiều
người xem sản phẩm A rồi thêm sản phẩm B vào giỏ trong vòng 24 giờ, thì người vừa xem A được gợi ý B. Mô-đun này chỉ trả
về sản phẩm người dùng chưa từng tương tác, nên bổ sung đúng phần khám phá mà mô-đun nhắc lại không làm được. Nhóm kết
hợp danh sách của các mô hình bằng thứ hạng. Cách này cho phép một sản phẩm được nhiều mô hình đánh giá tốt có cơ hội
xuất hiện cao hơn, mà không cần so trực tiếp các thang điểm khác nhau.

### Slide 17 — Thiết lập đánh giá (40″)

Trước khi xem kết quả, xin nhắc lại cách đo. Hai chỉ số chính là HitRate@10, tức tỉ lệ có ít nhất một sản phẩm đúng
trong mười gợi ý đầu, và NDCG@10, có xét cả vị trí của sản phẩm đúng. Ngoài giao thức chuẩn, nhóm dùng giao thức chỉ sản
phẩm mới: bỏ sản phẩm người dùng đã tương tác khỏi cả đáp án lẫn danh sách gợi ý, để đo khả năng khám phá.

Khoảng tin cậy được tính bằng bootstrap, và mọi so sánh giữa hai hệ dùng bootstrap ghép cặp. Nhánh người dùng có lịch sử
chạy trên toàn bộ tháng 11; các nhánh còn lại chạy trên mẫu 5%.

### Slide 18 — Kết quả theo mức lịch sử (45″)

Biểu đồ tách kết quả theo lượng lịch sử. Thêm mô-đun nhắc lại, tức dùng loại sự kiện và thời điểm để dự đoán sản phẩm
người dùng sẽ quay lại, nâng HitRate@10 trên toàn bộ người dùng kiểm tra từ 0,263 lên 0,318. Nhóm có ít nhất năm sự kiện
hưởng lợi nhiều nhất, từ 0,309 lên 0,401; nhóm một đến bốn sự kiện tăng từ 0,242 lên 0,268.

Thêm co-visitation tách theo loại sự kiện nâng tiếp lên 0,324, với nhóm nhiều lịch sử đạt 0,410. Nhóm hoàn toàn chưa có
lịch sử vẫn nhận gợi ý theo xu hướng, ở mức 0,192.

### Slide 19 — Kết quả chung của nhánh lịch sử (45″)

Tháng 11 có 67,5 triệu sự kiện; ở lần kiểm tra cuối, mô hình được huấn luyện trên khoảng 55,75 triệu sự kiện xảy ra
trước ngày 24 tháng 11. Phép đánh giá gồm 203.462 người dùng có thêm giỏ hoặc mua hàng trong tuần kiểm tra.

Cấu hình cuối, gồm bộ định tuyến, mô-đun nhắc lại và co-visitation tách loại sự kiện, đạt HitRate@10 bằng 0,324, cao hơn
gợi ý phổ biến theo danh mục 0,136 điểm. Riêng mô-đun nhắc lại đạt 0,318, cao hơn gợi ý phổ biến theo danh mục 0,130 điểm
và cao hơn bản không có nhắc lại 0,054 điểm, với p nhỏ hơn 0,001. ALS đơn lẻ chỉ đạt 0,254, nên phần tăng chủ yếu đến
từ việc dùng loại sự kiện và thời điểm.

### Slide 20 — Sản phẩm chưa từng tương tác (50″)

Điểm đo thông thường có thể cao vì hệ thống gợi ý lại sản phẩm người dùng từng xem. Để kiểm tra khả năng khám phá, nhóm
làm thêm một phép đo: bỏ sản phẩm đã tương tác trước tuần kiểm tra khỏi cả đáp án và danh sách gợi ý.

Ở phép đo này, bộ định tuyến mới đạt 0,175, so với 0,157 của bản cũ và 0,153 của xu hướng. Nhưng có một đánh đổi: khi
xét mọi sản phẩm, HitRate gần như không đổi, còn NDCG giảm từ khoảng 0,143 xuống 0,139. Nhóm chọn cấu hình mới cho demo
vì muốn cải thiện gợi ý sản phẩm chưa từng tương tác, đồng thời báo cáo rõ sự đánh đổi đó. Mô-đun nhắc lại không đổi
được cột này, nhưng co-visitation tách theo loại sự kiện nâng nó từ 0,175 lên 0,189, hơn xu hướng 0,036 điểm, với p nhỏ
hơn 0,001.

### Slide 21 — Dự đoán sản phẩm xem tiếp (45″)

Phép đo theo phiên dùng gần 89.500 truy vấn lấy từ 20.000 phiên kiểm tra. Sau mỗi đoạn xem, hệ thống dự đoán sản phẩm
tiếp theo. LightGBM đạt HitRate@10 bằng 0,345, cao hơn co-visitation 0,083 điểm. Khi thêm tín hiệu ALS, loại sự kiện và
thời điểm, rồi học trên toàn bộ tuần xác thực, kết quả lên 0,356. Bản này mới chạy offline, chưa đưa vào demo. Thêm dữ
liệu hay cây lớn hơn nữa gần như không tăng, nên nhánh này đã bão hoà.

Nếu chỉ xét các phiên được xem là lần đầu ghé, LightGBM đạt khoảng 0,353 so với 0,277 của co-visitation. Kết quả này cho
thấy tín hiệu ngay trong phiên đủ hữu ích để tạo gợi ý, dù hệ thống chưa có lịch sử của người truy cập.

### Slide 22 — Người dùng chưa có lịch sử (40″)

Bộ định tuyến ngoại tuyến chỉ nhìn lịch sử trước tuần kiểm tra, nên người mới xuất hiện trong tuần thường nhận danh sách
theo xu hướng. Nhưng phần lớn họ đã xem sản phẩm trước lần đầu thêm vào giỏ, nghĩa là hệ thống có thể tận dụng tín hiệu
mới phát sinh trong phiên.

Với **672 người dùng còn đáp án là sản phẩm chưa từng tương tác**, co-visitation đạt 0,379, so với 0,185 của xu hướng.
Điều kiện này rất quan trọng: nếu tính mọi sản phẩm, co-visitation chỉ đạt 0,093 và thấp hơn xu hướng 0,188. Vì thế nhóm
không trình bày 0,379 như kết quả chung cho toàn bộ người mới.

*Chuyển lượt:* “Phần gợi ý mua kèm cho giỏ hàng, mời bạn Toàn.”

---

## Phần 4 — Toàn (slide 23)

### Slide 23 — Gợi ý mua kèm (45″)

Với giỏ hàng, nhóm dùng FP-Growth để tìm các sản phẩm có quan hệ mua cùng. Khi không đủ luật phù hợp, hệ thống bổ sung
sản phẩm phổ biến trong cùng danh mục, rồi mới đến các phương án dự phòng khác.

Phép đánh giá bỏ từng sản phẩm khỏi giỏ và yêu cầu hệ thống gợi ý lại sản phẩm đó. Cấu hình được chọn đạt HitRate@10
bằng 0,312, so với 0,248 của cách chỉ lấy sản phẩm phổ biến cùng danh mục. Thứ tự dự phòng cũng ảnh hưởng lớn: đưa luật
danh mục lên quá sớm làm điểm giảm xuống 0,232.

*Chuyển lượt:* “Để thấy các nhánh này phối hợp với nhau thế nào, bạn Dương sẽ giới thiệu ứng dụng demo.”

---

## Phần 5 — Dương (slide 24–25 và demo trực tiếp)

### Slide 24 — Demo khách và thành viên (30″)

Đây là hai tình huống trong ứng dụng demo. Ở phía khách, mỗi lượt bấm xem làm phiên có thêm thông tin và danh sách gợi ý
theo phiên được cập nhật. Khi thêm vào giỏ, khung bên phải hiện gợi ý mua kèm từ luật FP-Growth. Ở phía thành viên, khung
“Hệ thống đã làm gì” cho biết người dùng thuộc nhóm nào và dùng mô-đun nào; nhãn tím trên mỗi thẻ cho thấy thứ hạng của
sản phẩm trong ALS, mô hình theo nội dung, xu hướng, mô-đun nhắc lại và co-visitation click→mua.

### Slide 25 — Chuyển trạng thái và trang đánh giá (20″)

Demo cũng cho thấy một người đang xem với tư cách khách có thể đăng ký thành viên mà không mất chuỗi sản phẩm vừa xem.
Hệ thống dùng chuỗi đó để bắt đầu tạo hồ sơ gợi ý. Luồng đăng ký này minh hoạ khả năng của ứng dụng; nhóm chưa có phép
đánh giá riêng trên dữ liệu đăng ký thật, vì REES46 không cung cấp trạng thái đăng nhập.

Bây giờ em xin chạy trực tiếp.

### Demo trực tiếp (khoảng 2′40″)

Chuyển sang tab http://localhost:8501/?present=1. Khung tím phía trên là chế độ thuyết trình 7 bước; bấm **Tiếp** để
sang bước sau. Mỗi bước tự đặt trạng thái, nên không cần thao tác tay trừ những chỗ ghi “bấm”.

| Bước | Màn hình | Lời nói | Thao tác |
|---|---|---|---|
| 1 · Khách mới vào (15″) | Khung “Hệ thống đã làm gì”, hàng Đang thịnh hành | “Khách chưa xem gì nên hệ thống chỉ có thể gợi ý sản phẩm thịnh hành 7 ngày; đây cũng là thứ người dùng chưa có lịch sử nhận được.” | — |
| 2 · Khách có phiên (35″) | Hàng Gợi ý cho phiên hiện tại | “Khách đã xem hai điện thoại; LightGBM xếp lại ứng viên từ co-visitation và Item2Vec.” | **Bấm Xem** trên một thẻ, đóng hộp xem nhanh: “Chỉ một lượt xem, hàng gợi ý đã đổi ngay.” |
| 3 · Thêm vào giỏ (20″) | Cột Giỏ hàng bên phải, phần Mua kèm | “Giỏ có hai sản phẩm; phần Mua kèm lấy từ luật FP-Growth, kèm tỉ lệ khách mua giỏ này cũng mua.” | — |
| 4 · Đăng ký từ phiên (20″) | Lời chào, hàng Gợi ý cho bạn | “Khách đăng ký: hồ sơ content-based dựng từ chính các sản phẩm vừa xem, không phải khai báo lại.” | — |
| 5 · Thành viên nhiều lịch sử (40″) | Khung định tuyến, nhãn tím trên thẻ | “Người này có 25 tương tác nên vào nhóm nhiều lịch sử; bộ định tuyến kết hợp năm mô-đun. Nhãn tím là thứ hạng trong từng mô-đun. Nhãn ‘Co-vis click→mua’ chỉ xuất hiện ở sản phẩm người này chưa từng tương tác, tức phần khám phá. Thời gian trả lời chỉ vài mili giây.” | Chỉ vào ô thời gian (ms) ở góc khung |
| 6 · Thành viên ít lịch sử (15″) | Khung định tuyến: nhóm light | “Với 1–4 tương tác, hồ sơ mỏng nên thịnh hành được kết hợp vào để không chỉ gợi ý lại sản phẩm đã xem.” | — |
| 7 · Trang Đánh giá (15″) | Ba ô số liệu đầu trang | “Trang Đánh giá đọc trực tiếp kết quả test: 0,324 cho thành viên, 0,345 cho khách, 0,312 cho mua kèm, kèm khoảng tin cậy.” | Bấm **Mở trang Đánh giá** |

Quay lại PDF ở slide 26.

*Chuyển lượt:* “Bạn Toàn sẽ tổng kết và nêu các hạn chế của nhóm.”

---

## Phần 6 — Toàn (slide 26–30)

### Slide 26 — Kết luận (45″)

Tóm lại, với người dùng có lịch sử, cấu hình cuối đạt 0,324 so với 0,254 của ALS đơn lẻ; mô hình theo phiên đạt 0,345 so
với 0,262 của co-visitation, và 0,356 khi thêm ALS; nhánh mua kèm đạt 0,312 so với 0,248; với người chưa có lịch sử, xét
sản phẩm mới, co-visitation đạt 0,379 so với 0,185 của xu hướng.

Loại sự kiện và thời điểm là tín hiệu mạnh cho người có lịch sử, nhưng gần như không thêm gì trong một phiên, vì số bước
kể từ lần xem đã mang phần lớn thông tin đó. Với sản phẩm chưa từng tương tác, co-visitation tách theo loại sự kiện đưa
kết quả từ 0,175 lên 0,189; đây là cải thiện rõ nhất cho phần khám phá, nhưng mức tuyệt đối vẫn thấp nên đây vẫn là điểm
cần cải thiện.

### Slide 27 — Nhược điểm và hạn chế (60″)

Nhóm muốn nói rõ các giới hạn khi đọc kết quả.

Thứ nhất, đây là đánh giá ngoại tuyến trên một tuần, chưa phải thử nghiệm A/B với người dùng thật.

Thứ hai, về quy mô dữ liệu: máy của nhóm có 14 GB RAM, nên nhóm ưu tiên chạy toàn bộ tháng 11 cho nhánh người dùng có
lịch sử, vì ở nhánh này độ dài lịch sử của từng người là yếu tố quyết định. Nhánh phiên và giỏ hàng chỉ dùng tín hiệu
trong phiên, nên được đánh giá trên mẫu 5%, khoảng 89 nghìn truy vấn kiểm tra. Khi tăng dữ liệu huấn luyện từ 45 nghìn
lên 81 nghìn phiên, kết quả gần như không đổi, nên nhóm tin rằng kết luận so sánh sẽ giữ nguyên trên toàn bộ dữ liệu;
nhưng con số tuyệt đối có thể khác đôi chút.

Thứ ba, hệ thống còn thiên lệch về sản phẩm phổ biến, và phần lớn lợi thế với người có lịch sử đến từ gợi ý lại sản phẩm
cũ.

Cuối cùng, nhánh theo phiên đã chạm trần khoảng 0,356 với các tín hiệu hiện có. Lý do là tập ứng viên chỉ chứa khoảng 55%
sản phẩm đúng; nhóm đã thử mở rộng tập này, thêm dữ liệu và thêm cây, nhưng đều tăng không quá 0,001. Muốn vượt mức này
cần một nguồn ứng viên khác, như mô hình chuỗi, và đó là hướng phát triển tiếp theo.

### Slide 28 — Hướng phát triển (25″)

Bước tiếp theo của nhóm là xếp hạng lại để tăng đa dạng và giảm thiên lệch phổ biến, đưa bản LightGBM có ALS vào demo và
tăng độ phủ của tập ứng viên, thử mô hình chuỗi khi có GPU, đánh giá nhóm chưa có lịch sử cùng với bộ định tuyến, chạy
nhánh phiên và mua kèm trên toàn bộ tháng 11, và thử nghiệm trực tuyến nếu có điều kiện.

### Slide 29 — Phân công công việc (20″)

Nhóm chia việc theo các phần của hệ thống, mỗi người phụ trách trọn một phần từ cài đặt, thực nghiệm đến viết báo cáo cho
phần đó. Khôi phụ trách xử lý dữ liệu, chạy toàn bộ tháng 11, nhánh theo phiên và các mô-đun dùng loại sự kiện. Dương phụ
trách phân tích dữ liệu, ALS, gợi ý theo nội dung, bộ định tuyến và demo. Toàn phụ trách khảo sát tài liệu, giao thức
đánh giá, gợi ý mua kèm, nhóm chưa có lịch sử và tổng hợp báo cáo, slide. Cả nhóm cùng thống nhất bài toán, đọc chéo kết
quả và chuẩn bị thuyết trình.

### Slide 30 — Kết thúc (10″)

Nhóm em xin cảm ơn thầy cô và các bạn đã lắng nghe. Nhóm rất mong nhận được câu hỏi và góp ý, đặc biệt về cách đánh giá
sản phẩm mới đối với từng người dùng và cách cải thiện chất lượng gợi ý trong thực tế.

---

## Rút gọn khi bị giới hạn thời gian

Sáu mục dưới đây tiết kiệm khoảng 4′30″ (còn khoảng 17 phút); các slide vẫn chiếu nhưng chỉ nói một câu:

1. Slide 5–6: chỉ nói “REES46, tháng 10–11/2019, ba loại sự kiện xem / thêm giỏ / mua” (tiết kiệm 50″).
2. Slide 11: “Đây là các phương pháp nền tảng, chi tiết trong báo cáo” (40″).
3. Slide 14–15: chỉ giữ câu đầu mỗi slide (45″).
4. Slide 18: chỉ đọc 0,263 → 0,318 → 0,324 (30″).
5. Demo: chỉ chạy bước 2 (bấm Xem), bước 5 (nhãn tím) và bước 7 (1′30″ thay vì 2′40″).
6. Slide 28–29: chỉ chiếu, không đọc (35″).

Nếu chỉ có đúng 15 phút: làm thêm bước 7 dưới đây (còn khoảng 15 phút 30 giây).

7. Bỏ demo trực tiếp, chỉ trình bày bằng ảnh ở slide 24–25 (tiết kiệm thêm khoảng 1′30″ so với demo rút gọn ở mục 5).

---

## Chuẩn bị hỏi đáp

Người trả lời chính ghi trong ngoặc; ai nắm rõ hơn thì bổ sung.

**1. Vì sao không dùng mô hình học sâu (GRU4Rec, SASRec)?** (Khôi)
Máy của nhóm không có GPU và có 14 GB RAM. Nhóm ưu tiên các mô hình chạy được trên toàn bộ tháng 11 và đánh giá được
chặt chẽ. Kết quả cũng cho thấy hướng này đáng thử tiếp: nhánh phiên bị giới hạn bởi tập ứng viên (54,7% chứa sản phẩm
đúng), nên một mô hình chuỗi làm nguồn ứng viên mới là bước tiếp theo hợp lý.

**2. Mẫu 5% có đại diện không?** (Khôi)
Mẫu lấy theo người dùng nên giữ trọn lịch sử và phiên. Nhánh người dùng chạy trên toàn bộ tháng 11. Với nhánh phiên, tăng
dữ liệu huấn luyện từ 45 nghìn lên 81 nghìn phiên chỉ thay đổi khoảng +0,0003, và khoảng tin cậy trên 89.460 truy vấn là
±0,005, nên kết luận so sánh khó thay đổi.

**3. Điểm cao có phải chỉ vì gợi ý lại sản phẩm cũ?** (Khôi)
Một phần đúng, nhóm đã nêu ở slide 20 và 27. Vì vậy nhóm đo thêm giao thức chỉ sản phẩm mới: cấu hình cuối đạt 0,189 so
với 0,153 của xu hướng, chênh lệch có ý nghĩa thống kê (p < 0,001).

**4. Ngưỡng 5 tương tác để chia nhóm lấy từ đâu? Trọng số 1/3/5 và chu kỳ bán rã 7 ngày?** (Dương)
Đều được chọn trên tuần xác thực 17–23/11, rồi tuần kiểm tra chỉ chạy một lần, để tránh chọn tham số theo kết quả test.

**5. Vì sao kết hợp theo thứ hạng thay vì cộng điểm?** (Dương)
Điểm của ALS, content-based và xu hướng nằm trên các thang khác nhau, cộng trực tiếp phải chuẩn hoá và dễ lệch. Kết hợp
theo thứ hạng (reciprocal rank có trọng số) chỉ dùng vị trí, nên sản phẩm được nhiều mô-đun xếp cao sẽ lên đầu.

**6. Có rò rỉ dữ liệu giữa train và test không?** (Toàn)
Dữ liệu chia theo thời gian: mọi đặc trưng và mô hình chỉ dùng sự kiện trước thời điểm dự đoán; cấu hình chốt trên tuần
xác thực, sau đó huấn luyện lại trên dữ liệu trước 24/11 và kiểm tra một lần trên tuần 24–30/11.

**7. Dữ liệu không có cờ đăng nhập, sao biết ai là khách, ai là thành viên?** (Toàn)
Nhóm coi “chưa có lịch sử trước tuần kiểm tra” là khách hoặc người mới, và chia thành viên theo số tương tác trước đó.
Trong demo, ba vai được mô phỏng; nhóm đã nêu đây là hạn chế ở slide 27.

**8. Sản phẩm mới hoàn toàn (chưa ai tương tác) thì sao?** (Dương)
ALS và co-visitation không gợi ý được sản phẩm chưa có tương tác. Mô hình theo nội dung dùng danh mục, thương hiệu, giá
nên vẫn xếp được các sản phẩm này; đây là lý do giữ content-based trong hệ lai.

**9. Vì sao dùng FP-Growth cho mua kèm mà không dùng lọc cộng tác?** (Toàn)
Giỏ hàng rất ngắn và thưa; luật kết hợp cho kết quả dễ giải thích (“23% khách mua giỏ này cũng mua…”), và khi thiếu luật
thì có thứ tự dự phòng. Kết quả 0,312 so với 0,248 của phổ biến cùng danh mục.

**10. Vì sao không có A/B test?** (Toàn)
Nhóm không có hệ thống thật để thử nghiệm. Nhóm thay bằng đánh giá ngoại tuyến theo thời gian với khoảng tin cậy và
kiểm định ghép cặp; A/B test nằm trong hướng phát triển.

**11. Hệ thống có thiên lệch về sản phẩm phổ biến không?** (Khôi)
Có: khoảng 90% gợi ý thuộc 1% sản phẩm phổ biến nhất, độ phủ danh mục khoảng 2,6%. Hướng xử lý là xếp hạng lại để tăng
đa dạng (MMR) và báo cáo đánh đổi giữa độ chính xác và độ phủ.

**12. Demo có chạy kịp thời gian thực không?** (Dương)
Mô hình huấn luyện sẵn và lưu trong `artifacts/models.pkl`; mỗi lần gợi ý cho thành viên mất khoảng vài mili giây, hiển
thị ngay trong khung “Hệ thống đã làm gì”.
