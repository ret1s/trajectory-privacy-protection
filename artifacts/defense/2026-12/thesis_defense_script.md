# Lời trình bày bảo vệ luận văn của Ngô Minh Hạnh

Lịch 25 phút 30 giây dành cho phần trình bày, tính từ trang 1. Lời chào và trao đổi với thầy nằm ngoài đồng hồ. Dùng lời ngắn khi bấm giờ, mở bản đầy đủ để ôn lập luận và công thức.

| Thời gian | Trang chiếu | Nội dung | Thời lượng |
|---|---|---|---:|
| 0:00–2:30 | 1–4 | Giới thiệu | 2:30 |
| 2:30–4:30 | 5–6 | Công trình liên quan và Geo-I | 2:00 |
| 4:30–5:45 | 7–9 | Bài toán và khung đánh giá | 1:15 |
| 5:45–9:45 | 10–14a | Kiến trúc và chuyến đi minh họa | 4:00 |
| 9:45–10:45 | 14b | Ý tưởng chứng minh | 1:00 |
| 10:45–16:45 | 15–20 | Chứng minh tính riêng tư | 6:00 |
| 16:45–18:45 | 21–23 | Chất lượng dịch vụ | 2:00 |
| 18:45–19:45 | 24 | Thiết lập thực nghiệm | 1:00 |
| 19:45–24:15 | 25–29 | Kết quả và vai trò từng thành phần | 4:30 |
| 24:15–25:00 | 30 | Giới hạn và hướng phát triển | 0:45 |
| 25:00–25:30 | 31 | Kết luận | 0:30 |

Trang 2 và 3 mở bằng tiêu đề. Bấm một lần ở ký hiệu [Mở] rồi theo ba lần bấm đã đánh số. Các trang còn lại theo số bấm trong lời nói. Ở trang 11, bản đồ REM hiện ở lần bấm thứ hai. Dùng “Tiếp 13” tại 12a và “Tiếp 23” tại 22 để bỏ qua hai hình tùy chọn.

### Trước khi bắt đầu · Ngoài thời gian trình bày

Dạ, em chào thầy ạ.

Hôm nay em có chuẩn bị phần trình bày tổng quan về luận văn trong khoảng 25 phút, trong đó em sẽ tập trung vào phương pháp đề xuất, phần chứng minh toán học và kết quả thực nghiệm.

Trong quá trình trình bày, nếu có nội dung nào cần làm rõ thì thầy cứ ngắt lời em để mình trao đổi thêm ạ.

Dạ, nếu được thì em xin phép bắt đầu.

## 1. Mở đầu · 0:00–0:12

Dạ, em xin trình bày đề tài luận văn thạc sĩ của mình là Bảo vệ tính riêng tư về quỹ đạo cho người dùng dịch vụ dựa trên vị trí.

## 2. Bối cảnh và phạm vi bài toán · 0:12–0:55

> Mở nội dung, rồi lần lượt chỉ đường đi, trạm sạc và máy chủ.

**[Mở]** Các dịch vụ dựa trên vị trí, hay LBS, giúp người dùng tìm đường, dẫn đường và tìm kiếm các địa điểm quan tâm, gọi tắt là POI. Google Maps và Apple Maps là hai ví dụ quen thuộc.

**[Bấm 1]** Để giữ riêng tư khi dẫn đường, ta có thể tải trước bản đồ và dùng GPS ngay trên thiết bị.

**[Bấm 2]** Nhưng nếu đang đi mà cần một trạm sạc vừa thuận đường vừa còn khả dụng thì sao?

**[Bấm 3]** Lúc này, ứng dụng cần thường xuyên hỏi máy chủ LBS để cập nhật thông tin. Luận văn tập trung bảo vệ tính riêng tư về quỹ đạo khi người dùng truy vấn liên tục các địa điểm quan tâm, hay Continuous POI Queries.

## 3. Tại sao cần bảo vệ tính riêng tư về quỹ đạo? · 0:55–1:37

> Bấm mở nội dung trước khi nói về GPS. Chỉ lần lượt một điểm, đường đi và kết quả nghiên cứu.

**[Mở]** Thông thường, người dùng gửi tọa độ GPS hiện tại đến máy chủ LBS để nhận kết quả truy vấn.

**[Bấm 1]** Một vị trí riêng lẻ có thể chưa nói lên nhiều điều. Ở gần bệnh viện, ta có thể đến khám, làm việc hoặc thăm người thân.

**[Bấm 2]** Nhưng từ cả lịch sử truy vấn, nhà cung cấp có thể tái dựng quỹ đạo và suy ra thói quen, nơi ở hoặc nơi làm việc.

**[Bấm 3]** Nghiên cứu của de Montjoye và cộng sự năm 2013 trên 1,5 triệu người cho thấy chỉ bốn quan sát ngẫu nhiên về vị trí và thời gian đã phân biệt được khoảng 95% dấu vết trong tập dữ liệu này.

## 4. Vấn đề nghiên cứu và đóng góp của luận văn · 1:37–2:30

> Trình bày hai vấn đề ở cột trái rồi nối sang hai đóng góp.

Em nhận thấy hai vấn đề chính.

**[Bấm 1]** Thứ nhất, khác biệt về mục tiêu, giả thiết, dữ liệu công bố và thước đo khiến các phương pháp khó so sánh.

**[Bấm 2]** Thứ hai, dù từng vị trí đã được bảo vệ, tương quan không gian và thời gian vẫn có thể làm lộ quỹ đạo. Tăng mức bảo vệ còn có thể làm giảm chất lượng dịch vụ.

**[Bấm 3]** Từ đó, đóng góp thứ nhất của em là hệ thống hóa bài toán và đề xuất khung đánh giá chung gồm các kịch bản suy luận, mô hình toán học và thước đo tương ứng.

**[Bấm 4]** Thứ hai là đề xuất phương pháp GeoI-BQ với bảo đảm toán học cho cả phiên và đánh giá sự đánh đổi giữa tính riêng tư, chất lượng dịch vụ và chi phí truy vấn.

Em xin chuyển sang các công trình liên quan.

## 5. Ba cách bảo vệ truy vấn vị trí liên tục · 2:30–3:17

> Chỉ gói quan sát của từng phương pháp. Màu thật và giả chỉ để minh họa.

Em chọn ba công trình đại diện cho ba cách bảo vệ truy vấn vị trí liên tục.

**[Bấm 1]** TransProtect thay vị trí thật bằng một vị trí giả. Phương pháp này xét lịch sử di chuyển và ràng buộc trên mạng đường để tạo ra một quỹ đạo giả hợp lý.

**[Bấm 2]** Semantic Correlation vẫn gửi vị trí thật, kèm các điểm giả được chọn theo tương quan về thời gian và ngữ nghĩa địa điểm. Người quan sát phải tìm ra điểm thật trong gói.

**[Bấm 3]** Fake-query Insertion còn chèn những gói hoàn toàn giả giữa các lần hỏi thật. Như vậy, người quan sát phải xác định cả gói nào thật lẫn điểm nào trong gói đó là thật.

## 6. Khoảng trống nghiên cứu · 3:17–4:30

> A và B ở hình bên trái là hai dạng đầu ra. Khi chuyển sang Geo-I, dùng x và x phẩy cho hai vị trí thật để tránh nhầm ký hiệu.

**[Bấm 1]** Vấn đề đầu tiên là so sánh thế nào. Ở hình A, gói chứa vị trí thật nên ta đo được tỷ lệ chọn đúng điểm ấy.

**[Bấm 2]** Ở hình B, GPS thật có thể nằm ngoài cả năm điểm. Chọn điểm nào cũng sai, dù ta vẫn có thể ước lượng vị trí rất gần GPS. Một thước đo dùng được cho cả hai là sai số định vị.

**[Bấm 3]** Sai số ấy chưa cho biết người dùng có tìm đúng địa điểm và phải trả bao nhiêu chi phí.

**[Bấm 4]** Về riêng tư, em chọn Geo-Indistinguishability, gọi tắt là Geo-I, do Andrés và cộng sự đề xuất năm 2013. Giả sử người dùng ở một trong hai vị trí. Với cùng kết quả quan sát, ta so hai xác suất sinh ra kết quả đó. Hai vị trí càng gần nhau, tỷ số này càng phải gần một, nên càng khó phân biệt.

Nếu máy chủ xem cả lịch sử, mức tiết lộ sẽ tích lũy thế nào? Trước khi trả lời bằng GeoI-BQ, em xin trình bày khung đánh giá chung.

## 7. Mô hình bài toán và bên quan sát · 4:30–4:50

> Theo sơ đồ từ dữ liệu riêng đến bộ suy luận.

**[Bấm 1]** Người dùng di chuyển theo quỹ đạo X và có nhu cầu tìm kiếm ký hiệu là Psi. **[Bấm 2]** Cơ chế M tạo truy vấn đã bảo vệ. **[Bấm 3]** Máy chủ thấy lịch sử tương tác O.

**[Bấm 4]** Kết hợp với bản đồ và lịch gửi công khai, **[Bấm 5]** máy chủ có thể suy ra điều gì?

## 8. Bốn mục tiêu bảo vệ và mười kịch bản suy luận · 4:50–5:18

> Chỉ năm tình huống màu xanh sau khi đã đối chiếu hai cặp.

**[Bấm 1]** Em xây dựng mười kịch bản từ bốn nhóm mục tiêu gồm vị trí và quỹ đạo, danh tính, chuyển động tương lai và nội dung truy vấn.

**[Bấm 2]** S1 và S3 cùng định vị, một bên xem một gói, bên kia xem cả chuyến.

**[Bấm 3]** S6 dự đoán đích khi đang đi, còn S10 xác định điểm cuối sau chuyến đi.

**[Bấm 4]** Năm kịch bản màu xanh đối chiếu được trực tiếp với GPS nên là trọng tâm.

## 9. Khung đánh giá chung · 5:18–5:45

> Theo ba cột. Nêu hai tham số ngay sau chi phí.

**[Bấm 1]** Em đo sai số định vị và tỷ lệ đoán trúng trong 100 mét. **[Bấm 2]** Recall cho biết ta tìm lại được bao nhiêu trong năm địa điểm chuẩn. **[Bấm 3]** Em cũng đo chi phí trao đổi. Tùy ứng dụng, ta có thể đổi cả bán kính 100 mét lẫn số địa điểm dùng để tính Recall.

**[Bấm 4]** Em giữ cùng chuyến, nhu cầu và cửa sổ quan sát. **[Bấm 5]** Mỗi phương pháp giữ cách gửi riêng.

## 10. GeoI-BQ giải quyết hai vấn đề nào? · 5:45–6:11

> Chỉ vị trí xe và mốc Z, rồi lần lượt chỉ hai trạm.

**[Bấm 1]** Đóng góp thứ hai của em là GeoI-BQ. Nếu hỏi ngay tại điểm nhiễu, máy có thể tìm thấy trạm B gần điểm đó nhưng bỏ sót trạm A gần xe.

**[Bấm 2]** Geo-I cho ta bảo đảm toán học ở từng vị trí. Qua nhiều lần dùng GPS, mức tiết lộ vẫn có thể tích lũy.

## 10a. Từ GPS trên thiết bị đến danh sách trạm sạc · 6:11–6:25

[Sơ đồ GeoI-BQ](thesis_defense_script.pdf#nameddest=slide10a) · [Hình gốc](beamer/architecture_flow.tex)

> Theo hàng trên từ trái sang phải rồi theo phản hồi về thiết bị.

Em giải quyết hai vấn đề này qua ba bước. Bảo vệ vị trí, lập kế hoạch truy vấn, rồi truy hồi và xếp hạng trên thiết bị. Chỉ các khung Q được gửi đi.

## 11. Khi nào thiết bị tạo mốc mới hoặc giữ mốc cũ? · 6:25–7:15

> Theo nhánh cam. Bấm lần hai để xem bản đồ mô phỏng, lần ba trở về phép thử giữ hay đổi.

**[Bấm 1]** Ở bước đầu, REM tạo một mốc Z trên mạng đường theo nguyên lý Geo-I. Vị trí gần GPS có trọng số cao hơn, nhưng vị trí xa vẫn có thể được chọn. Trong ví dụ này, máy lấy được mốc ở mét thứ 100.

![11R · REM trên mạng đường](architecture_review/figures/rem.pdf)

**[Bấm 2]** Trên bản đồ mô phỏng, xác suất mốc nằm trong bán kính 500 mét chỉ khoảng 66%.

**[Bấm 3]** Nếu mốc cũ còn phù hợp, em muốn giữ nó. Nhưng chính quyết định này cũng dùng GPS. Vì vậy, máy cộng nhiễu Laplace vào khoảng cách đến mốc cũ. Nếu kết quả vượt 200 mét, máy tạo mốc mới. Đó là noisy reuse.

**[Bấm 4]** Cả phép thử lẫn việc tạo mốc đều dùng chung ngân sách riêng tư của phiên.

## 11a. Biết mốc Z, xe có thể ở đâu? · 7:15–7:30

![Biết mốc Z, xe có thể ở đâu?](architecture_review/figures/grid.pdf)

> Chuyển sang màu xanh lá. Chỉ lưới bên trái và các điểm đại diện bên phải.

Z có thể xa xe. Vậy biết Z rồi, xe có thể ở đâu? Ở bước hai, em ước lượng xác suất trên 890 ô đường. Phân phối này gọi là belief.

## 11b. Belief thay đổi thế nào khi xe di chuyển? · 7:30–7:53

![Belief thay đổi thế nào khi xe di chuyển?](architecture_review/figures/heat.pdf)

> Đi từ trái sang phải theo ô 505.

REM cho biết nếu xe ở một vị trí thì khả năng sinh ra Z là bao nhiêu. Lọc Bayes giúp em suy ngược lại. Máy dự đoán theo chuyển động rồi cập nhật bằng mốc mới. Ở ô 505, xác suất tăng từ khoảng 5% lên 28% mà không cần đọc lại GPS.

## 12. Từ ước lượng vị trí đến quyết định chọn đoạn Q · 7:53–8:34

> Theo ba khung phía trên, rồi bảng điểm bên trái và hai thanh bên phải. Đây là ví dụ tính tay.

**[Bấm 1]** Từ mạng đường và lịch sử truy vấn, máy lập các đoạn khả thi. Mỗi đoạn có ba khung, mỗi khung năm điểm Q, gửi cách nhau 20 giây.

**[Bấm 2]** Máy ưu tiên đoạn có thể tìm được nhiều địa điểm hữu ích ở nơi xe có khả năng xuất hiện. Theo belief trên hình, A có điểm cao hơn B.

**[Bấm 3]** Nhưng nếu luôn chọn đoạn tốt nhất, lựa chọn đó có thể làm lộ belief.

**[Bấm 4]** Vì vậy, Query Kernel chỉ cho belief điều chỉnh xác suất nền trong giới hạn. A tăng từ 50 lên 55%, B vẫn còn 45%. Máy lấy mẫu theo phân phối này.

## 12a. Ở giây 60, máy chọn đoạn nào trong 52 phương án? · 8:34–8:50

![Ở giây 60, máy chọn đoạn nào trong 52 phương án?](architecture_review/figures/segments.pdf)

> Chỉ đoạn 40 rồi đoạn 48. Bấm “Tiếp 13” nếu bỏ qua hình phóng to.

Ở giây 60 có 52 đoạn khả thi. Đoạn 40 có điểm cao nhất, nhưng máy lấy mẫu được đoạn 48. Sau ba lần gửi, máy thu thêm 17 địa điểm.

## 12b. Một điểm truy vấn đi qua ba khung như thế nào? · Tùy chọn

![Một điểm truy vấn đi qua ba khung như thế nào?](architecture_review/figures/track.pdf)

> Chỉ mở khi cần minh họa đường đi của từng Q. Dành khoảng 12 giây.

Ở đoạn 40, điểm thứ tư dừng lại. Với đoạn 48, điểm ấy đi tiếp ở giây tám mươi và một trăm. Máy đã chọn cả ba vị trí từ giây sáu mươi.

## 13. Máy chủ trả địa điểm, thiết bị xếp hạng theo GPS thật · 8:50–9:13

> Chuyển sang màu xanh dương. Theo chiều mũi tên, rồi chỉ ba hàng mã trạm.

**[Bấm 1]** Ở bước ba, máy gửi lần lượt từng khung Q và hỏi cả sáu loại địa điểm để không nói trực tiếp người dùng cần gì.

**[Bấm 2]** Máy gộp, bỏ trùng và lưu kết quả.

**[Bấm 3]** GPS thật và nhu cầu riêng giúp lọc, xếp hạng ngay trên thiết bị. Trong sáu trạm này, trạm 2 gần xe nhất.

## 14. Giữ mốc Z vẫn có thể chọn một đoạn Q mới · 9:13–9:26

> Lướt qua theo hàng màu cam và xanh lá.

**[Bấm 1]** Ban đầu, máy tạo mốc. **[Bấm 2]** Hai lần sau chỉ gửi tiếp. **[Bấm 3]** Máy đổi mốc hai lần. **[Bấm 4]** Đến giây 180, máy giữ mốc nhưng chọn đoạn mới.

## 14a. Hai bước lấy mẫu bảo vệ thông tin nào? · 9:26–9:45

![Hai bước lấy mẫu bảo vệ thông tin nào?](architecture_review/figures/timeline.pdf)

> Chỉ hàng mốc Z, hàng đoạn Q rồi hàng khung gửi. Dừng ở câu hỏi cuối hình.

Nhìn lại, em dùng ngẫu nhiên hóa ở hai nơi, khi tạo và cập nhật mốc Z, rồi khi chọn đoạn Q. Belief nối hai bước ấy. Máy chủ không thấy GPS, nhưng từ cả chuỗi truy vấn, máy chủ có thể suy ra bao nhiêu về quỹ đạo?

## 14b. Thông tin từ GPS đi đến máy chủ như thế nào? · 9:45–10:45

[Đường đi của thông tin](thesis_defense_script.pdf#nameddest=slide14b) · [Hình gốc](beamer/proof_strategy.tex)

> Từ sơ đồ, đi theo nhánh cam rồi nhánh xanh lá. Lần bấm cuối mới chỉ vào tỷ số.

Geo-I giới hạn khả năng phân biệt hai vị trí thật khi thấy cùng một đầu ra. Em mở rộng câu hỏi đó cho hai quỹ đạo và cùng một chuỗi tương tác. Em xét từ hai phía.

**[Bấm 1]** Ở đầu vào, chỉ REM và noisy reuse trực tiếp dùng GPS để tạo truy vấn. Em giới hạn mức tiết lộ của từng bước và cả phiên. Các bước sau chỉ dùng lịch sử đã bảo vệ và thông tin công khai nên kế thừa bảo đảm này.

**[Bấm 2]** Ở đầu ra, belief giúp chọn đoạn hữu ích. Nếu giữ nguyên lịch sử, liệu hai belief rất khác nhau vẫn có thể chọn cùng một đoạn với xác suất gần nhau? Nếu được, ta có thêm một cận độc lập với khoảng cách.

**[Bấm 3]** Cả hai cùng trả lời một câu hỏi. Với tuyến X hoặc X phẩy, xác suất máy chủ thấy cùng chuỗi O chênh nhau tối đa bao nhiêu lần? Em bắt đầu với REM.

### Ôn phản biện · Không tính giờ

**Đã có Geo-I, vì sao còn cần chứng minh cận cho kênh Q?**

Dạ, riêng Geo-I đã cho em một cận cho cả phiên nếu các bước tạo truy vấn chỉ xử lý tiếp lịch sử được bảo vệ và thông tin công khai. Điểm hạn chế là cận này tăng theo hàm mũ của khoảng cách giữa hai quỹ đạo. Khi hai tuyến ở xa nhau, em vẫn muốn giới hạn mức thiên lệch của cùng một quan sát. Vì vậy, em kiểm soát xác suất chọn cùng một đoạn Q với hai belief khác nhau, trên cùng lịch sử mở rộng. Ghép các cận có điều kiện qua cả phiên cho em một giới hạn không phụ thuộc khoảng cách. Hai cách lập luận cùng áp dụng cho một chuỗi nên em dùng cận chặt hơn.

> Trên hình, tỷ số được viết cho một chuỗi O có xác suất dương dưới cả hai giả thuyết. Ở Định lý 3.1, ta so sánh xác suất của cùng một sự kiện O ∈ B, bằng bất đẳng thức không cần phép chia, nên vẫn xét được trường hợp mẫu bằng 0. Hai cận không đòi hỏi hai nhánh độc lập về xác suất.

## 15. REM bảo toàn Geo-I trên mạng đường · 10:45–11:41

> Quay về ba mốc ở trang 11. Đổi GPS nhưng giữ nguyên đầu ra cần so sánh. Z là biến nội bộ.

**[Bấm 1]** REM ưu tiên mốc gần. Nếu quá thiên về vị trí thật, một thay đổi nhỏ của GPS có thể làm xác suất tạo ra cùng một mốc thay đổi rất mạnh.

**[Bấm 2]** Giả sử GPS ở mét số không hoặc mét thứ ba mươi. Cùng mốc một trăm mét, hai xác suất là 33,15% và 38,62%. Tỷ số khoảng 1,165, dưới cận 1,35 của Geo-I.

**[Bấm 3]** Vì sao đúng với mọi mốc? Theo bất đẳng thức tam giác, khoảng cách đến mỗi ứng viên thay đổi nhiều nhất bằng độ dịch GPS. Ta chặn được cả trọng số lẫn tổng chuẩn hóa. Mỗi tỷ số đóng góp một nửa số mũ. Đó là lý do dùng u chia hai. Nhân hai cận rồi cộng trên các mốc thuộc cùng một sự kiện, ta được cận Geo-I. Mỗi mốc mới tính một đơn vị ngân sách.

## 16. Từ phép thử giữ mốc đến ngân sách cả phiên · 11:41–12:51

> Giữ nguyên mốc cũ. Chỉ hai đỉnh rồi vùng bên phải vạch 200 m. Xác suất là diện tích dưới từng đường cong về phía đó, kể cả phần đuôi ngoài hình.

**[Bấm 1]** Mốc đã được bảo vệ, sao còn phải làm nhiễu phép thử? Với ngưỡng hai trăm mét, xe cách mốc 190 mét luôn giữ, còn 210 mét luôn đổi. Chỉ riêng quyết định này đã phân biệt được hai trường hợp.

[Biểu đồ Laplace trong lời trình bày](thesis_defense_script.pdf#nameddest=slide16) · [Hình gốc](beamer/laplace.tex)

**[Bấm 2]** Sau khi thêm nhiễu Laplace, nhìn diện tích bên phải ngưỡng. Xác suất lấy mốc mới là khoảng 45% và 55%. Cả hai vị trí đều có thể dẫn đến cùng quyết định.

**[Bấm 3]** Với cùng mốc cũ, độ chênh hai khoảng cách không vượt quá độ dịch GPS. Đó là tính chất Lipschitz hệ số một. Từ dạng hàm mũ của Laplace, em chặn được tỷ số mật độ. Tích phân trên cùng một phía của ngưỡng vẫn giữ cận này.

**[Bấm 4]** Phép thử tốn một đơn vị, đổi mốc tốn thêm một. Máy chỉ đọc GPS nếu đủ chi cho nhánh tốn nhất. Lấy log của tích các tỷ số có điều kiện biến phép nhân thành phép cộng. Thay mỗi khoảng cách bằng độ lệch lớn nhất giữa hai tuyến, rồi dùng giới hạn hai mươi ba đơn vị, ta được cận phía GPS.

## 17. Belief ảnh hưởng thế nào đến xác suất chọn đoạn Q? · 12:51–13:49

> Đoạn 48 thuộc chuyến mô phỏng. Để tính tay, trở lại hai đoạn A và B ở trang 12.

**[Bấm 1]** Vì sao vẫn giữ cơ hội cho đoạn 48? Nếu đổi belief mà một đoạn từ có thể chọn thành không thể chọn, ta không còn chặn được tỷ số xác suất. Vì vậy, với cùng lịch sử mở rộng, ta giữ chung tập đoạn và phân phối nền.

**[Bấm 2]** Hai belief ưu tiên ngược nhau cho xác suất chọn A là 55% và 45%. Tỷ số khoảng 1,22.

**[Bấm 3]** Em trừ điểm trung bình để các điều chỉnh bù nhau. Vì điểm và trung bình đều từ không đến một, xác suất nằm giữa hai mức trên hình và luôn dương. Chia cận trên cho cận dưới, trọng số nền triệt tiêu. Muốn tỷ số không vượt một cộng epsilon, em giải ngược ra alpha. Lần đầu, cận là 1,5. Em dùng cận từng lần này để xét cả phiên.

## 18. Hợp thành qua nhiều đoạn khi chưa biết thời lượng · 13:49–14:32

> Theo bốn nhóm khung rồi chỉ phần 80% trên thanh ngân sách.

**[Bấm 1]** Nhiều lần chọn có thể làm lộ thêm thông tin. Mỗi đoạn ba khung chỉ lấy mẫu một lần. Đến giây 180, bốn lần chọn cho cận gần hai.

**[Bấm 2]** Đoạn trước ảnh hưởng đến đoạn sau. Em dùng quy tắc nhân, so trên cùng lịch sử rồi nhân các tỷ số có điều kiện, không cần giả sử độc lập.

**[Bấm 3]** Vì chưa biết lúc kết thúc, em phân bổ giảm dần. Viết mỗi phần thành hiệu hai phân số rồi cộng, các số hạng giữa triệt tiêu. Bốn lần đầu dùng 80% ngân sách Q. Tổng không vượt ngân sách, nên cận cho cả phiên vẫn hữu hạn.

## 18a. Hai giới hạn tích lũy trong một phiên · 14:32–14:56

![Hai giới hạn tích lũy trong một phiên](architecture_review/figures/bounds.pdf)

> Đọc hai trục riêng. Bên trái là chi phí GPS đã dùng. Bên phải là cận lý thuyết của kênh Q.

Đến giây một trăm tám mươi, máy dùng sáu đơn vị GPS. Bốn lần chọn đoạn cho cận tỷ số gần hai. Bằng cách giữ tích mười một thừa số đầu rồi chặn phần đuôi, em thấy dù số đoạn tăng mãi, đường xanh vẫn tiến tới một giới hạn dưới 2,437372.

## 19. Hai cận cho cùng một chuỗi quan sát · 14:56–16:09

> Khi mở trang, nhắc lại hai câu hỏi ở 14b. Chỉ đường cam, đường xanh lá rồi đường đậm. Sau định lý, quay lại vai trò của hai lần lấy mẫu.

**[Bấm 1]** Ở đầu vào, GPS ảnh hưởng đến lịch sử đã bảo vệ. Với cùng lịch sử và bối cảnh công khai, quy luật tạo truy vấn giống nhau. Vì vậy, cận GPS vẫn đúng cho những gì máy chủ thấy. Đường cam biểu diễn cận trên của log tỷ số theo độ lệch lớn nhất giữa hai tuyến tại cùng thời điểm.

**[Bấm 2]** Ở đầu ra, em giới hạn ảnh hưởng của belief lên xác suất chọn đoạn Q. Khi gộp các lịch sử dẫn đến cùng một quan sát, ta vẫn giữ được cận của cả phiên. Đó là đường xanh lá.

**[Bấm 3]** Theo Định lý 3.1, cả hai cùng giới hạn một tỷ số nên em lấy cận nhỏ hơn. Với cấu hình trên hình và cận Q chung, hai đường giao nhau ở khoảng 3,874 mét.

Quay lại kiến trúc, cận từ REM và noisy reuse chặt hơn khi hai tuyến gần nhau. Nhưng cận GPS tăng theo hàm mũ của khoảng cách. Vì vậy em còn lấy mẫu đoạn Q với xác suất được kiểm soát. Cận thứ hai vẫn hữu ích dù hai tuyến cách xa nhau. Ta dùng cận chặt hơn cho cùng một quan sát.

## 20. Từ xác suất ban đầu đến xác suất sau quan sát · 16:09–16:45

> A và B bây giờ là hai tuyến giả định. Chỉ mốc 50% trước khi chỉ hai đầu khoảng. Nếu cần, dùng ví dụ xác suất ban đầu 80% ở câu 27 trong script.

**[Bấm 1]** Giới hạn vừa rồi thay đổi nhận định của người quan sát thế nào? Theo Bayes, tỷ lệ cược ban đầu được nhân với tỷ số vừa chặn.

**[Bấm 2]** Nếu chỉ có hai tuyến và ban đầu ngang nhau, xác suất của tuyến A sau quan sát nằm trong khoảng 29,09% đến 70,91%.

**[Bấm 3]** Nếu ban đầu đã nghiêng về tuyến A, xác suất sau quan sát có thể cao hơn. Điều em kiểm soát là mức thay đổi tỷ lệ cược do chuỗi truy vấn. Tỷ lệ định vị trúng là một phép đo khác.

## 21. Điểm lập kế hoạch tăng thì Recall có tăng không? · 16:45–17:27

> Quay lại hai đoạn truy vấn ở trang 12. Đây là phản ví dụ tính tay cho một bước, chưa phải kết quả thực nghiệm.

**[Bấm 1]** Ưu tiên A có giúp tìm được nhiều trạm sạc hơn không?

Với điểm chuẩn hóa của A bằng một và B bằng không, điểm kỳ vọng tăng từ 0,50 lên 0,55. **[Bấm 2]** Tổng quát hơn, mức thay đổi kỳ vọng tỷ lệ với hiệp phương sai giữa điểm và đại lượng cần đo. Xét chính điểm đó, ta được phương sai nên phần tăng luôn không âm.

**[Bấm 3]** Tại GPS thật, giả sử A tìm lại ba trong năm trạm, còn B tìm được bốn. Ưu tiên A lúc này khiến Recall kỳ vọng giảm từ 70% xuống 69%.

## 22. Khi nào độ phủ của bộ nhớ bằng Recall@5? · 17:27–17:57

> Theo mã trạm. Giữ nguyên GPS, nhu cầu và cách xếp hạng. Bấm “Tiếp 23” nếu không mở ví dụ bổ sung.

**[Bấm 1]** Giả sử năm trạm gần nhất là một đến năm. **[Bấm 2]** Bộ nhớ có trạm hai, ba và năm. Khi dùng cùng quy tắc lọc và xếp hạng, việc thiếu các trạm khác không thể đẩy ba trạm này xuống thấp hơn. Cả ba vẫn vào năm kết quả đầu. Recall là 60%.

**[Bấm 3]** Thêm trạm bốn, Recall tăng lên 80%. Điều này cần giữ nguyên vị trí xe.

## 22a. Vì sao có thêm địa điểm mà Recall vẫn giảm? · Tùy chọn

![Vì sao có thêm địa điểm mà Recall vẫn giảm?](architecture_review/figures/utility.pdf)

> Dành khoảng 12 giây nếu cần lý giải điều kiện giữ nguyên GPS.

Trong chuyến mô phỏng, bộ nhớ có thêm hai địa điểm, nhưng xe đã đi tiếp. Danh sách nhà hàng gần nhất thay đổi nên máy chỉ còn tìm lại ba thay vì bốn.

## 23. Mức chênh lệch chất lượng kỳ vọng trong cả phiên · 17:57–18:45

> Đọc hai nhánh từ trái sang phải. Cận so với cách chọn nền trên cùng đầu vào, cùng quy tắc công khai. Đơn vị là điểm phần trăm.

**[Bấm 1]** Qua nhiều phút, chọn A hay B còn quyết định máy sẽ nhớ những trạm nào và có thể đi tiếp theo đoạn nào. Vì thế phải so cả hai quá trình, một bên dùng belief, bên kia giữ xác suất nền.

**[Bấm 2]** Ở mỗi lịch sử chung, em dùng độ phân kỳ Pearson để so hai phân phối chọn đoạn. Phương sai của điểm chuẩn hóa không vượt một phần tư nên em có cận ở dòng đầu. Lấy kỳ vọng có điều kiện qua từng bước rồi dùng bất đẳng thức Cauchy–Schwarz, ta có cận cho cả phiên.

**[Bấm 3]** Với ngân sách bằng một, chênh lệch tuyệt đối về chất lượng kỳ vọng giữa hai cách chọn dưới 5,53 điểm phần trăm. Muốn biết Recall thực tế cao đến đâu, ta cần xem kết quả thực nghiệm.

## 24. Sáu phương pháp được so sánh như thế nào? · 18:45–19:45

> Đối chiếu trên cùng chuyến. Phân biệt 384 chuyến trong bộ dữ liệu với 120 lượt kiểm tra của mỗi phương pháp.

**[Bấm 1]** Em dùng SUMO mô phỏng 384 chuyến trong tám ngày trên mạng đường Bắc Kinh trích từ OpenStreetMap. Mạng có hơn 66 nghìn trạng thái đường, 418 địa điểm thuộc sáu loại và gần 250 nghìn quan sát GPS.

**[Bấm 2]** Em tách riêng hai mươi nhóm tuyến để học, tám nhóm chọn bộ suy luận và hai mươi nhóm để kiểm tra.

**[Bấm 3]** Em so GeoI-BQ với GPS thật, REM-Z và ba phương pháp có dấu sao. Đây là những bản điều chỉnh để chạy trên cùng môi trường. Cả sáu dùng cùng cửa sổ sáu trăm giây. Mỗi nhóm kiểm tra có hai chuyến, mỗi chuyến chạy ba lần, tổng cộng 120 lượt. Em lấy mẫu lại theo nhóm tuyến mười nghìn lần để tính khoảng tin cậy 95%.

## 25. Xem cả chuyến giúp định vị chính xác hơn bao nhiêu? · 19:45–21:00

> Chỉ S2 trước, rồi mới hiện hai đầu chuyến. Không quy chênh lệch S1 và S2 riêng cho lịch sử vì điểm cần đoán cũng thay đổi.

**[Bấm 1]** S1 xem một gói, S3 xem cả chuyến. Tỷ lệ trúng càng thấp và sai số càng cao thì bảo vệ càng tốt.

**[Bấm 2]** Với Fake-query, sai số trung bình hơn 1,2 kilômét nhưng vẫn trúng 53%. Xem cả chuyến, tỷ lệ trúng lên gần 99%, sai số còn mười ba mét.

**[Bấm 3]** Với GeoI-BQ, cả hai tỷ lệ đều khoảng 0,188%, sai số khoảng 2,1 kilômét. Đối chiếu với REM-Z ở mức 18,5%, chuyển sang gửi đoạn Q khiến các bộ suy luận đã thử khó định vị hơn.

**[Bấm 4]** Nơi dừng có thể là nhà riêng. S2 chỉ xem truy vấn trong phút cuối để đoán vị trí trung bình của bốn mốc GPS. REM-Z đạt 37,5%.

**[Bấm 5]** S9 và S10 dùng cả chuyến để đoán điểm đầu và cuối. REM-Z đạt 5,83% và 35%. Với GeoI-BQ, các bộ suy luận đã thử không trúng lần nào trong 120 lượt ở mỗi kịch bản. Kết quả này chưa cho phép kết luận rủi ro thực tế bằng không.

## 26. Đoán đúng gần 50\% có đủ để kết luận về tính riêng tư? · 21:00–21:43

> Giữ đối chiếu S5 với S6 ngay cả khi thiếu giờ. Chỉ hai cột GPS thật trước khi nhắc tới GeoI-BQ.

**[Bấm 1]** Khi liên kết hai chuyến cùng nhóm tuyến, độ chính xác cân bằng với GeoI-BQ là 47,5%. Khoảng tin cậy chứa mức đoán ngẫu nhiên 50%. Dữ liệu chưa cho phép kết luận về danh tính người hay xe.

**[Bấm 2]** Liệu như vậy đã tốt chưa? Trước ngã rẽ, ngay cả GPS thật cũng chỉ giúp đoán đúng một nửa số lần. Có thể dữ liệu chưa đủ, hoặc mô hình chưa khai thác được tín hiệu.

**[Bấm 3]** Sau tín hiệu rẽ, GPS thật cho phép chọn đúng đích trong mọi lượt, còn GeoI-BQ chỉ khoảng 51%. Lúc này sự khác biệt mới rõ.

## 27. Đổi nhu cầu hoặc thêm một kênh quan sát thì sao? · 21:43–22:20

> Chỉ cột cuối khi nói đến GPS thật.

**[Bấm 1]** Vì máy hỏi đủ sáu loại địa điểm rồi xếp hạng tại chỗ, đổi nhu cầu trên máy không làm đổi bản tin của cả sáu phương pháp.

**[Bấm 2]** Khi thêm chuỗi đã bảo vệ của người đi cùng, tỷ lệ định vị trúng với Fake-query tăng từ gần 17 lên hơn 68%. Với GeoI-BQ, chưa ghi nhận lần trúng nào ở hai trường hợp này.

**[Bấm 3]** Khi hai người trùng vị trí, GPS thật của người kia cho biết ngay vị trí cần tìm. Cận cho một chuỗi không bao phủ kênh này.

## 28. Tìm lại được bao nhiêu địa điểm và với chi phí nào? · 22:20–23:06

> Đối chiếu số tọa độ với Recall. Khi ôn, xem câu 24 và 25 về chi phí và khoảng tin cậy.

**[Bấm 1]** Người dùng còn tìm đúng địa điểm không? Em xét bốn nhu cầu, gồm gần nhất, đến nhanh nhất, trong bán kính và ít vòng đường nhất.

**[Bấm 2]** Trung bình cả phiên, GeoI-BQ tìm lại khoảng 99,6% các địa điểm trong năm kết quả chuẩn, thấp hơn ba bản điều chỉnh khoảng 0,4 điểm phần trăm. Khoảng tin cậy của trung bình GeoI-BQ nằm trên hình.

**[Bấm 3]** Cùng gửi 31 gói, GeoI-BQ dùng 155 tọa độ, gấp năm lần REM-Z. Semantic Correlation cũng gửi 155 tọa độ, còn Fake-query trung bình khoảng 190.

## 29. Thành phần nào giúp tìm lại đúng địa điểm? · 23:06–24:15

> Chỉ dấu của hiệp phương sai rồi hai thanh độ phủ.

**[Bấm 1]** Điều gì giúp Recall cao như vậy? Em giữ nguyên truy vấn và phản hồi. Chỉ dùng gói hiện tại thì Recall khoảng 96,78%. Tích lũy cả phiên giúp tăng gần 2,82 điểm phần trăm.

**[Bấm 2]** Tăng số địa điểm trả về mỗi loại, mỗi tọa độ từ ba mươi lên sáu mươi giúp tăng khoảng 5,43 điểm phần trăm.

**[Bấm 3]** Nhưng khi tắt điều chỉnh theo belief, phương án nền lại nhỉnh hơn khoảng 0,116 điểm phần trăm. Lấy GeoI-BQ trừ phương án nền, cả khoảng tin cậy đều nằm dưới không.

**[Bấm 4]** Vì sao? Điểm lập kế hoạch tăng chưa chắc làm tăng Recall. Ở từng bước, dấu của hiệp phương sai mới quyết định chiều thay đổi. Chênh lệch cả phiên chưa nói được dấu đó.

**[Bấm 5]** Ngay gói đầu đã lấy được gần 91% danh mục. Cuối phiên là gần 99,5%. Trong điều kiện đó, bộ nhớ và độ sâu phản hồi đem lại lợi ích rõ. Riêng tác dụng của belief cần được thử trên danh mục lớn và thay đổi theo thời gian.

## 30. Những điều cần kiểm chứng thêm · 24:15–25:00

> Chỉ phép tính 21 trên 23. Đây là mức tối đa có thể dùng trong thí nghiệm.

**[Bấm 1]** Trong mô phỏng, bộ lập kế hoạch biết trước cả 418 địa điểm. Vì vậy, em muốn thử danh mục lớn hơn, thay đổi theo thời gian và máy chỉ biết trước một phần.

**[Bấm 2]** Trong sáu trăm giây, dù luôn đổi mốc, máy chỉ dùng tối đa hai mươi mốt trên hai mươi ba đơn vị. Muốn đo chất lượng sau khi hết ngân sách phải thử chuyến dài hơn.

**[Bấm 3]** Cuối cùng, em muốn kiểm tra trên dữ liệu thật ở địa bàn khác, với người quan sát có thêm thông tin, đồng thời kiểm tra sai số lấy mẫu và khả năng khôi phục sau gián đoạn. Em cũng cần đo độ trễ, băng thông và năng lượng trên thiết bị.

## 31. Bảo vệ quỹ đạo khi tìm địa điểm liên tục · 25:00–25:30

> Kết thúc lời nói ở slide 31. Slide 32 là References, chỉ mở khi cần đối chiếu nguồn.

**[Bấm 1]** Tóm lại, em xây dựng khung đánh giá với bốn mục tiêu và mười kịch bản, đồng thời đề xuất GeoI-BQ với hai cận riêng tư bổ sung cho nhau trong toàn phiên.

**[Bấm 2]** Trong mô phỏng, phương pháp hạn chế khả năng định vị và duy trì Recall gần 99,6% với chi phí truy vấn cao hơn. Lợi ích riêng của belief cần kiểm chứng thêm. Em xin cảm ơn thầy và mong nhận được góp ý của thầy ạ.

## Khi tập có nguy cơ quá giờ

Đến 9:45, chuyển sang chiến lược chứng minh. Giữ giao điểm ở trang 19 và điều kiện hai giả thuyết ngang nhau ở trang 20. Mở phần thực nghiệm lúc 18:45. Nếu cần rút ngắn, ưu tiên so sánh S1 với S3, chi phí và vai trò của belief. Bắt đầu kết luận lúc 25:00. Giữ trang 31 khi nhận câu hỏi.

# Lời trình bày đầy đủ theo chín phần

## 1 · Giới thiệu

#### Trang chiếu 1 · Mở đầu · 0:00–0:12

Dạ, em xin trình bày đề tài luận văn thạc sĩ của mình là *Bảo vệ tính riêng tư về quỹ đạo cho người dùng dịch vụ dựa trên vị trí*.

#### Trang chiếu 2 · Bối cảnh và phạm vi bài toán · 0:12–0:55

**[Mở — LBS và POI]**

Các dịch vụ dựa trên vị trí, hay còn gọi là LBS – Location-Based Services, cung cấp cho người dùng những tiện ích như tìm đường, dẫn đường hay tìm kiếm các địa điểm quan tâm, còn gọi là POI – Point of Interest.

Một số ứng dụng khá quen thuộc có thể kể đến như Google Maps hay Apple Maps.

**[Bấm 1]**

Về nguyên tắc, để bảo vệ tính riêng tư trong quá trình tìm đường và dẫn đường thông thường, chúng ta hoàn toàn có thể tải trước bản đồ về thiết bị và sử dụng kết hợp với định vị GPS.

**[Bấm 2]**

Tuy nhiên, giả sử trong quá trình di chuyển, người dùng có nhu cầu tìm kiếm một trạm sạc vừa thuận tiện với hành trình, vừa còn khả dụng tại thời điểm hiện tại.

**[Bấm 3]**

Khi đó, để có được những thông tin cập nhật, người dùng vẫn cần thường xuyên tương tác với máy chủ LBS.

Đây cũng chính là phạm vi bài toán mà luận văn tập trung nghiên cứu, cụ thể là bảo vệ tính riêng tư về quỹ đạo trong quá trình truy vấn liên tục các địa điểm quan tâm, hay Continuous POI Queries.

#### Trang chiếu 3 · Tại sao cần bảo vệ tính riêng tư về quỹ đạo? · 0:55–1:37

**[Mở — GPS gửi đến máy chủ]**

Để sử dụng dịch vụ này, cách tiếp cận thông thường là người dùng gửi tọa độ GPS hiện tại của mình đến máy chủ LBS để nhận về kết quả truy vấn.

**[Bấm 1]**

Một thông tin vị trí tại một thời điểm riêng lẻ có thể chưa tiết lộ quá nhiều về người dùng. Chẳng hạn, một người xuất hiện gần bệnh viện có thể đến khám bệnh, làm việc hoặc đơn giản là thăm người thân.

**[Bấm 2]**

Tuy nhiên, khi tích lũy những thông tin này theo thời gian, nhà cung cấp dịch vụ có thể dần tái dựng quỹ đạo di chuyển, từ đó suy luận ra nhiều thông tin cá nhân như thói quen sinh hoạt, nơi ở, nơi làm việc và thậm chí là những thông tin nhạy cảm khác.

**[Bấm 3]**

Trên thực tế, một nghiên cứu của de Montjoye và cộng sự vào năm 2013, trên tập dữ liệu của 1,5 triệu người dùng, cho thấy chỉ với bốn quan sát ngẫu nhiên về vị trí và thời gian đã có thể phân biệt duy nhất khoảng 95% dấu vết di chuyển trong tập dữ liệu này.

Điều này cho thấy bản thân quỹ đạo di chuyển có thể mang tính đặc trưng cá nhân rất cao.

#### Trang chiếu 4 · Vấn đề nghiên cứu và đóng góp của luận văn · 1:37–2:30

Trong quá trình khảo sát các công trình nghiên cứu liên quan, em nhận thấy hai vấn đề chính.

**[Bấm 1]**

Thứ nhất, mặc dù cùng nghiên cứu về bảo vệ quỹ đạo, các công trình lại có sự khác biệt về mục tiêu bảo vệ, giả thiết về khả năng của bên quan sát, hình thức dữ liệu được công bố cũng như các thước đo được sử dụng.

Điều này gây khó khăn trong việc đánh giá và so sánh hiệu quả giữa các phương pháp.

**[Bấm 2]**

Thứ hai, ngay cả khi từng vị trí đã được bảo vệ, bên quan sát vẫn có thể khai thác sự tương quan về không gian và thời gian giữa các lần truy vấn để suy luận lại quỹ đạo.

Trong khi đó, việc tăng mức độ bảo vệ riêng tư cũng có thể ảnh hưởng đến chất lượng dịch vụ mà người dùng nhận được.

**[Bấm 3]**

Xuất phát từ hai vấn đề trên, luận văn của em tập trung vào hai đóng góp chính.

Thứ nhất là hệ thống hóa bài toán bảo vệ quỹ đạo và đề xuất một khung đánh giá chung, bao gồm các kịch bản suy luận, mô hình toán học và các thước đo tương ứng.

**[Bấm 4]**

Thứ hai là đề xuất phương pháp GeoI-BQ, xây dựng bảo đảm toán học về tính riêng tư cho toàn bộ phiên tương tác, đồng thời đánh giá sự đánh đổi giữa tính riêng tư, chất lượng dịch vụ và chi phí truy vấn.

Sau đây, em xin đi vào các công trình nghiên cứu liên quan để làm rõ hơn hai vấn đề vừa nêu.

## 2 · Công trình liên quan và Geo-I

#### Trang chiếu 5 · Ba cách bảo vệ truy vấn vị trí liên tục · 2:30–3:17

Trong phạm vi bài trình bày hôm nay, em xin giới thiệu ba công trình tiêu biểu đại diện cho ba cách tiếp cận khác nhau trong việc bảo vệ tính riêng tư về quỹ đạo.

**[Bấm 1 — TransProtect]**

Cách tiếp cận đầu tiên là TransProtect.

Ý tưởng của phương pháp này là thay thế vị trí thật của người dùng bằng một vị trí giả, có xem xét đến lịch sử di chuyển cũng như các ràng buộc trên mạng đường, nhằm tạo ra một quỹ đạo giả hợp lý.

**[Bấm 2 — Semantic Correlation]**

Cách tiếp cận thứ hai là Semantic Correlation.

Ở đây, người dùng sẽ gửi vị trí thật của mình cùng với một tập các vị trí giả. Các vị trí giả này được lựa chọn có xem xét đến sự tương quan về thời gian và ngữ nghĩa của địa điểm.

Mục đích là khiến bên quan sát gặp khó khăn trong việc xác định đâu là vị trí thật của người dùng.

**[Bấm 3 — Fake-query Insertion]**

Cách tiếp cận thứ ba là Fake-query Insertion.

Ngoài việc bổ sung các vị trí giả trong mỗi gói truy vấn thật, phương pháp này còn chèn thêm những gói truy vấn hoàn toàn giả giữa các lần truy vấn thật.

Khi đó, bên quan sát phải giải quyết đồng thời hai bài toán, đó là xác định gói truy vấn nào là thật và vị trí nào trong gói đó là vị trí thật của người dùng.

#### Trang chiếu 6 · Khoảng trống nghiên cứu · 3:17–4:30

**[Bấm 1]**

Từ ba cách tiếp cận vừa trình bày, chúng ta có thể thấy rõ vấn đề đầu tiên mà em đã đề cập ở phần giới thiệu.

Chẳng hạn, trong trường hợp A, khi vị trí thật nằm trong tập các vị trí được công bố, chúng ta có thể đánh giá hiệu quả bảo vệ thông qua tỷ lệ bên quan sát lựa chọn đúng vị trí thật.

**[Bấm 2]**

Tuy nhiên, trong trường hợp B, vị trí thật của người dùng có thể hoàn toàn nằm ngoài tập các vị trí được công bố.

Khi đó, nếu vẫn sử dụng thước đo vừa rồi thì bên quan sát sẽ luôn lựa chọn sai, mặc dù họ vẫn có thể ước lượng được vị trí thật với sai số rất nhỏ.

Do đó, chúng ta cần một cách tiếp cận thống nhất hơn để đánh giá các phương pháp có hình thức đầu ra khác nhau.

**[Bấm 3]**

Ngoài ra, việc đánh giá khả năng bảo vệ vị trí cũng chưa cho biết người dùng có thực sự tìm được những địa điểm mà họ quan tâm hay không, cũng như chi phí phải đánh đổi để đạt được mức độ bảo vệ đó.

**[Bấm 4 — Geo-Indistinguishability]**

Một công trình nghiên cứu khác mà em muốn đề cập là Geo-Indistinguishability, được Andrés và cộng sự đề xuất vào năm 2013, sau đây em xin gọi tắt là Geo-I.

Đây cũng là nền tảng cho phương pháp GeoI-BQ mà em đề xuất trong luận văn.

Ý tưởng của Geo-I là đặt ra một bảo đảm toán học cho quá trình ngẫu nhiên hóa vị trí.

Cụ thể, giả sử người dùng có thể đang đứng ở một trong hai vị trí \(x\) và \(x'\). Khi đó, tỷ số giữa hai xác suất sinh ra cùng một kết quả quan sát, chẳng hạn cùng mốc Z trên một tập đầu ra rời rạc, từ hai vị trí đó, hay còn gọi là likelihood ratio, phải nằm trong một giới hạn xác định.

Giới hạn này phụ thuộc vào khoảng cách giữa hai vị trí thật. Hai vị trí càng gần nhau thì tỷ số này càng phải gần 1, khiến bên quan sát càng khó phân biệt người dùng thực sự đang ở vị trí nào.

Với một tập đầu ra \(B\), em viết bất đẳng thức dưới dạng không cần chia cho xác suất có thể bằng 0.

\[
\Pr[M(x)\in B]\leq e^{u\,d(x,x')}\Pr[M(x')\in B].
\]

Tuy nhiên, khi cơ chế này được sử dụng nhiều lần, mức độ tiết lộ thông tin có thể tích lũy theo thời gian.

Vậy khi máy chủ quan sát được toàn bộ lịch sử truy vấn, chúng ta có thể duy trì bảo đảm riêng tư ở mức độ nào?

Đây cũng là vấn đề mà phương pháp GeoI-BQ hướng đến giải quyết.

**[Chuyển sang phần 3]**

Trước khi đi vào phương pháp đề xuất, em xin trình bày đóng góp đầu tiên của luận văn, đó là khung đánh giá chung cho bài toán bảo vệ tính riêng tư về quỹ đạo.

## 3 · Mô hình bài toán và khung đánh giá

#### Trang chiếu 7 · Mô hình bài toán và bên quan sát · 4:30–4:50

**[Bấm 1–3]**

Trong mô hình bài toán của em, người dùng di chuyển theo một quỹ đạo thật X và có nhu cầu tìm kiếm các địa điểm quan tâm, được ký hiệu là Psi \(\Psi\).

Thông qua một cơ chế bảo vệ M, thiết bị tạo ra các truy vấn và thực hiện tương tác với máy chủ LBS.

Toàn bộ lịch sử tương tác mà máy chủ quan sát được ký hiệu là O.

**[Bấm 4–5]**

Ở đây, em xem nhà cung cấp dịch vụ là bên có khả năng thực hiện suy luận.

Từ lịch sử tương tác O, kết hợp với những thông tin công khai C như bản đồ, mạng đường và lịch gửi truy vấn, bên quan sát có thể suy luận được những thông tin gì về người dùng?

#### Trang chiếu 8 · Bốn mục tiêu bảo vệ và mười kịch bản suy luận · 4:50–5:18

**[Bấm 1]**

Dựa trên kết quả khảo sát, em hệ thống hóa thành bốn nhóm mục tiêu bảo vệ, bao gồm vị trí và quỹ đạo đã đi, danh tính, chuyển động trong tương lai và nội dung truy vấn.

Từ bốn nhóm mục tiêu này, em xây dựng mười kịch bản suy luận tương ứng.

**[Bấm 2]**

Chẳng hạn, S1 và S3 cùng hướng đến việc xác định vị trí của người dùng tại một thời điểm.

Tuy nhiên, ở S1, bên quan sát chỉ được sử dụng một gói truy vấn, trong khi ở S3, họ có thể khai thác toàn bộ lịch sử của phiên để suy luận lại vị trí đó.

**[Bấm 3]**

Tương tự, việc dự đoán đích đến khi người dùng vẫn đang di chuyển ở S6 cũng khác với việc xác định điểm kết thúc sau khi đã quan sát toàn bộ hành trình ở S10.

**[Bấm 4]**

Trong luận văn, em tập trung vào năm kịch bản được đánh dấu màu xanh, vì đây là những kịch bản có thể đối chiếu trực tiếp với dữ liệu GPS của hành trình đã thực hiện.

#### Trang chiếu 9 · Khung đánh giá chung · 5:18–5:45

Để đánh giá và so sánh các phương pháp, em xem xét đồng thời ba khía cạnh.

**[Bấm 1 — Privacy]**

Thứ nhất là tính riêng tư, được đánh giá thông qua sai số định vị trung bình và tỷ lệ định vị thành công trong bán kính 100 mét.

**[Bấm 2 — Utility]**

Thứ hai là chất lượng dịch vụ, được đánh giá thông qua Recall@5, tức tỷ lệ các địa điểm trong danh sách tham chiếu mà người dùng có thể tìm lại được sau khi áp dụng cơ chế bảo vệ.

**[Bấm 3 — Cost]**

Thứ ba là chi phí, bao gồm số lượng gói truy vấn, tổng số tọa độ được gửi đi và dung lượng trao đổi dữ liệu.

Em chọn ngưỡng 100 mét trong Hit100 và năm địa điểm đầu trong Recall@5 cho thực nghiệm của luận văn. Khi áp dụng vào một dịch vụ khác, ta có thể điều chỉnh cả hai tham số theo yêu cầu của ứng dụng, miễn là dùng chung quy ước cho các phương pháp được so sánh.

**[Bấm 4–5]**

Để đảm bảo khả năng đối chiếu, em giữ nguyên hành trình, nhu cầu người dùng và cửa sổ quan sát tương ứng với từng kịch bản, đồng thời cho phép mỗi phương pháp duy trì hình thức đầu ra và lịch gửi riêng của mình.

Như vậy, dù các phương pháp có cơ chế bảo vệ khác nhau, chúng ta vẫn có thể đánh giá chúng trên cùng một bài toán suy luận.

**[Chuyển sang phần 4]**

Sau khi đã xây dựng khung đánh giá chung, em xin đi vào đóng góp thứ hai của luận văn, đó là phương pháp GeoI-BQ.

## 4 · Kiến trúc GeoI-BQ

#### Trang chiếu 10 · GeoI-BQ giải quyết hai vấn đề nào? · 5:45–6:11

**[Bấm 1 — Vì sao chỉ dùng một điểm nhiễu có thể làm giảm chất lượng?]**

Đối với đóng góp thứ hai, em đề xuất phương pháp GeoI-BQ. Ý tưởng xuất phát từ một tình huống khá tự nhiên. Giả sử người lái xe đang cần tìm trạm sạc, nhưng để giữ riêng tư, thay vì gửi GPS thật, thiết bị hỏi máy chủ từ một điểm đã được làm nhiễu theo nguyên lý Geo-I.

Trên hình, trạm B gần mốc Z nhất. Máy chủ có thể trả lời hoàn toàn đúng cho vị trí được hỏi, trong khi người lái xe lại ở gần trạm A hơn. Nếu danh sách trả về không có trạm A, người dùng có thể bỏ lỡ lựa chọn thuận tiện nhất.

**[Bấm 2 — Vì sao phải xét cả chuyến đi?]**

Điểm mạnh của Geo-I là cho ta một bảo đảm riêng tư chặt chẽ về mặt toán học đối với từng vị trí. Tuy nhiên, trong bài toán truy vấn liên tục, người dùng cần cập nhật thông tin nhiều lần. Mỗi lần dùng GPS thật có thể làm lộ thêm một phần thông tin, và phần tiết lộ này có thể tích lũy trong cả phiên.

Như vậy, em cần giải quyết đồng thời hai vấn đề. Làm sao giới hạn mức tiết lộ khi xét toàn bộ quỹ đạo? Và khi tọa độ dùng để truy vấn đã khác vị trí thật, làm sao vẫn tìm được những địa điểm phù hợp cho người dùng?

#### Trang chiếu 10a · Từ GPS trên thiết bị đến danh sách trạm sạc · 6:11–6:25

Em kế thừa nguyên lý ngẫu nhiên hóa có kiểm soát của Geo-I và tổ chức phương pháp thành ba bước. Trên hình, khung lớn là thiết bị người dùng, khung bên phải là máy chủ LBS.

Ở bước màu cam, thiết bị dùng GPS thật để tạo hoặc cập nhật một mốc đã bảo vệ. Ở bước màu xanh lá, thiết bị dùng lịch sử các mốc để ước lượng vị trí và lập kế hoạch truy vấn. Những gì đi sang máy chủ là các khung Q trong đoạn đã chọn.

Theo chiều phản hồi về thiết bị, ta có bước thứ ba màu xanh dương. Ở đây, thiết bị có thể dùng GPS thật và nhu cầu riêng để xếp hạng lại kết quả. Hai thông tin đó không cần đi qua ranh giới giữa thiết bị và máy chủ. Sau đây, em xin đi vào từng bước.

#### Trang chiếu 11 · Khi nào thiết bị tạo mốc mới hoặc giữ mốc cũ? · 6:25–7:15

**[Bấm 1 — Từ GPS đến mốc Z]**

Ở bước đầu tiên, em dùng một cơ chế lấy mẫu gọi là REM để tạo ra mốc vị trí Z theo nguyên lý Geo-I. Mốc này nằm trên mạng đường và sẽ là đầu vào cho quá trình lập kế hoạch truy vấn.

Để thấy cách tạo mốc, giả sử chỉ có ba trạng thái đường ở mét thứ 0, 100 và 300, còn GPS thật ở mét thứ 0. REM gán trọng số cao hơn cho trạng thái gần GPS, nhưng các trạng thái xa hơn vẫn có thể được chọn.

Ở đây, ba xác suất tương ứng là 54,65%, 33,15% và 12,20%. Thiết bị lấy mẫu theo phân phối này. Trong ví dụ trên hình, giả sử máy chọn được mốc ở mét thứ 100.

**[Bấm 2 — Phân phối REM trên mạng đường mô phỏng]**

Trong chuyến đi ở Bảng 3.1, miền lấy mẫu có 66.189 trạng thái đường. Một tọa độ có thể ứng với nhiều trạng thái. Chấm càng lớn và đậm thì tổng xác suất tại tọa độ đó càng cao.

Hình bên phải cho thấy ở thời điểm đầu chuyến, xác suất lấy được mốc trong bán kính 500 mét quanh GPS là khoảng 66,1%. Mở rộng đến một kilômét, xác suất này là 94,2%. Mốc cụ thể mà thiết bị lấy được cách GPS khoảng 123 mét.

**[Bấm 3 — Khi nào nên giữ mốc?]**

Sau khi có mốc đầu tiên, nếu mỗi lần cập nhật lại lấy mẫu độc lập, ngay cả khi xe gần như đứng yên, mốc vẫn có thể nhảy sang một vị trí khá xa. Vì vậy, nếu người dùng còn ở gần mốc cũ, em muốn ưu tiên giữ mốc đó. Càng đi xa, khả năng cần một mốc mới càng tăng.

Tuy nhiên, chính quyết định giữ hay đổi mốc cũng sử dụng GPS thật. Để bảo vệ quyết định này, thiết bị cộng một giá trị nhiễu lấy từ phân phối Laplace vào khoảng cách giữa GPS hiện tại và mốc cũ. Khi kết quả vượt 200 mét, thiết bị lấy mốc mới bằng REM. Nếu không, thiết bị giữ mốc cũ. Em gọi cơ chế này là noisy reuse.

**[Bấm 4 — Ngân sách của cả phiên]**

Cả việc tạo mốc lẫn phép thử giữ hay đổi mốc đều được thiết kế để thỏa Geo-I và cùng chịu một ngân sách riêng tư cho cả phiên. Trước khi dùng GPS, thiết bị kiểm tra lịch và ngân sách còn lại. Nếu chưa đến lịch hoặc ngân sách không đủ cho cả trường hợp phải đổi mốc, máy chỉ dự đoán từ thông tin đã có.

#### Trang chiếu 11a · Biết mốc Z, xe có thể ở đâu? · 7:15–7:30

Bây giờ em chuyển sang bước thứ hai, lập kế hoạch truy vấn. Mốc Z có thể cách xe khá xa. Nếu chỉ hỏi quanh Z thì ta lại gặp vấn đề ở ví dụ trạm sạc ban đầu. Vì vậy, thay vì coi Z là vị trí của xe, em đặt câu hỏi ngược lại. Khi đã quan sát mốc Z, xe có thể đang ở những khu vực nào?

Em dùng một phân phối xác suất gọi là belief, ký hiệu là \(b\). Trên bản đồ mô phỏng, em chia không gian thành những ô vuông cạnh 200 mét và theo dõi xác suất xe nằm trong từng ô có đường. Có 890 ô như vậy.

Để giảm chi phí chấm điểm các đoạn truy vấn, thiết bị gộp xác suất từ 890 ô về 36 điểm đại diện. Chẳng hạn, các ô màu cam cùng góp xác suất vào điểm 18. Thiết bị vẫn giữ phân phối trên 890 ô để ước lượng ở lần tiếp theo.

#### Trang chiếu 11b · Belief thay đổi thế nào khi xe di chuyển? · 7:30–7:53

REM cho em biết nếu xe ở một vị trí thì khả năng sinh ra mốc Z vừa thấy là bao nhiêu. Để suy ngược từ mốc về vị trí, em kết hợp quy luật này với lịch sử đã bảo vệ và mô hình chuyển động. Đó là ý tưởng của lọc Bayes, hay Bayesian Filtering.

Vì xe đang di chuyển, em không thể cứ lấy nguyên ước lượng của lần trước. Trước hết, thiết bị dự đoán xem trong khoảng thời gian vừa qua, xe có khả năng đi đến những ô nào. Khi có quan sát mới, máy tăng trọng số cho những ô giải thích tốt hơn quan sát vừa nhận rồi chuẩn hóa lại.

Chẳng hạn, ở giây 40, ô 505 có xác suất 4,85%. Dự đoán đến giây 60, xác suất giảm nhẹ xuống 4,63%. Khi nhận được mốc mới, máy cập nhật xác suất lên 28,49%. Toàn bộ bước ước lượng này không cần đọc lại GPS thật.

#### Trang chiếu 12 · Từ ước lượng vị trí đến quyết định chọn đoạn Q · 7:53–8:34

**[Bấm 1 — Từ những vị trí có thể đến những đoạn truy vấn khả thi]**

Khi đã có belief, câu hỏi tiếp theo là nên hỏi ở đâu để tìm được nhiều địa điểm phù hợp với vị trí ước lượng của người dùng.

Nếu cứ mỗi 20 giây lại chọn năm tọa độ mới độc lập, một điểm có thể nhảy sang một con đường mà từ vị trí trước đó xe không thể đi tới kịp. Vì vậy, dựa trên mạng đường và lịch sử truy vấn được phép sử dụng, thiết bị lập một tập các đoạn khả thi. Mỗi đoạn có ba khung, mỗi khung năm điểm Q. Máy chỉ lấy mẫu một lần cho cả ba khung rồi gửi cách nhau 20 giây.

**[Bấm 2 — Belief giúp đánh giá đoạn nào phù hợp hơn?]**

Em quay lại ví dụ tính tay với ba vị trí và giả sử có hai đoạn khả thi A và B. Nếu xe ở mét thứ 0 thì A có điểm phục vụ cao hơn. Nếu xe ở mét thứ 300 thì B lại nhỉnh hơn. Ta chưa biết chính xác xe ở đâu, nên em tính trung bình điểm phục vụ theo xác suất của từng vị trí.

Với belief trên hình, A đạt 0,686, còn B đạt 0,543. Như vậy, thiết bị đã có một căn cứ để ưu tiên những đoạn có khả năng thu hồi nhiều địa điểm hữu ích. Đây là điểm dùng để lập kế hoạch. Chất lượng người dùng thật sự nhận được còn phụ thuộc vào các địa điểm máy chủ trả về.

**[Bấm 3 — Vì sao không chọn ngay A?]**

Tuy nhiên, nếu luôn chọn đoạn có điểm cao nhất, khi belief thay đổi làm B vượt lên, quyết định sẽ chuyển hẳn từ A sang B. Chính lựa chọn mà máy chủ quan sát được có thể tiết lộ một phần thông tin về belief, từ đó gián tiếp tiết lộ vị trí thật.

**[Bấm 4 — Query Kernel]**

Ở đây em tiếp tục áp dụng nguyên lý ngẫu nhiên hóa có kiểm soát. Trước khi xét belief, thiết bị đã có thể xây dựng một phân phối nền từ những thông tin được phép sử dụng. Chẳng hạn, khi đã có bộ nhớ, máy có thể ưu tiên đoạn giúp tìm thêm địa điểm mới. Nếu giữ nguyên lịch sử mở rộng thì thay đổi belief không làm thay đổi tập đoạn hay phân phối nền.

Sau đó, em chỉ cho phép belief điều chỉnh xác suất nền trong một giới hạn nhất định. Trong ví dụ này, A và B cùng xuất phát ở mức 50%. Sau điều chỉnh, A tăng lên 55%, B vẫn còn 45% cơ hội. Thiết bị lấy mẫu theo phân phối vừa điều chỉnh. Cơ chế này gọi là Query Kernel.

#### Trang chiếu 12a · Ở giây 60, máy chọn đoạn nào trong 52 phương án? · 8:34–8:50

Đây là ba trong số 52 đoạn khả thi ở giây 60 của chuyến mô phỏng. Đoạn 40 có điểm cao nhất nhưng máy lấy mẫu được đoạn 48. Sau ba lần gửi ở giây 60, 80 và 100, bộ nhớ tăng từ 381 lên 398 địa điểm, tức thêm 17 địa điểm mới.

Như vậy, belief hỗ trợ việc lựa chọn nhưng không quyết định hoàn toàn đoạn truy vấn. Em sẽ quay lại vai trò của tính ngẫu nhiên này trong phần chứng minh.

#### Trang chiếu 12b · Một điểm truy vấn đi qua ba khung như thế nào? · Tùy chọn

Nếu xét riêng điểm truy vấn Q thứ tư, chúng ta có thể thấy từ cùng một vị trí xuất phát, điểm này có thể đứng yên hoặc tiếp tục di chuyển trên mạng đường tùy theo phương án được lựa chọn.

Toàn bộ ba vị trí tương ứng với ba khung này đã được quyết định ngay tại thời điểm lựa chọn đoạn truy vấn.

#### Trang chiếu 13 · Máy chủ trả địa điểm, thiết bị xếp hạng theo GPS thật · 8:50–9:13

**[Bấm 1 — Máy chủ nhận gì?]**

Ở bước thứ ba, thiết bị lần lượt gửi các khung Q trong đoạn đã chọn. Tại mỗi tọa độ, máy hỏi đồng thời cả sáu loại địa điểm. Chẳng hạn, dù người dùng chỉ cần một trạm sạc, gói gửi đi vẫn có cùng các loại địa điểm như khi họ tìm nhà hàng. Nhờ vậy, máy chủ không đọc được trực tiếp nhu cầu thật từ trường loại địa điểm.

**[Bấm 2 — Hợp nhất kết quả]**

Các địa điểm từ nhiều truy vấn có thể trùng nhau. Trong ví dụ này, mã trạm 2 và 5 đều xuất hiện hai lần. Thiết bị gộp kết quả, giữ một bản cho mỗi mã và lưu vào bộ nhớ của phiên. Ta còn sáu trạm khác nhau.

**[Bấm 3 — Dùng GPS thật ở đâu?]**

Mặc dù các truy vấn được gửi từ những điểm Q, thiết bị vẫn có GPS và biết người dùng đang muốn tìm gì. Vì vậy, em có thể dùng thông tin riêng này để lọc và xếp hạng danh sách ngay trên thiết bị. Trong ví dụ rút gọn, trạm 2 gần xe nhất nên được đưa lên đầu.

Điều kiện là những địa điểm phù hợp phải có trong tập đã thu hồi. Xếp hạng lại không thể bổ sung một trạm bị bỏ sót. Ứng dụng trả cả danh sách phù hợp đã sắp xếp. Chỉ khi đánh giá Recall@5 em mới xét năm kết quả đầu.

#### Trang chiếu 14 · Giữ mốc Z vẫn có thể chọn một đoạn Q mới · 9:13–9:26

**[Bấm 1 — Bắt đầu chuyến đi]**

Đây là ba phút đầu của cùng chuyến mô phỏng. Bên trái là các điểm Q gửi đi. Bên phải là GPS và mốc Z trên thiết bị. Ở giây 0, thiết bị tạo mốc đầu tiên và lấy mẫu đoạn 10.

**[Bấm 2 — Gửi tiếp khung]**

Ở giây 20 và 40, thiết bị phát hai khung còn lại của đoạn 10. Lớp bảo vệ chưa đến lịch đọc GPS.

**[Bấm 3 — Đổi mốc]**

Ở giây 60 và 120, thiết bị đổi mốc và chọn hai đoạn mới, lần lượt là đoạn 48 và đoạn 2.

**[Bấm 4 — Giữ mốc nhưng đổi đoạn]**

Đến giây 180, thiết bị giữ mốc cũ nhưng vẫn chọn đoạn 19. Ta thấy rõ việc cập nhật mốc, chọn đoạn và gửi từng khung là ba quyết định khác nhau.

#### Trang chiếu 14a · Hai bước lấy mẫu bảo vệ thông tin nào? · 9:26–9:45

Nếu nhìn lại toàn bộ kiến trúc, ta thấy GeoI-BQ kế thừa nguyên lý ngẫu nhiên hóa có kiểm soát của Geo-I ở hai giai đoạn. Giai đoạn thứ nhất là khi tạo và cập nhật mốc vị trí Z từ GPS thật. Giai đoạn thứ hai là khi lựa chọn đoạn truy vấn Q dựa trên belief.

Ở giữa hai giai đoạn này, belief tận dụng thông tin vị trí còn lại sau quá trình bảo vệ để hỗ trợ chất lượng dịch vụ. Khi có phản hồi, thiết bị dùng GPS thật để xếp hạng lại những địa điểm đã thu hồi.

Tuy nhiên, mặc dù thiết bị không gửi GPS thật trực tiếp lên máy chủ, các truy vấn Q vẫn bắt nguồn từ GPS. Vậy làm thế nào để giới hạn mức độ thông tin về quỹ đạo thật mà máy chủ có thể suy ra từ toàn bộ chuỗi tương tác này?

Đây là mục tiêu của phần phân tích và chứng minh toán học mà em sẽ trình bày tiếp theo.

## 5 · Phân tích và chứng minh toán học

### 5.1 · Ý tưởng và chiến lược chứng minh

#### Trang chiếu 14b · Thông tin từ GPS đi đến máy chủ như thế nào? · 9:45–10:45

Trước khi đi vào từng chứng minh cụ thể, em xin trình bày ý tưởng mà em sử dụng để xây dựng bảo đảm riêng tư cho phương pháp.

Như đã giới thiệu ở phần Geo-I, mục tiêu của chúng ta là giới hạn khả năng phân biệt hai vị trí thật thông qua cùng một đầu ra.

Ở đây, em mở rộng bài toán này lên hai quỹ đạo thật \(X\) và \(X'\), với cùng một chuỗi tương tác \(O\) mà máy chủ quan sát được.

Để giải quyết bài toán này, em tiếp cận từ hai phía.

**[Bấm 1 — Nhánh GPS, màu cam]**

Thứ nhất, em kiểm soát ngay từ nguồn thông tin riêng tư.

Trong toàn bộ quá trình tạo truy vấn, có hai thành phần trực tiếp sử dụng GPS thật, đó là REM và noisy reuse.

Nếu giới hạn được mức tiết lộ của hai thành phần này và kiểm soát sự tích lũy qua nhiều lần sử dụng, em có thể bảo vệ cả lịch sử nội bộ. Các bước tạo truy vấn tiếp theo chỉ dùng lịch sử đã bảo vệ và thông tin công khai nên kế thừa bảo đảm đó theo tính chất hậu xử lý.

Đây là mục tiêu của Mệnh đề 3.2 và 3.3.

**[Bấm 2 — Nhánh Q, màu xanh lá]**

Thứ hai, em tiếp cận từ phía đầu ra mà máy chủ thực sự quan sát được.

Chúng ta đã biết rằng belief được sử dụng để ưu tiên những phương án truy vấn có khả năng phục vụ người dùng tốt hơn.

Bây giờ, giả sử ta giữ nguyên lịch sử các đoạn đã chọn và phản hồi trước đó. Dù hai belief rất khác nhau, liệu ta có thể giữ cho xác suất chọn cùng một đoạn truy vấn không chênh lệch quá nhiều hay không?

Nếu thực hiện được điều này, chúng ta có thể xây dựng thêm một bảo đảm riêng tư độc lập với khoảng cách giữa hai quỹ đạo.

Đây là mục tiêu của Mệnh đề 3.4 và 3.5.

**[Bấm 3 — Một câu hỏi chung]**

Cuối cùng, cả hai hướng tiếp cận đều nhằm trả lời cùng một câu hỏi.

Với hai quỹ đạo thật \(X\) và \(X'\), xác suất để máy chủ quan sát được cùng một chuỗi tương tác \(O\) có thể chênh lệch nhau tối đa bao nhiêu lần?

Đây chính là likelihood ratio mà em cần giới hạn trong định lý bảo đảm riêng tư cho toàn bộ phương pháp.

Sau đây, em xin bắt đầu với cơ chế REM.

### 5.2 · Mệnh đề 3.2 · REM

#### Trang chiếu 15 · REM bảo toàn Geo-I trên mạng đường · 10:45–11:41

**[Bấm 1 — Đặt vấn đề]**

Ở phần kiến trúc, em dùng REM để ưu tiên các mốc gần người dùng. Tuy nhiên, nếu chỉ cần dịch GPS đi một đoạn ngắn mà xác suất tạo ra cùng một mốc đã thay đổi rất mạnh, mốc ấy có thể giúp phân biệt hai vị trí gần nhau.

Vì thế, câu hỏi đầu tiên là khi đổi GPS từ \(x\) sang \(x'\), xác suất REM sinh ra cùng một mốc thay đổi tối đa bao nhiêu lần?

**[Bấm 2 — Ví dụ minh họa]**

Quay lại ví dụ ba trạng thái đường ở phần kiến trúc.

Giả sử GPS thật của người dùng có thể nằm ở mét thứ 0 hoặc mét thứ 30.

Khi đó, xác suất để REM sinh ra cùng một mốc Z tại mét thứ 100 lần lượt là 33,15% và 38,62%.

Lấy xác suất lớn hơn chia cho xác suất nhỏ hơn, em được tỷ số xấp xỉ 1,165.

Trong khi đó, với tham số u bằng 0,01 và khoảng cách giữa hai GPS là 30 mét, cận Geo-I cho phép là \(e^{0{,}3}\), tương đương khoảng 1,35.

Như vậy, trong ví dụ này, cơ chế REM có tỷ số nằm trong cận Geo-I cho cặp vị trí và mốc đang xét.

**[Bấm 3 — Chứng minh tổng quát]**

Vậy làm thế nào để đảm bảo kết quả này đúng với mọi cặp vị trí GPS và mọi mốc Z?

Ở đây, em sử dụng bất đẳng thức tam giác.

\[
|d(x,a_v)-d(x',a_v)|\leq d(x,x')
\]

Nghĩa là khi GPS thật thay đổi một khoảng d, khoảng cách từ GPS đến một ứng viên bất kỳ cũng chỉ có thể thay đổi tối đa một khoảng d.

Nếu nhìn vào công thức xác suất của REM, chúng ta có hai thành phần cần kiểm soát, đó là trọng số hàm mũ ở tử số và tổng chuẩn hóa ở mẫu số.

Dựa trên bất đẳng thức tam giác, em có thể giới hạn tỷ số giữa hai trọng số bởi \(e^{ud/2}\).

Vì cả hai vị trí dùng chung tập trạng thái đường, em cộng bất đẳng thức cho từng trọng số theo chiều ngược lại. Nhờ vậy, tỷ số giữa hai tổng chuẩn hóa theo thứ tự đảo cũng không vượt quá \(e^{ud/2}\).

Nhân hai cận lại, ta được đúng cận Geo-I cần chứng minh.

\[
\frac{R_u(v\mid x)}{R_u(v\mid x')}
\leq e^{ud/2}e^{ud/2}
=e^{ud}
\]

Cộng bất đẳng thức này trên các trạng thái thuộc cùng một sự kiện đầu ra, ta có được bảo đảm Geo-I cho cơ chế REM.

Đó là lý do em dùng \(u/2\). Cả trọng số và tổng chuẩn hóa đều thay đổi, mỗi phần đóng góp tối đa một nửa số mũ. Như vậy, mỗi lần tạo mốc bằng REM, em có thể tính một đơn vị \(u\) vào ngân sách phiên.

### 5.3 · Mệnh đề 3.3 · Giữ mốc và ngân sách

#### Trang chiếu 16 · Từ phép thử giữ mốc đến ngân sách cả phiên · 11:41–12:51

**[Bấm 1 — Motivation]**

Ở phần kiến trúc, em giữ mốc còn phù hợp để tránh việc xe gần như đứng yên mà mốc lại thay đổi nhiều. Nhưng khi chính mốc ấy đã được REM bảo vệ, vì sao còn phải làm nhiễu quyết định giữ hay đổi?

Giả sử em sử dụng trực tiếp ngưỡng 200 mét.

Nếu người dùng cách mốc cũ 190 mét, thuật toán chắc chắn sẽ giữ lại mốc. Trong khi đó, nếu khoảng cách là 210 mét, thuật toán chắc chắn sẽ tạo mốc mới.

Như vậy, mặc dù hai vị trí có thể chỉ cách nhau 20 mét, quyết định của thuật toán đã hoàn toàn khác nhau.

Nếu biết kết quả phép thử, ta phân biệt được ngay hai trường hợp. Máy chủ không thấy trực tiếp quyết định này, nhưng quyết định có thể ảnh hưởng đến các truy vấn sau đó.

**[Bấm 2 — Minh họa phân phối Laplace]**

Để giải quyết vấn đề này, em cộng thêm một biến nhiễu được lấy mẫu từ phân phối Laplace trước khi thực hiện phép so sánh.

\[
Y=d(x,h)+\xi,\qquad
\xi\sim\operatorname{Laplace}(0,1/u)
\]

Với cấu hình thực nghiệm hiện tại, tham số scale của phân phối Laplace là 100 mét.

Trên hình, hai đường cong tương ứng với hai trường hợp khoảng cách thật là 190 và 210 mét. Phần diện tích bên phải ngưỡng 200 mét tương ứng với xác suất tạo mốc mới.

Sau khi thêm nhiễu, xác suất tạo mốc mới trong hai trường hợp này lần lượt là khoảng 45% và 55%.

Hai quyết định đều có thể xảy ra ở cả hai vị trí. Để chứng minh bảo đảm riêng tư, ta còn cần kiểm soát tỷ số xác suất của từng quyết định.

**[Bấm 3 — Chứng minh Laplace mechanism]**

Về mặt toán học, em tiếp tục sử dụng bất đẳng thức tam giác.

Với cùng một mốc cũ h, độ chênh lệch giữa hai khoảng cách không vượt quá khoảng cách giữa hai GPS thật.

Đây chính là tính chất 1-Lipschitz.

Vì sao em chọn Laplace? Mật độ của nó giảm theo hàm mũ của khoảng cách tới tâm. Với cùng một giá trị \(y\), khi chia hai mật độ, hệ số chung triệt tiêu. Hiệu hai khoảng cách đến \(y\) không vượt quá độ lệch giữa hai tâm, mà độ lệch ấy lại không vượt quá độ dịch GPS.

\[
\frac{f_x(y)}{f_{x'}(y)}
\leq e^{ud(x,x')}
\]

Khi tích phân trên cùng một miền quyết định, cận này vẫn được duy trì cho cả hai trường hợp reuse và refresh.

**[Bấm 4 — Budget Composition]**

Như vậy, mỗi lần thực hiện phép thử sẽ tiêu tốn một đơn vị ngân sách u. Nếu cần tạo mốc mới bằng REM, thuật toán tiêu tốn thêm một đơn vị.

Vì vậy, trước khi dùng GPS, thiết bị kiểm tra xem có đủ ngân sách cho nhánh tốn kém nhất hay không. Giữ mốc giúp ổn định tham chiếu. Riêng phép thử giữ mốc đã tốn một đơn vị, bằng chi phí của một lần tạo mốc bằng REM.

Để xét cả phiên, em cố định cùng một lịch sử đã bảo vệ trước mỗi bước. Theo quy tắc nhân, tỷ số xác suất của lịch sử đầy đủ bằng tích các tỷ số có điều kiện ứng với từng bước.

Lấy logarit của tích này, em chuyển phép nhân thành phép cộng. Vì thế em có thể cộng chi phí của từng lần kiểm tra và từng lần lấy mốc mới.

Sau đó, em sử dụng khoảng cách lớn nhất giữa hai quỹ đạo tại các thời điểm tương ứng, ký hiệu là \(D_\infty\), để chặn trên từng khoảng cách riêng lẻ.

Với tối đa 23 đơn vị ngân sách, ta có thể giới hạn tỷ số xác suất của cả lịch sử quan sát đã bảo vệ.

\[
\boxed{LR_E\leq e^{C_sD_\infty(X,X')}}
\]

Hệ số \(C_s\) bằng số đơn vị tối đa nhân với chi phí mỗi đơn vị.

\[
C_s=23u=0{,}23\,\mathrm{m}^{-1}
\]

Đây là kết quả của nhánh bảo đảm riêng tư thứ nhất.

### 5.4 · Mệnh đề 3.4 · Chọn đoạn Q

#### Trang chiếu 17 · Belief ảnh hưởng thế nào đến xác suất chọn đoạn Q? · 12:51–13:49

**[Bấm 1 — Motivation]**

Ở giây 60, thiết bị đã chọn đoạn 48 dù đoạn 40 có điểm cao nhất. Vì sao em lại cố ý giữ cơ hội cho những đoạn có điểm thấp hơn?

Em muốn kiểm soát phần thông tin mà quyết định chọn đoạn có thể tiết lộ về belief.

Nếu chúng ta luôn lựa chọn phương án có điểm cao nhất, một sự thay đổi trong belief có thể khiến một phương án đang chắc chắn được lựa chọn trở thành một phương án không bao giờ được lựa chọn.

Khi đó, cùng một lựa chọn có xác suất dương với belief này nhưng bằng 0 với belief kia. Tỷ số không còn cận hữu hạn. Vì thế, khi giữ nguyên lịch sử mở rộng, hai belief phải cho phép chọn cùng một tập đoạn. Đó là điều kiện chung miền hỗ trợ, hay common support.

**[Bấm 2 — Ví dụ minh họa]**

Em dùng cùng một phân phối nền cho hai belief. Mỗi đoạn trong thư viện đều có xác suất nền dương. Câu hỏi còn lại là có thể điều chỉnh các xác suất này đến đâu.

Quay lại ví dụ hai phương án A và B với xác suất nền đều bằng 50%.

Khi belief ưu tiên A, xác suất lựa chọn A tăng lên 55%. Ngược lại, khi belief ưu tiên B, xác suất lựa chọn A giảm xuống 45%.

Như vậy, khi xét cùng một quyết định lựa chọn A, likelihood ratio giữa hai trường hợp chỉ xấp xỉ 1,22.

**[Bấm 3 — Chứng minh Centered Query Kernel]**

Để giữ tổng xác suất bằng một, mỗi phần tăng thêm cho đoạn này phải được bù lại bằng phần giảm ở các đoạn khác. Đây là ý tưởng của phép điều chỉnh quanh điểm trung bình trên hình.

\[
p_a=w_a[1+\alpha(z_a-\mu)]
\]

Trong đó, \(w_a\) là xác suất nền, \(z_a\) là điểm phục vụ đã được chuẩn hóa và \(\mu\) là điểm trung bình có trọng số theo phân phối nền.

Công thức này được thiết kế để đảm bảo ba tính chất.

Thứ nhất, nếu chỉ cộng thêm theo điểm phục vụ, tổng xác suất có thể vượt quá một. Khi trừ \(\mu\), trung bình của các độ lệch theo \(w\) bằng không. Nhờ đó, phần tăng và phần giảm bù nhau đúng bằng lượng cần thiết.

Thứ hai, vì cả \(z_a\) và \(\mu\) đều nằm trong khoảng từ 0 đến 1, hiệu của chúng luôn nằm trong khoảng từ âm 1 đến 1.

Từ đó, em có thể thiết lập cận trên và cận dưới cho xác suất lựa chọn từng phương án.

\[
w_a(1-\alpha)\leq p_a\leq w_a(1+\alpha)
\]

Với \(w_a\) dương và \(\alpha\) nhỏ hơn 1, mọi phương án trong thư viện đều có xác suất được lựa chọn lớn hơn 0.

Thứ ba, khi xét cùng một phương án dưới hai belief khác nhau, với cùng lịch sử mở rộng, tập phương án và phân phối nền, em lấy cận trên chia cho cận dưới.

Vì cùng một đoạn có cùng xác suất nền ở cả hai trường hợp, thừa số \(w_a\) triệt tiêu.

\[
\frac{p_a(b)}{p_a(b')}
\leq\frac{1+\alpha}{1-\alpha}
\]

Đến đây em chọn \(\alpha\) bằng cách giải ngược. Em muốn tỷ số ở vế phải không vượt quá \(1+\varepsilon_{Q,j}\). Cho hai vế bằng nhau rồi giải theo \(\alpha\), em được mức điều chỉnh lớn nhất mà bất đẳng thức này cho phép.

\[
\alpha=\frac{\varepsilon_{Q,j}}{2+\varepsilon_{Q,j}}
\]

Ta thu được cận trên cho tỷ số xác suất.

\[
\boxed{1+\varepsilon_{Q,j}}
\]

Ở lần chọn đầu, với \(\Gamma_Q=1\), ta có \(\varepsilon_{Q,1}=0{,}5\), nên tỷ số khoảng 1,22 trong ví dụ nằm dưới cận 1,5.

Như vậy, ta đã giới hạn ảnh hưởng của hai belief bất kỳ lên một lần chọn đoạn với cùng lịch sử mở rộng. Đây là cận có điều kiện mà em sẽ dùng cho từng thừa số khi xét toàn phiên.

### 5.5 · Mệnh đề 3.5 · Hợp thành

#### Trang chiếu 18 · Hợp thành qua nhiều đoạn khi chưa biết thời lượng · 13:49–14:32

**[Bấm 1 — Đặt vấn đề]**

Ở phần kiến trúc, em chọn cả đoạn để ba khung nối tiếp nhau hợp lệ. Ở đây, cách thiết kế ấy còn cho biết ta cần tính mức tiết lộ cho bao nhiêu lần lựa chọn.

Máy chủ có thể ghép các quan sát. Một thay đổi nhỏ trong xác suất chọn từng đoạn vẫn có thể tích lũy thành chênh lệch lớn sau nhiều lần chọn.

Vì mỗi đoạn chỉ được lấy mẫu một lần, hai lần gửi tiếp theo chỉ phát các khung đã chọn. Ta không tính chúng như hai lần lấy mẫu mới.

Chẳng hạn, đến hết giây 180, thiết bị đã chọn bốn đoạn ở các giây 0, 60, 120 và 180. Trên hình, cận tăng từ 1,5 sau lần đầu lên gần 1,991 sau bốn lần.

**[Bấm 2 — Conditional Composition]**

Đoạn trước quyết định ta có thể đi tiếp đến đâu và đã thu hồi được những địa điểm nào. Vì thế, em dùng quy tắc nhân xác suất có điều kiện để tính đến sự phụ thuộc này.

Tại mỗi lần lựa chọn, em so sánh xác suất sinh ra cùng một đoạn Q dưới hai giả thuyết quỹ đạo, với điều kiện giữ nguyên lịch sử mở rộng trước đó.

Nhân các tỷ số có điều kiện rồi áp dụng Mệnh đề 3.4 cho từng thừa số, em thu được cận tích lũy \(R_n\).

\[
R_n=\prod_{j=1}^{n}(1+\varepsilon_{Q,j})
\]

Cách chứng minh này cho phép các lần lựa chọn phụ thuộc vào nhau mà không cần giả định chúng độc lập.

**[Bấm 3 — Phân bổ ngân sách]**

Một vấn đề khác là chúng ta không nhất thiết biết trước người dùng sẽ sử dụng dịch vụ trong bao lâu.

Nếu cứ dành một khoản cố định cho mỗi lần chọn, tổng chi phí sẽ tăng mãi.

Em muốn phân bổ nhiều hơn ở những lần đầu nhưng vẫn để lại một phần cho mọi lần chọn tiếp theo. Em dùng lịch giảm dần theo số thứ tự lần chọn.

\[
\varepsilon_{Q,j}=\frac{\Gamma_Q}{j(j+1)}
\]

Ta có thể viết mỗi phần thành hiệu của hai phân số liên tiếp.

\[
\frac{1}{j(j+1)}=\frac1j-\frac1{j+1}
\]

Khi cộng từ lần đầu đến lần thứ \(n\), các số hạng ở giữa triệt tiêu. Tổng chỉ còn \(\Gamma_Q\) nhân với \(1-1/(n+1)\). Chẳng hạn, sau bốn lần chọn, em đã phân bổ 80% ngân sách.

Như vậy, tổng phân bổ không vượt quá \(\Gamma_Q\) dù ta chưa biết khi nào chuyến đi kết thúc. Nhờ đó, tích các cận cho cả phiên cũng có một giới hạn hữu hạn.

Khi gửi lại, máy dùng khung cũ. Khi khởi động lại trong cùng phiên, máy phải giữ bộ đếm.

Đổi lại, càng về sau, belief càng ít ảnh hưởng đến lựa chọn. Đây là cận của nhánh Q mà em sẽ ghép với cận từ GPS.

### 5.5 · Tích lũy qua bốn đoạn

#### Trang chiếu 18a · Hai giới hạn tích lũy trong một phiên · 14:32–14:56

Đây là minh họa quá trình tích lũy của hai nhánh bảo đảm trên cùng chuyến đi đã trình bày ở phần kiến trúc.

Ở biểu đồ bên trái, sau 180 giây, thiết bị đã sử dụng 6 trong tổng số 23 đơn vị ngân sách GPS.

Ở biểu đồ bên phải, sau bốn lần lựa chọn đoạn Q, cận likelihood ratio tích lũy xấp xỉ 1,991.

Với \(\Gamma_Q=1\), em tính riêng các thừa số đầu và chặn phần còn lại của tích vô hạn. Nhờ đó, em thu được một cận chặt hơn cho mọi độ dài phiên.

\[
\boxed{R_\infty<2{,}437372}
\]

Nghĩa là dù phiên tương tác kéo dài, cận likelihood ratio của nhánh Q vẫn duy trì dưới giá trị này.

Đây là kết quả của nhánh bảo đảm riêng tư thứ hai.

### 5.6 · Định lý 3.1 · Toàn phiên

#### Trang chiếu 19 · Hai cận cho cùng một chuỗi quan sát · 14:56–16:09

Để ghép hai cận, em cần chỉ ra rằng cả hai áp dụng cho cùng một sự kiện mà máy chủ quan sát được.

**[Bấm 1 — Cận GPS]**

Khi cố định lịch sử đã bảo vệ \(E\) và bối cảnh công khai, các bước cập nhật belief, chấm điểm và chọn đoạn đều tuân theo cùng một quy luật dưới hai giả thuyết quỹ đạo.

Thiết bị dùng GPS thật và nhu cầu riêng để xếp hạng tại chỗ. Việc xếp hạng không làm thay đổi lịch gửi hay gửi lại.

Nhờ tính chất hậu xử lý, cận GPS vẫn đúng cho chuỗi tương tác mà máy chủ thấy. Đây là đường màu cam trên hình.

\[
LR\leq e^{C_sD_\infty}
\]

**[Bấm 2 — Cận Q]**

Ở nhánh Q, em đã có cận cho cả chuỗi lựa chọn. Với cùng lịch sử truy vấn, máy chủ có cùng quy luật phản hồi. Khi gửi lại, thiết bị dùng đoạn cũ.

Khi gộp các lịch sử có thể dẫn đến cùng một quan sát, ta vẫn giữ được cận này. Trên hình, đó là đường màu xanh lá.

\[
LR\leq R_n
\]

**[Bấm 3 — Định lý 3.1 và giao điểm]**

Định lý 3.1 cho phép dùng đồng thời cả hai cận cho cùng một tỷ số xác suất.

\[
\boxed{
LR\leq\min\{e^{C_sD_\infty},R_n\}
}
\]

Trục ngang biểu diễn độ lệch lớn nhất giữa hai quỹ đạo tại các thời điểm tương ứng. Trục đứng biểu diễn cận trên của logarit tỷ số xác suất. Với cấu hình hiện tại và cận Q chung cho mọi độ dài phiên, hai đường giao nhau ở khoảng 3,874 mét.

Chẳng hạn, nếu độ lệch lớn nhất là một mét thì cận GPS trên hình chặt hơn. Nếu độ lệch là năm mét thì cận Q chung chặt hơn.

**[Sau định lý — Quay lại hai câu hỏi ở trang 14b]**

Đến đây, chúng ta có thể quay lại hai hướng tiếp cận mà em đã đặt ra ở đầu phần chứng minh.

Ở nhánh thứ nhất, thông qua REM, noisy reuse và cơ chế kiểm soát ngân sách, em giới hạn được mức độ thông tin được khai thác từ GPS thật. Bảo đảm này đặc biệt có ý nghĩa khi hai quỹ đạo nằm gần nhau.

Tuy nhiên, do cận Geo-I tăng theo hàm mũ của khoảng cách, bảo đảm này có thể trở nên rất lỏng khi hai quỹ đạo cách xa nhau.

Đây chính là lý do em xây dựng thêm nhánh thứ hai. Thông qua việc kiểm soát phân phối xác suất lựa chọn đoạn truy vấn Q, em thiết lập thêm một giới hạn toàn cục, độc lập với khoảng cách giữa hai quỹ đạo.

Như vậy, chúng ta có thể thấy được vai trò của việc duy trì tính ngẫu nhiên ở cả hai giai đoạn, từ quá trình tạo mốc Z cho đến quá trình lựa chọn đoạn truy vấn Q.

Và vì cả hai cận đều giới hạn cùng một likelihood ratio của cùng một sự kiện quan sát được, em có thể sử dụng cận chặt hơn làm kết quả bảo đảm riêng tư cuối cùng.

### 5.7 · Diễn giải theo Bayes

#### Trang chiếu 20 · Từ xác suất ban đầu đến xác suất sau quan sát · 16:09–16:45

Vậy cận likelihood ratio vừa chứng minh có ý nghĩa như thế nào đối với khả năng suy luận của bên quan sát?

Để diễn giải kết quả này, em sử dụng định lý Bayes.

**[Bấm 1]**

Giả sử máy chủ đang cân nhắc hai giả thuyết về quỹ đạo thật của người dùng là tuyến A và tuyến B.

Theo định lý Bayes, tỷ lệ cược sau quan sát bằng tỷ lệ cược trước quan sát nhân với likelihood ratio mà em vừa giới hạn.

\[
\text{Posterior Odds}
=
\text{Prior Odds}\times LR
\]

**[Bấm 2]**

Trong trường hợp chỉ có hai giả thuyết và xác suất ban đầu của mỗi giả thuyết đều bằng 50%, sau khi quan sát toàn bộ phiên, xác suất hậu nghiệm của tuyến A sẽ nằm trong khoảng từ 29,09% đến 70,91%.

Nghĩa là dù quan sát toàn bộ phiên tương tác, mức độ tin tưởng của máy chủ vào một trong hai giả thuyết vẫn bị giới hạn.

**[Bấm 3]**

Em xin lưu ý rằng con số 70,91% chỉ áp dụng ở đây khi chỉ có hai giả thuyết ngang nhau và ngân sách Q bằng một.

Nếu bên quan sát đã có nhiều thông tin về người dùng từ trước, xác suất hậu nghiệm có thể cao hơn. Điều mà phương pháp kiểm soát là mức độ thay đổi do chuỗi tương tác cung cấp thêm.

### 5.8 · Định lý 3.4 · Điểm kỳ vọng

#### Trang chiếu 21 · Điểm lập kế hoạch tăng thì Recall có tăng không? · 16:45–17:27

Sau khi đã thiết lập bảo đảm về tính riêng tư, em tiếp tục xem xét chất lượng dịch vụ mà người dùng nhận được.

Câu hỏi đầu tiên là việc sử dụng belief để ưu tiên các đoạn truy vấn có điểm cao hơn có thực sự cải thiện chất lượng dịch vụ hay không.

**[Bấm 1 — Ví dụ minh họa]**

Quay lại ví dụ hai phương án A và B ở phần kiến trúc, với điểm chuẩn hóa lần lượt là 1 và 0.

Khi tăng xác suất lựa chọn A từ 50% lên 55%, điểm lập kế hoạch kỳ vọng cũng tăng từ 0,5 lên 0,55.

**[Bấm 2 — Chứng minh tổng quát]**

Về mặt toán học, bằng cách thay công thức Query Kernel vào công thức tính kỳ vọng, em chứng minh được rằng mức thay đổi kỳ vọng của một đại lượng f bất kỳ tỷ lệ với hiệp phương sai giữa điểm lập kế hoạch và đại lượng đó.

\[
E_p[f]-E_w[f]
=\alpha\operatorname{Cov}_w(z,f)
\]

Khi xét chính điểm lập kế hoạch, hiệp phương sai trở thành phương sai và luôn không âm.

\[
E_p[z]-E_w[z]
=\alpha\operatorname{Var}_w(z)\geq0
\]

Như vậy, cơ chế điều chỉnh xác suất luôn duy trì hoặc cải thiện kỳ vọng của điểm mà nó sử dụng để lập kế hoạch.

**[Bấm 3 — Phản ví dụ]**

Tuy nhiên, giả sử tại GPS thật, phương án A chỉ tìm được ba trong năm địa điểm cần thiết, trong khi phương án B tìm được bốn.

Khi đó, việc tăng xác suất lựa chọn A lại khiến Recall kỳ vọng giảm từ 70% xuống 69%.

Kết quả này cho thấy việc cải thiện điểm lập kế hoạch chưa đủ để đảm bảo chất lượng dịch vụ thực tế được cải thiện.

Điều này còn phụ thuộc vào mức độ tương quan giữa điểm đánh giá của thuật toán và chất lượng phục vụ thực sự.

### 5.9 · Mệnh đề 3.7 · Bộ nhớ và Recall

#### Trang chiếu 22 · Khi nào độ phủ của bộ nhớ bằng Recall@5? · 17:27–17:57

Tiếp theo, em xem xét vai trò của bộ nhớ đệm đối với chất lượng truy hồi địa điểm.

**[Bấm 1]**

Giả sử tại vị trí hiện tại của người dùng, năm trạm sạc tốt nhất theo kết quả tham chiếu là các trạm từ 1 đến 5.

**[Bấm 2]**

Nếu bộ nhớ của thiết bị đã chứa các trạm 2, 3 và 5, thì khi sử dụng cùng điều kiện lọc và quy tắc xếp hạng, cả ba trạm này vẫn sẽ xuất hiện trong năm kết quả đầu tiên.

Lý do là việc thiếu một số địa điểm trong danh mục không thể khiến thứ hạng của ba trạm này trở nên thấp hơn.

Khi đó, Recall@5 đạt 60%.

**[Bấm 3]**

Nếu thiết bị thu hồi thêm trạm số 4, Recall sẽ tăng lên 80%.

Kết quả này cho thấy tại cùng một vị trí, cùng nhu cầu tìm kiếm và với dữ liệu còn hiệu lực, việc mở rộng tập địa điểm trong bộ nhớ có thể duy trì hoặc cải thiện Recall.

#### Trang chiếu 22a · Vì sao có thêm địa điểm mà Recall vẫn giảm? · Tùy chọn

Tuy nhiên, trong quá trình di chuyển, vị trí thật của người dùng liên tục thay đổi.

Chẳng hạn, từ giây thứ 120 đến 140, số lượng địa điểm trong bộ nhớ tăng từ 402 lên 404, nhưng Recall đối với nhà hàng lại giảm từ 80% xuống 60%.

Nguyên nhân là khi người dùng di chuyển, danh sách địa điểm tham chiếu cũng thay đổi theo.

### 5.10 · Định lý 3.5 · Chất lượng cả phiên

#### Trang chiếu 23 · Mức chênh lệch chất lượng kỳ vọng trong cả phiên · 17:57–18:45

Cuối cùng, em xem xét việc sử dụng belief có thể làm thay đổi chất lượng dịch vụ kỳ vọng trên toàn bộ phiên ở mức độ nào.

**[Bấm 1 — Hai quá trình đối chiếu]**

Ở đây, em so sánh hai quá trình.

Quá trình thứ nhất là GeoI-BQ sử dụng belief để điều chỉnh xác suất lựa chọn đoạn truy vấn.

Quá trình thứ hai sử dụng cùng kiến trúc và các quy tắc công khai, nhưng giữ nguyên phân phối xác suất nền. Em gọi đây là Public-base.

Do mỗi quyết định lựa chọn đoạn Q có thể ảnh hưởng đến bộ nhớ và các phương án khả thi trong tương lai, em cần xem xét toàn bộ quá trình lựa chọn.

**[Bấm 2 — Logic chứng minh]**

Đầu tiên, em sử dụng Pearson Chi-squared divergence để đo mức độ chênh lệch giữa hai phân phối lựa chọn tại từng bước.

Vì điểm số nằm trong đoạn từ 0 đến 1 nên phương sai của nó không vượt quá một phần tư. Thay cận này vào công thức của Centered Query Kernel, ta có thể giới hạn độ phân kỳ \(\chi^2\) ở từng bước.

\[
\chi^2(p_j\Vert w_j)
\leq\frac{\alpha_j^2}{4}
\]

Em dùng kỳ vọng có điều kiện để hợp thành các cận theo thời gian, rồi áp dụng bất đẳng thức Cauchy–Schwarz để giới hạn khoảng cách biến phân toàn phần (Total Variation) của cả phiên.

\[
\operatorname{TV}(P_n,W_n)\leq
\frac12\sqrt{\prod_{j=1}^n(1+\alpha_j^2/4)-1}.
\]

**[Bấm 3 — Kết quả]**

Khi ngân sách Q bằng 1, cận này cho phép so sánh chất lượng kỳ vọng của hai phương án.

\[
\boxed{
|E_{P_n}[h]-E_{W_n}[h]|
<0{,}0553
}
\]

Nghĩa là với một thước đo chất lượng được chuẩn hóa trong khoảng từ 0 đến 1, chẳng hạn như Recall, mức chênh lệch tuyệt đối về chất lượng kỳ vọng giữa hai phương án nhỏ hơn 5,53 điểm phần trăm.

Đây là một bảo đảm tương đối so với phương án nền. Để xác định chất lượng dịch vụ thực tế cao đến đâu, chúng ta vẫn cần tiến hành đánh giá thực nghiệm.

**[Chuyển sang phần 6]**

Sau đây, em xin trình bày thiết lập thực nghiệm và các kết quả đánh giá phương pháp GeoI-BQ.

## 6 · Thiết lập thực nghiệm

#### Trang chiếu 24 · Sáu phương pháp được so sánh như thế nào? · 18:45–19:45

**[Bấm 1 — Dataset]**

Để đánh giá phương pháp đề xuất, em sử dụng SUMO để mô phỏng các chuyến đi trên mạng đường được trích xuất từ OpenStreetMap tại một khu vực ở Bắc Kinh.

Mạng đường bao gồm hơn 66 nghìn trạng thái đường, với 418 địa điểm quan tâm thuộc sáu loại khác nhau.

Tổng cộng em xây dựng 384 chuyến đi trong tám ngày, tương ứng với gần 250 nghìn quan sát GPS.

**[Bấm 2 — Train, Selection và Test]**

Để hạn chế tình trạng mô hình suy luận học thuộc các tuyến đường đã xuất hiện trong quá trình huấn luyện, em thực hiện phân chia dữ liệu theo nhóm tuyến.

Trong tổng số 48 nhóm tuyến, em sử dụng 20 nhóm để huấn luyện, 8 nhóm để lựa chọn mô hình suy luận và 20 nhóm còn lại để kiểm tra.

Ba tập dữ liệu này không có nhóm tuyến chung.

**[Bấm 3 — Benchmark & Statistical Evaluation]**

Em tiến hành so sánh tổng cộng sáu phương pháp.

Bao gồm GPS thật làm đối chứng, phương pháp chỉ công bố mốc nhiễu REM-Z, ba phương pháp được điều chỉnh từ các công trình liên quan và cuối cùng là GeoI-BQ.

Các phương pháp có dấu sao trên slide là những phiên bản được em điều chỉnh để có thể đánh giá trong cùng môi trường thực nghiệm.

Mỗi phương pháp được đánh giá trên cùng cửa sổ quan sát 600 giây. Với 20 nhóm tuyến kiểm tra, mỗi nhóm có hai chuyến và mỗi chuyến được chạy ba lần, em có tổng cộng 120 lượt đánh giá cho mỗi phương pháp.

Ngoài ra, em sử dụng bootstrap với 10 nghìn lần lấy mẫu lại theo nhóm tuyến để ước lượng khoảng tin cậy 95% cho các kết quả.

## 7 · Kết quả và đóng góp của từng thành phần

### 7.1 · Định vị và quỹ đạo

#### Trang chiếu 25 · Xem cả chuyến giúp định vị chính xác hơn bao nhiêu? · 19:45–21:00

**[Bấm 1 — S1 và S3]**

Câu hỏi đầu tiên em muốn kiểm chứng là liệu việc quan sát toàn bộ lịch sử truy vấn có giúp bên quan sát suy luận chính xác hơn vị trí của người dùng hay không.

Để trả lời câu hỏi này, em đối chiếu hai kịch bản S1 và S3.

Cả hai đều hướng đến việc xác định vị trí người dùng tại cùng một thời điểm. Điểm khác biệt nằm ở lượng thông tin mà bên quan sát được phép sử dụng.

Ở đây, em sử dụng hai thước đo là Hit100 và MAE. Xét về hiệu quả bảo vệ, Hit100 càng thấp và MAE càng cao thì càng tốt.

**[Bấm 2 — Kết quả các phương pháp đối chứng]**

Một kết quả đáng chú ý là phương pháp Fake-query Insertion.

Khi chỉ quan sát một gói truy vấn, tỷ lệ định vị thành công trong bán kính 100 mét là khoảng 53%, với sai số trung bình hơn 1,2 kilômét.

Tuy nhiên, khi được phép quan sát toàn bộ phiên, tỷ lệ định vị thành công tăng lên gần 99%, trong khi sai số trung bình giảm xuống chỉ còn khoảng 13 mét.

Kết quả này minh họa khá rõ vấn đề mà em đã đặt ra từ đầu luận văn. Một phương pháp có thể gây khó khăn cho việc suy luận tại từng thời điểm nhưng vẫn để lộ nhiều thông tin khi xét toàn bộ lịch sử.

**[Bấm 3 — Kết quả GeoI-BQ]**

Đối với GeoI-BQ, tỷ lệ định vị thành công trong cả hai kịch bản đều ở mức khoảng 0,188%, với sai số trung bình khoảng 2,1 kilômét.

Nếu so với phương án chỉ gửi trực tiếp mốc REM-Z, Hit100 giảm từ khoảng 18,5% xuống còn 0,188%.

Điều này cho thấy trong điều kiện thực nghiệm hiện tại, việc chuyển từ công bố trực tiếp Z sang gửi các đoạn Q đi kèm với mức giảm rõ rệt về khả năng định vị của các bộ suy luận đã được đánh giá.

**[Bấm 4 — S2]**

Tiếp theo, em xem xét trường hợp người dùng di chuyển đến một khu vực và có xu hướng dừng lại, chẳng hạn như nơi ở hoặc nơi làm việc.

Trong kịch bản S2, bên quan sát sử dụng lịch sử truy vấn trong phút cuối để ước lượng vị trí trung bình của người dùng trong khoảng thời gian này.

Với REM-Z, tỷ lệ định vị thành công đạt 37,5%.

**[Bấm 5 — S9 và S10]**

Đối với S9 và S10, bên quan sát sử dụng toàn bộ lịch sử để suy luận điểm xuất phát và điểm kết thúc của hành trình.

REM-Z đạt tỷ lệ định vị thành công lần lượt là 5,83% và 35%.

Trong khi đó, với GeoI-BQ, các bộ suy luận được đánh giá không có lần định vị thành công nào trong cả ba kịch bản S2, S9 và S10 trên 120 lượt kiểm tra.

Em xin lưu ý rằng kết quả 0% phản ánh những gì quan sát được trên tập kiểm thử hiện tại. Chúng ta chưa thể kết luận xác suất định vị thành công trong thực tế bằng 0.

Dấu sao trên bảng nhắc rằng đây là kết quả của các phiên bản điều chỉnh trên cùng bộ dữ liệu mô phỏng.

### 7.2 · Liên kết và dự đoán

#### Trang chiếu 26 · Đoán đúng gần 50% có đủ để kết luận về tính riêng tư? · 21:00–21:43

**[Bấm 1 — S4]**

Bên cạnh khả năng định vị, em tiếp tục đánh giá khả năng liên kết và dự đoán chuyển động của người dùng.

Trong kịch bản S4, em kiểm tra liệu bên quan sát có thể xác định hai chuyến đi thuộc cùng một nhóm tuyến hay không.

Đối với GeoI-BQ, độ chính xác cân bằng đạt 47,5%. Khoảng tin cậy 95% từ 40,00% đến 54,17% chứa mức 50%. Ta chưa thấy khác biệt rõ với mức đoán ngẫu nhiên, nhưng cũng chưa thể kết luận hai mức tương đương.

Tuy nhiên, do dữ liệu mô phỏng hiện tại chỉ có nhãn nhóm tuyến, kết quả này chưa cho phép đưa ra kết luận trực tiếp về khả năng liên kết danh tính người dùng hay phương tiện.

**[Bấm 2 — S5]**

Một vấn đề em muốn nhấn mạnh ở đây là việc bên quan sát chỉ đạt độ chính xác khoảng 50% chưa chắc đã phản ánh hiệu quả của cơ chế bảo vệ.

Chẳng hạn, trong kịch bản S5, khi dự đoán nhánh đường tiếp theo trước thời điểm rẽ, ngay cả khi được cung cấp GPS thật, bộ suy luận cũng chỉ đạt độ chính xác 50%.

Điều này cho thấy tại thời điểm đánh giá, bản thân dữ liệu đầu vào có thể chưa cung cấp đủ thông tin để dự đoán, hoặc mô hình hiện tại chưa khai thác được thông tin đó.

**[Bấm 3 — S6]**

Sự khác biệt thể hiện rõ hơn ở kịch bản S6.

Sau khi đã xuất hiện tín hiệu rẽ, GPS thật cho phép bên quan sát xác định đúng đích đến trong 100% các lượt thử.

Trong khi đó, với GeoI-BQ, độ chính xác chỉ còn khoảng 50,83%.

Trong trường hợp này, chúng ta có cơ sở thực nghiệm rõ ràng hơn để đánh giá tác dụng của cơ chế bảo vệ.

### 7.3 · Nhu cầu và kênh quan sát

#### Trang chiếu 27 · Đổi nhu cầu hoặc thêm một kênh quan sát thì sao? · 21:43–22:20

**[Bấm 1 — S7]**

Trong kịch bản S7, em giữ nguyên hành trình và các điều kiện phát truy vấn, sau đó thay đổi nhu cầu tìm kiếm của người dùng trên thiết bị.

Kết quả cho thấy toàn bộ nội dung gửi đến máy chủ vẫn được giữ nguyên trong các trường hợp kiểm tra.

Điều này xuất phát từ thiết kế truy vấn đồng thời cả sáu loại địa điểm và thực hiện xếp hạng trên thiết bị.

Tuy nhiên, do cả sáu phương pháp đều sử dụng chung giao diện truy vấn trong thực nghiệm, tính chất này được ghi nhận ở tất cả các phương pháp.

**[Bấm 2 — S8, bổ sung kênh quan sát]**

Trong kịch bản S8, em xem xét trường hợp máy chủ có thêm thông tin từ một người đi cùng.

Đối với Fake-query Insertion, khi chỉ quan sát một chuỗi truy vấn, tỷ lệ định vị thành công trong thí nghiệm này là khoảng 17%.

Khi bổ sung thêm chuỗi truy vấn đã được bảo vệ của người đi cùng, tỷ lệ này tăng lên hơn 68%.

Với GeoI-BQ, các bộ suy luận đã thử vẫn chưa ghi nhận lần định vị thành công nào trong hai trường hợp trên.

**[Bấm 3 — GPS thật của người đi cùng]**

Tuy nhiên, khi người đi cùng có vị trí trùng với người dùng tại thời điểm đánh giá và công bố GPS thật, tỷ lệ định vị thành công đạt 100% đối với tất cả các phương pháp được đối chiếu trên hình.

Kết quả này cũng cho thấy ranh giới của bảo đảm toán học đã trình bày. Bảo đảm cho một phiên tương tác không tự động bao phủ những kênh thông tin bên ngoài có tương quan với người dùng.

### 7.4 · Chất lượng và chi phí

#### Trang chiếu 28 · Tìm lại được bao nhiêu địa điểm và với chi phí nào? · 22:20–23:06

Sau khi đánh giá tính riêng tư, câu hỏi tiếp theo là người dùng phải đánh đổi điều gì để đạt được mức độ bảo vệ này.

**[Bấm 1 — Bốn nhu cầu tìm kiếm]**

Em đánh giá chất lượng dịch vụ trên bốn nhu cầu tìm kiếm khác nhau, bao gồm tìm địa điểm gần nhất, tiếp cận nhanh nhất, nằm trong một bán kính xác định và yêu cầu di chuyển vòng ít nhất.

**[Bấm 2 — Recall@5]**

Kết quả cho thấy GeoI-BQ đạt Recall@5 trung bình toàn phiên là 99,595%, với khoảng tin cậy 95% từ 99,224% đến 99,903%.

Nghĩa là trong điều kiện thực nghiệm hiện tại, phương pháp vẫn có thể thu hồi được phần lớn những địa điểm mà người dùng sẽ nhận được nếu sử dụng GPS thật với danh mục tham chiếu đầy đủ.

So với ba phương pháp được điều chỉnh từ các công trình liên quan, Recall của GeoI-BQ thấp hơn khoảng 0,4 điểm phần trăm.

**[Bấm 3 — Chi phí truy vấn]**

Tuy nhiên, kết quả này đi kèm với chi phí truy vấn cao hơn so với những phương pháp chỉ gửi một tọa độ tại mỗi thời điểm.

Cụ thể, trong một phiên 600 giây, cả REM-Z và GeoI-BQ đều gửi 31 gói truy vấn.

Nhưng do GeoI-BQ sử dụng năm tọa độ trong mỗi gói, tổng số lượt truy vấn theo tọa độ là 155, gấp năm lần REM-Z.

Nếu so với Semantic Correlation, hai phương pháp có cùng số lượng truy vấn theo tọa độ, trong khi Fake-query Insertion sử dụng trung bình khoảng 190 lượt.

Như vậy, chúng ta cần xem xét đồng thời cả ba yếu tố là tính riêng tư, chất lượng dịch vụ và chi phí để đánh giá hiệu quả của phương pháp.

### 7.5 · Vai trò của từng thành phần

#### Trang chiếu 29 · Thành phần nào giúp tìm lại đúng địa điểm? · 23:06–24:15

Một câu hỏi mà em đặc biệt quan tâm sau khi có kết quả thực nghiệm là tại sao GeoI-BQ có thể đạt Recall cao như vậy, và từng thành phần trong kiến trúc thực sự đóng góp bao nhiêu.

Để trả lời câu hỏi này, em thực hiện thêm một số thí nghiệm ablation.

**[Bấm 1 — Vai trò của cache]**

Đầu tiên là vai trò của bộ nhớ đệm.

Khi giữ nguyên các truy vấn và phản hồi, nếu thiết bị chỉ sử dụng kết quả của gói hiện tại, Recall đạt khoảng 96,78%.

Khi sử dụng bộ nhớ tích lũy trong toàn bộ phiên, Recall tăng lên 99,595%, tương ứng với mức cải thiện khoảng 2,82 điểm phần trăm.

Điều này cho thấy những địa điểm đã được thu hồi ở các thời điểm trước vẫn có thể tiếp tục mang lại giá trị cho người dùng.

**[Bấm 2 — Retrieval Depth]**

Thứ hai là độ sâu phản hồi của dịch vụ.

Khi giữ nguyên vị trí và thời điểm truy vấn nhưng chỉ sử dụng 30 địa điểm đầu tiên thay vì 60 địa điểm cho mỗi loại tại mỗi tọa độ, Recall giảm xuống còn 94,17%.

Chênh lệch giữa hai cấu hình là khoảng 5,43 điểm phần trăm.

Như vậy, số lượng địa điểm mà nhà cung cấp cho phép truy hồi cũng có ảnh hưởng đáng kể đến chất lượng dịch vụ.

**[Bấm 3 — Vai trò của belief]**

Kết quả thứ ba là một kết quả khá thú vị.

Khi em đặt ngân sách Query bằng 0, tức loại bỏ hoàn toàn ảnh hưởng của belief lên phân phối lựa chọn đoạn Q, phương án Public-base lại đạt Recall trung bình 99,711%, cao hơn GeoI-BQ khoảng 0,116 điểm phần trăm.

Khoảng tin cậy 95% của chênh lệch theo cặp từ −0,253 đến −0,006 điểm phần trăm khi lấy GeoI-BQ trừ Public-base.

**[Bấm 4 — Liên hệ kết quả toán học]**

Kết quả này phù hợp với giới hạn của Định lý 3.4 mà em đã trình bày trước đó.

Việc ưu tiên những phương án có điểm lập kế hoạch cao hơn chỉ đảm bảo duy trì hoặc cải thiện kỳ vọng của chính điểm lập kế hoạch.

Đối với Recall thực tế, chiều thay đổi tại mỗi bước còn phụ thuộc vào hiệp phương sai giữa hai đại lượng này. Chênh lệch toàn phiên vừa quan sát được chưa đủ để xác định dấu của hiệp phương sai tại từng bước.

**[Bấm 5 — Catalogue Saturation]**

Để tìm hiểu nguyên nhân, em tiếp tục kiểm tra mức độ bao phủ danh mục địa điểm trong quá trình truy vấn.

Kết quả cho thấy ngay từ gói truy vấn đầu tiên, thiết bị đã thu hồi được trung bình khoảng 380 trên tổng số 418 địa điểm, tương đương gần 91% danh mục.

Đến cuối phiên, tỷ lệ này đạt khoảng 99,49%.

Khi phần lớn danh mục đã có sẵn trên thiết bị, dư địa để cải thiện chất lượng dịch vụ thông qua việc lựa chọn Q theo vị trí ước lượng có thể trở nên khá nhỏ.

Do đó, kết quả thực nghiệm hiện tại cho thấy vai trò rõ ràng của bộ nhớ đệm và độ sâu phản hồi. Riêng lợi ích bổ sung của việc thích nghi theo belief vẫn cần được kiểm chứng trên những danh mục lớn hơn và có tính động cao hơn.

## 8 · Giới hạn và hướng phát triển

#### Trang chiếu 30 · Những điều cần kiểm chứng thêm · 24:15–25:00

Từ những kết quả vừa trình bày, em nhận thấy luận văn vẫn còn một số giới hạn.

**[Bấm 1 — Dữ liệu và danh mục POI]**

Thứ nhất, thực nghiệm hiện tại được thực hiện trên một danh mục gồm 418 địa điểm với thông tin tương đối tĩnh. Bộ lập kế hoạch cũng được phép tiếp cận toàn bộ danh mục trong quá trình mô phỏng.

Trong tương lai, em muốn mở rộng đánh giá sang những danh mục lớn hơn, có thông tin thay đổi theo thời gian và thiết bị chỉ biết trước một phần dữ liệu.

**[Bấm 2 — Privacy Budget]**

Thứ hai, với thời lượng thực nghiệm 600 giây và khoảng cách tối thiểu giữa hai lần cập nhật GPS là 60 giây, ngay cả trong trường hợp luôn tạo mốc mới, thiết bị cũng chỉ tiêu tốn tối đa 21 trong tổng số 23 đơn vị ngân sách.

Do đó, thực nghiệm hiện tại chưa đánh giá được chất lượng dịch vụ sau khi ngân sách GPS đã cạn.

Đây là một vấn đề cần được kiểm chứng trên những hành trình dài hơn.

**[Bấm 3 — Khả năng triển khai thực tế]**

Cuối cùng, em muốn tiếp tục đánh giá phương pháp trên dữ liệu người dùng thực tế, ở những khu vực địa lý khác nhau và với những mô hình suy luận có thêm thông tin phụ.

Bên cạnh đó, để tiến đến triển khai thực tế, cần kiểm chứng thêm sai số số học của các cơ chế lấy mẫu, khả năng khôi phục trạng thái sau gián đoạn, cũng như đo lường độ trễ, băng thông và mức tiêu thụ năng lượng trên thiết bị.

## 9 · Kết luận

#### Trang chiếu 31 · Bảo vệ quỹ đạo khi tìm địa điểm liên tục · 25:00–25:30

**[Bấm 1 — Tổng kết đóng góp]**

Tóm lại, trong luận văn này, em tập trung giải quyết bài toán bảo vệ tính riêng tư về quỹ đạo cho người dùng thực hiện các truy vấn địa điểm liên tục.

Về mặt mô hình bài toán, em đã hệ thống hóa các mục tiêu bảo vệ và đề xuất một khung đánh giá chung với bốn nhóm mục tiêu và mười kịch bản suy luận.

Về mặt phương pháp, em đề xuất GeoI-BQ và xây dựng bảo đảm toán học cho toàn bộ phiên tương tác thông qua hai cận riêng tư bổ sung cho nhau.

**[Bấm 2 — Tổng kết kết quả]**

Về mặt thực nghiệm, trên dữ liệu mô phỏng và các mô hình suy luận đã đánh giá, GeoI-BQ cho thấy khả năng hạn chế đáng kể việc suy luận vị trí và quỹ đạo, đồng thời duy trì Recall@5 trung bình ở mức khoảng 99,6%.

Kết quả này đi kèm với chi phí truy vấn cao hơn so với các phương pháp chỉ gửi một tọa độ, và lợi ích riêng của cơ chế thích nghi theo belief vẫn cần được kiểm chứng thêm trong những điều kiện dữ liệu khác.

Dạ, trên đây là toàn bộ nội dung trình bày của em.

Em xin cảm ơn thầy đã dành thời gian lắng nghe và rất mong nhận được những nhận xét, góp ý của thầy để em có thể tiếp tục hoàn thiện luận văn của mình ạ.

## Khi hội đồng hỏi · Sau phần trình bày

| Câu | Câu hỏi có thể gặp | Cách trả lời ngắn |
|---|---|---|
| 1 | Tại sao lấy giá trị nhỏ hơn của hai cận? 0,23 có bắt buộc không? | Hai cận đều giới hạn tỷ số xác suất của cùng chuỗi quan sát dưới cùng hai quỹ đạo. Cận chặt hơn vẫn đúng khi cả hai nhóm giả thiết đều thỏa. 0,23 trên mét là kết quả của 23 đơn vị, mỗi đơn vị 0,01 trên mét, trong cấu hình tham chiếu. Bộ đếm phải theo suốt phiên. Nếu giờ kết thúc tự tiết lộ tuyến hoặc hai phiên được liên kết, cần xét lại bối cảnh và phép hợp thành. |
| 2 | Có thể kết luận người quan sát không bao giờ đoán trúng điểm cuối không? | Với cách suy luận chọn trước, ở S10 có 0 lần trúng trong 120 lượt của 20 nhóm tuyến. Con số ấy mô tả mẫu đã chấm. Một bên có thông tin khác hoặc dữ liệu ở địa bàn khác có thể đạt tỷ lệ cao hơn. **Vì sao tách S2 khỏi S10?** S2 lấy trung bình GPS ở giây 540, 560, 580 và 600, chỉ xem các truy vấn trong phút cuối. S10 dùng toàn bộ chuyến để đoán GPS ở giây 600. Nếu xe đã đứng yên, hai đáp án có thể trùng nhau. Với REM-Z, Hit100 tăng từ 18,522% ở S1 lên 37,5% ở S2, nhưng cả mục tiêu lẫn cửa sổ quan sát đều thay đổi. Muốn tách vai trò của lịch sử, hãy đối chiếu S1 và S3. |
| 3 | S5 và S6 đều đo tương lai, sao kết luận khác nhau? | Ở S5, ngay cả khi thấy GPS thật, độ chính xác chọn nhánh cũng chỉ ở mức 50% trong phép thử hai nhánh. Ở S6 sau rẽ, GPS thật phân biệt được hai đích với 100%, còn GeoI-BQ đạt 50,83%. Với S8, nếu người đi cùng công bố GPS và đang ở sát người dùng thì có thêm một kênh định vị ngoài dữ liệu Q. |
| 4 | Nếu chỉ dùng thông tin công khai đã đạt Recall cao hơn, vì sao cần belief? | Belief cho phép điều chỉnh việc truy hồi theo vùng có khả năng chứa người dùng trong ngân sách cho phép. Định lý cho biết mức cải thiện của điểm dùng để chọn đoạn. Trên danh mục tĩnh này, bản công khai đạt 99,711% so với 99,595% của bản có belief. Thí nghiệm chưa chứng tỏ lợi ích tăng thêm về Recall của việc điều chỉnh đó. |
| 5 | Tại sao vài thước đo của bài gốc ghi N/A? | Mỗi phép đo đòi hỏi đúng đầu ra và đầu vào. Thước đo chênh lệch chi phí đường đi ở công thức 13 cho 47,44 m với TransProtect điều chỉnh và 688,65 m với REM-Z trên các trường hợp đủ điều kiện. GeoI-BQ gửi một tập tọa độ, nên không có một tọa độ báo cáo duy nhất để thay trực tiếp vào cùng công thức. |

**Nghiên cứu ở trang chiếu 3.** [12] de Montjoye và cộng sự (2013), [Unique in the Crowd: The privacy bounds of human mobility](https://doi.org/10.1038/srep01376). Nhóm tác giả khảo sát 15 tháng dữ liệu di động, ghi thời gian theo giờ và vị trí theo trạm phát sóng. 95% là tỷ lệ dấu vết có thể phân biệt duy nhất trong tập dữ liệu. Để gắn một dấu vết với danh tính thật cần thêm thông tin bên ngoài.

**Nguồn để ôn.** Khung bốn mục tiêu và mười kịch bản ở Chương 1, đầu ra của từng công trình ở Chương 2. Công thức và điều kiện của các cận ở Chương 3, đặc biệt trang in 22–32. Hình bản đồ ở trang chiếu 14 dùng đúng chuyến ở Bảng 3.1, mục 3.4.8. Kết quả chính ở Chương 4, trang in 39–41. Thí nghiệm so với cách chọn đoạn hoàn toàn công khai ở trang in 49.

## 6. Điểm mới của GeoI-BQ

### EV Querying đã kết hợp Geo-I với điểm giả và xử lý cục bộ. Luận văn đóng góp thêm điều gì?

Đúng là Atmaca và cộng sự đã kết hợp ba ý đó khi tìm trạm sạc. Trong luận văn, em xét trường hợp thiết bị liên tục chọn nơi hỏi dịch vụ dựa trên những gì nó đã biết về hành trình. Khi đó, ngay cả cách chọn truy vấn cũng có thể tiết lộ thông tin. Vì vậy, em cần giải thích cả cách chọn lẫn mức tiết lộ sau nhiều lần chọn.

**Cách chọn.** Với cùng lịch sử công khai, thiết bị giữ cùng tập đoạn khả thi. Belief chỉ thay đổi xác suất chọn từng đoạn. Thiết bị lấy điểm chuẩn hóa của mỗi đoạn trừ đi điểm trung bình theo phân phối nền công khai. Ngân sách từng lần chọn giới hạn mức điều chỉnh xác suất theo hiệu này.

**Điều chứng minh được.** Một cận đi từ các lần dùng GPS, cận kia đi từ các lần chọn đoạn. Nếu cả hai cùng áp dụng cho một chuỗi quan sát, ta lấy cận chặt hơn. Với dịch vụ, luận văn nêu điều kiện để chuyển từ điểm dùng khi lập kế hoạch sang chất lượng danh sách địa điểm thực nhận. Điểm lập kế hoạch tăng chưa đủ để kết luận Recall tăng.

**Cách đối chiếu.** Các phương pháp có thể gửi số gói và số điểm khác nhau. Em cố định hành trình, thời gian quan sát và mục tiêu suy luận. Sau đó em đo sai số định vị, kiểm tra danh sách POI trả về và tính cả chi phí của các gói chèn thêm.

### Các công trình cần phân biệt khi phản biện

EV Querying (2024) [4] là tiền lệ về truy vấn trạm sạc. CPCROK (2025) [5] xét khả năng liên kết các lần phát tín hiệu của cùng một xe. DP-FETC (2025) [6] phát hành quỹ đạo tổng hợp sau chuyến đi.

PTPPM [7] xét mạng đường, tương quan và ngân sách riêng tư. Bản tiền công bố ra năm 2025, bản tạp chí năm 2026. SoK (2024) [8] phân biệt bảo vệ một điểm, một quỹ đạo và một người dùng. Geo-I của Andrés và cộng sự (2013) [9] là nền tảng cho bất đẳng thức ở trang chiếu 6.

**Đối chiếu luận văn.** Chương 2, mục 2.1 về Geo-I, mục 2.2–2.5 và Bảng 2.1 về các công trình. Trang chiếu 5 mô tả cơ chế gốc [1]–[3]. Trang chiếu 24 dùng các bản điều chỉnh có dấu sao. TransProtect dùng Markov, Semantic Correlation dùng dữ liệu POI công khai và chuyển động học từ tập huấn luyện, còn Fake-query Insertion dùng mạng đường và lịch sử.

## Phản biện về phần toán

### 7. Vì sao đôi lúc dùng cận theo từng thời điểm?

Mỗi lần cập nhật sau mốc đầu chỉ tốn tối đa hai đơn vị. Nếu hai tuyến chỉ cách xa ở một mốc, tính tất cả các đơn vị theo độ lệch tại mốc đó sẽ quá lỏng. Ta giữ mốc đầu rồi cộng các độ lệch lớn nhất có thể được tính phí.

### 8. Tại sao lấy mẫu số nguyên vẫn đúng?

Chia trọng số nguyên của từng đoạn cho tổng cho đúng phân phối sau lượng tử hóa. Mỗi số nguyên được rút đều nên xác suất rơi vào khoảng của đoạn bằng đúng phần độ dài khoảng ấy. Cần nguồn bit đều và mới.

### 9. Con số 2,437372 lấy từ đâu?

Giữ nguyên tích 11 thừa số đầu, rồi chặn phần đuôi bằng 12 chia 11. Tích hai phần nhỏ hơn 2,437372. Đây là cận trên. Tương tự, mốc 3,874 m dùng cận trên này và ngân sách 0,23 trên mét của cấu hình tham chiếu.

### 10. Vì sao không dùng 70,91% để dự đoán Hit100?

Để đo Hit100, câu hỏi đúng là trước khi xem truy vấn, một hình tròn bán kính một trăm mét chứa được bao nhiêu xác suất vị trí. Khi cận tỷ số đúng cho mọi cặp tuyến, ta áp dụng Bayes cho từng hình tròn và chặn bằng mức tập trung lớn nhất. Tiên nghiệm ấy chưa biết ngoài thực địa.

### 11. Nếu quan sát nhiều chuyến hoặc người đi cùng thì sao?

Chỉ nhân các cận khi từng kênh vẫn thỏa cận sau khi biết lịch sử chung, với điều kiện về nguồn ngẫu nhiên. GPS thật của người đi cùng có thể tiết lộ vị trí qua kênh riêng.

### 12. Khi không dùng belief, truy vấn có độc lập với GPS không?

Có, nếu điểm số là đường duy nhất để dữ liệu riêng ảnh hưởng đến gói gửi. Khi ngân sách Q bằng không, mọi đoạn được chọn theo phân phối nền chung. Quy nạp theo lịch sử cho cùng phân phối truy vấn. Bản nền mạnh hơn về riêng tư và có Recall nhỉnh hơn trên danh mục đã thử.

### 13. Phải kiểm tra gì để kết luận điều chỉnh theo belief có ích?

Cần biết sai số giữa điểm đại diện và chất lượng thật. Khi mức điều chỉnh dương, nếu hiệp phương sai giữa điểm lập kế hoạch và điểm đại diện lớn hơn phần phạt do sai số, chất lượng kỳ vọng tại lần chọn này tăng. Độ chính xác số học không thay thế được phép đo sai số dự báo.

### 14. Cận 5,53 điểm phần trăm được kiểm tra thế nào?

Giới hạn phương sai tại từng lần chọn, rồi nhân các cận của mômen bậc hai bằng kỳ vọng có điều kiện. Cauchy–Schwarz chuyển kết quả sang khoảng cách biến phân. Tính 64 thừa số đầu bằng phân số và chặn phần đuôi bằng tích phân.

### 15. Recall 99,595% có phải mức tối thiểu được bảo đảm?

Đó là kết quả quan sát. Để chuyển cận dưới trên miền tham chiếu sang GPS thật, cần trừ sai lệch phân phối và sai số dự báo chất lượng. Cả hai chưa được hiệu chuẩn trên dữ liệu người dùng thực. Phản hồi và thông tin trong bộ nhớ cũng phải đủ, còn hiệu lực.

### 16. Mô phỏng đã chứng nhận bảo đảm trên thiết bị chưa?

Chưa. Định lý dùng các phân phối lý tưởng. Khi triển khai còn phải kiểm tra sai số số học, nguồn ngẫu nhiên, việc khôi phục trạng thái sau gián đoạn và các tín hiệu ngoài tập quan sát đã mô hình hóa.


## Phản biện về thực nghiệm

### 17. Vì sao chia theo nhóm tuyến và chỉ có 120 lượt kiểm tra?

Nếu chia ngẫu nhiên từng chuyến, mô hình có thể gặp lại một hành trình gần giống lúc huấn luyện. Em giữ các chuyến cùng nhóm ở một tập. Tập kiểm tra có 20 nhóm, mỗi nhóm dùng hai chuyến ở hai ngày cuối, mỗi chuyến chạy ba lần. Tổng cộng là 120 lượt trên 40 chuyến. Đây vẫn là bản đồ và tập tuyến từng dùng khi phát triển.

### 18. Các bản điều chỉnh khác bài báo gốc ở đâu?

Với TransProtect, em thay bộ dự đoán gốc bằng Markov. Với Semantic correlation, em dùng thông tin POI công khai và chuyển động thực nghiệm. Với Fake-query insertion, em dựa trên mạng đường và lịch sử mô phỏng để chèn gói giả. Kết quả chỉ áp dụng cho ba bản điều chỉnh này. Em giữ lịch gửi và tính cả gói chèn thêm.

### 19. Nếu bộ suy luận mạnh hơn thì Hit100 có còn thấp?

Ví dụ ở S1, đổi từ trọng tâm sang trung vị theo trục trên cùng dữ liệu thì số lần trúng tăng từ 7 lên 18 trong 3.720 mốc. Em giữ bộ đã chọn trước khi kiểm tra để báo cáo chính và ghi riêng phép thử độ nhạy. Cận lý thuyết giới hạn tỷ số xác suất trong mô hình quan sát đã nêu, không hứa mọi bộ suy luận đều đạt Hit100 dưới 0,2%.

### 20. Khoảng tin cậy có phản ánh 120 mẫu độc lập không?

Không. Hai chuyến cùng nhóm có đường đi tương tự và ba lần chạy lại mỗi chuyến dùng chung quỹ đạo. Nếu coi 120 lượt là độc lập, ta có thể đánh giá thấp độ bất định.

Mỗi lần bootstrap, em rút 20 nhóm có hoàn lại. Nếu một nhóm được chọn hai lần, cả sáu lượt của nhóm ấy được tính hai lần cho cả hai phương án. Em tính hiệu Recall của GeoI-BQ trừ nền công khai trên chính mẫu đó. Sau 10.000 lần, hai phân vị 2,5% và 97,5% của các hiệu cho khoảng tin cậy 95%.

Hiệu quan sát là −0,116 điểm phần trăm. Khoảng từ −0,253 đến −0,006 điểm phần trăm nằm hoàn toàn dưới 0, nên dữ liệu ủng hộ lợi thế nhỏ của phương án nền trên tập này. Đây là khoảng cho chênh lệch ghép cặp. Chưa thể suy rộng sang địa bàn khác hay kết luận belief luôn làm giảm Recall.

### 21. Cùng dự đoán đúng gần một nửa, vì sao S6 có ý nghĩa hơn S5?

Đối chứng GPS thật ở S5 vẫn chỉ chọn đúng nhánh 50%. Tín hiệu rẽ có thể chưa xuất hiện ở lần gửi gần nhất. Ở S6 sau tín hiệu rẽ, GPS thật phân biệt đúng cả hai đích trong mọi lượt, còn GeoI-BQ đạt 50,83%. Kết quả này đáng chú ý trong bài toán hai đích, chưa đủ để suy rộng sang mọi dự báo đích đến.

### 22. Có thể tuyên bố đã bảo vệ danh tính và ý định không?

S4 chỉ kiểm tra hai chuyến có cùng nhóm tuyến. Không có nhãn chủ xe hoặc phương tiện. S7 thay mục đích và loại địa điểm trong khi giữ cố định lịch sử còn lại. Nội dung truyền giống nhau cho thấy yêu cầu thật không đi trực tiếp vào bản tin. Bên quan sát vẫn có thể dùng hướng di chuyển hoặc tài khoản để đoán ý định.

### 23. Đi cùng người khác có làm thay đổi kết quả không?

Có. Khi bổ sung cách kết hợp hai chuỗi đã bảo vệ, Hit100 của bản Fake-query tăng từ 16,67% lên 68,33%. GeoI-BQ vẫn có 0 lần trúng trong phép thử đó. Nếu người đi cùng công bố GPS thật đúng lúc hai người trùng vị trí thì chỉ cần dùng vị trí ấy. Phải kiểm tra từng nguồn quan sát trước khi áp dụng cận nhiều kênh.

### 24. Chi phí cao gấp năm lần có nghĩa là tốn pin gấp năm lần không?

Hệ số năm chỉ so số tọa độ. REM-Z và GeoI-BQ đều gửi 31 gói, lần lượt chứa 31 và 155 tọa độ cả phiên. Kích thước được đo trên JSON của yêu cầu và chỉ mục trả về. Chưa đo đủ siêu dữ liệu, giao thức truyền, độ trễ hay năng lượng. Không thể suy ra tỷ lệ pin từ số tọa độ.

### 25. Có thể coi Recall của GeoI-BQ và REM-Z là tương đương không?

Chênh lệch là −0,105 điểm phần trăm. Khoảng tin cậy 95% từ −0,542 đến 0,275 chứa 0, nên chưa kết luận được khác biệt hay tương đương. Với ba bản điều chỉnh, cả ba khoảng đều âm.

## Ví dụ bổ sung

### 26. Belief thay đổi xác suất chọn đoạn bao nhiêu?

![Belief thay đổi xác suất chọn đoạn bao nhiêu?](architecture_review/figures/kernel.pdf)

Bên trái là 24 đoạn đầu, mỗi đoạn có cùng xác suất nền. Sau khi xét belief, xác suất của đoạn 10 tăng từ 4,17% lên 4,24%. Bên phải là 52 đoạn ở giây 60. Khả năng tìm thêm địa điểm đã làm nền khác nhau. Với đoạn 48, belief còn kéo xác suất xuống một chút. Dù vậy, máy vẫn có thể rút trúng đoạn này.

> Để kiểm tra cận, so hai belief ở cùng lịch sử và cùng nền. Không lấy tỷ số giữa hai thời điểm trên hình.

### 27. Từ xác suất sinh mốc đến mức tin vào một tuyến

![Từ xác suất sinh mốc đến mức tin vào một tuyến](architecture_review/figures/proof.pdf)

Bên trái, em lấy hai vị trí ở giây 0 và 20 làm hai đầu vào giả định cho cùng một lần REM đầu tiên. Cả hai đều có thể sinh ra mốc đã thấy, với xác suất khác nhau. Bên phải, em đổi câu hỏi sang khả năng nhận biết tuyến đường. Nếu ban đầu đã tin tuyến A đến 80%, cận trên sau quan sát có thể lên đến 90,70%.

> Ở giây 20 máy thực sự không tạo Z. Khoảng bên phải dùng cận chung cho cả phiên với hai giả thuyết, không phải Hit100.
