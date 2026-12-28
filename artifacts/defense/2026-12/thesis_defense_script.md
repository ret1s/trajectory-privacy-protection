# Lời trình bày bảo vệ luận văn của Ngô Minh Hạnh

Bài nói gồm 31 trang chiếu, kết thúc ở 19:30 và còn 30 giây dự phòng. Giọng máy đọc mất khoảng 15 phút 46 giây, chưa tính lúc bấm, chỉ hình và dừng để giải thích. Trên bản presenter, trang 2–31 mở đầu chỉ với tiêu đề. **[Bấm 1]** hiện ý đầu tiên. Theo dõi số ở chân trang. Bản đầy đủ để ôn nằm sau phần hỏi đáp.

| Thời gian | Trang chiếu | Nội dung | Thời lượng |
|---|---|---|---:|
| 0:00–1:30 | 1–4 | Giới thiệu | 1:30 |
| 1:30–2:30 | 5–6 | Công trình liên quan | 1:00 |
| 2:30–4:00 | 7–9 | Bài toán và khung đánh giá | 1:30 |
| 4:00–7:00 | 10–14 | Kiến trúc và thuật toán GeoI-BQ | 3:00 |
| 7:00–12:00 | 15–20 | Bảo đảm riêng tư | 5:00 |
| 12:00–14:00 | 21–23 | Chất lượng dịch vụ | 2:00 |
| 14:00–14:45 | 24 | Thiết lập thực nghiệm | 0:45 |
| 14:45–15:45 | 25 | Định vị từ một gói và cả chuyến | 1:00 |
| 15:45–16:55 | 26–27 | Liên kết, dự đoán và kênh quan sát | 1:10 |
| 16:55–17:30 | 28 | Chất lượng và chi phí | 0:35 |
| 17:30–18:30 | 29 | Đóng góp của từng thành phần | 1:00 |
| 18:30–19:05 | 30 | Giới hạn và hướng phát triển | 0:35 |
| 19:05–19:30 | 31 | Kết luận | 0:25 |
| 19:30–20:00 | – | Thời gian dự phòng | 0:30 |

## 1. Mở đầu · 0:00–0:10

Dạ, em xin trình bày đề tài Bảo vệ tính riêng tư về quỹ đạo cho người dùng dịch vụ dựa trên vị trí.

## 2. Bối cảnh và phạm vi bài toán · 0:10–0:28

> Chỉ tuyến đường, các trạm sạc rồi ba lần hỏi.

**[Bấm 1]** Khi có sẵn bản đồ, xe có thể tự tìm đường. **[Bấm 2]** Nhưng trạm sạc nào thuận đường và còn chỗ? **[Bấm 3]** Để cập nhật câu trả lời khi xe di chuyển, ứng dụng có thể phải hỏi máy chủ nhiều lần.

## 3. Tại sao cần bảo vệ tính riêng tư về quỹ đạo? · 0:28–0:53

> Để hình ngã rẽ hiện trước khi nói đến thói quen đi lại.

**[Bấm 1]** Một lần xuất hiện gần bệnh viện chưa nói lên điều gì. **[Bấm 2]** Nhưng ghép nhiều lần hỏi, nhà cung cấp có thể dựng lại đường đi và nhận ra những nơi người dùng thường ghé.

**[Bấm 3]** Trong nghiên cứu của nhóm de Montjoye, chỉ bốn quan sát không gian và thời gian đã phân biệt được khoảng 95% dấu vết trong tập dữ liệu.

## 4. Vấn đề nghiên cứu và đóng góp của luận văn · 0:53–1:30

> Nêu hai vấn đề rồi nối mỗi vấn đề với một đóng góp.

**[Bấm 1]** Em gặp hai vấn đề. Các nghiên cứu công bố dữ liệu khác nhau và dùng thước đo khác nhau nên khó so sánh.

**[Bấm 2]** Mặt khác, dù từng vị trí đã được làm nhiễu, cả chuỗi vẫn có thể tiết lộ đường đi.

**[Bấm 3]** Vì vậy, em xây dựng một khung đánh giá chung với bốn mục tiêu và mười kịch bản. **[Bấm 4]** Em cũng đề xuất GeoI-BQ dựa trên Geo-Indistinguishability để giới hạn mức tiết lộ cả phiên và đánh giá chất lượng dịch vụ cùng chi phí truy vấn.

## 5. Ba cách bảo vệ truy vấn vị trí liên tục · 1:30–2:00

> Đi theo các gói gửi từ trái sang phải. Máy chủ không nhận nhãn thật hay giả.

Cùng một chuyến đi, máy chủ thấy những gì? **[Bấm 1]** TransProtect gửi một tọa độ thay thế, có xét lịch sử và mạng đường.

**[Bấm 2]** Semantic Correlation gửi vị trí thật cùng các điểm giả, có xét thời gian và ý nghĩa của địa điểm.

**[Bấm 3]** Fake-query Insertion còn chèn gói hoàn toàn giả giữa những lần hỏi thật. Người quan sát phải tìm cả gói thật lẫn điểm thật trong gói.

## 6. Khoảng trống nghiên cứu · 2:00–2:30

> Đối chiếu hai hình trước khi chuyển sang Geo-I.

**[Bấm 1]** Ở hình A, ta có thể đo tỷ lệ chọn đúng điểm thật. **[Bấm 2]** Ở hình B, GPS có thể nằm ngoài cả năm điểm. Dù vậy, cả hai đều đo được sai số định vị.

**[Bấm 3]** Sai số ấy lại chưa cho biết người dùng có tìm được địa điểm cần tìm không.

**[Bấm 4]** Còn về riêng tư, làm sao mở rộng bảo đảm của Geo-I từ một vị trí sang cả chuỗi?

## 7. Mô hình bài toán và bên quan sát · 2:30–2:56

> Đi từ X đến O rồi chỉ phần máy chủ có thể quan sát.

**[Bấm 1]** Em gọi X là quỹ đạo thật. Người dùng còn có nhu cầu riêng, chẳng hạn tìm trạm sạc.

**[Bấm 2]** O là lịch sử máy chủ thấy, gồm tọa độ, thời điểm, yêu cầu, phản hồi và cả những lần gửi lại.

**[Bấm 3]** Máy chủ biết thuật toán và bản đồ nhưng không đọc được trạng thái riêng trên thiết bị.

## 8. Bốn mục tiêu bảo vệ và mười kịch bản suy luận · 2:56–3:30

> Chỉ bốn nhóm, hai cặp kịch bản rồi năm tác vụ màu xanh.

**[Bấm 1]** Với mỗi mục tiêu, em xác định người quan sát muốn suy ra điều gì và được xem những dữ liệu nào.

**[Bấm 2]** Cùng định vị xe, S1 chỉ xem một gói còn S3 xem cả chuyến.

**[Bấm 3]** S6 dự đoán đích khi xe đang chạy. S10 xác định điểm cuối khi chuyến đi đã kết thúc.

**[Bấm 4]** Em tập trung vào năm kịch bản màu xanh vì có thể đối chiếu trực tiếp với quỹ đạo thật. Riêng S2, em dùng vị trí trung bình trong phút cuối để đại diện cho nơi dừng.

## 9. Khung đánh giá chung · 3:30–4:00

> Đặt câu hỏi cuối rồi chuyển sang GeoI-BQ.

**[Bấm 1]** Em đo sai số trung bình và tỷ lệ định vị trúng trong một trăm mét.

**[Bấm 2]** Recall cho biết tìm lại được bao nhiêu trong năm địa điểm tốt nhất. **[Bấm 3]** Chi phí tính theo số gói, tọa độ và dung lượng.

**[Bấm 4]** Em cố định hành trình, nhu cầu và thời gian quan sát. **[Bấm 5]** Nếu dự đoán sai, làm sao biết do bảo vệ tốt hay do thiếu thông tin?

## 10. Ý tưởng và kiến trúc tổng thể của GeoI-BQ · 4:00–4:52

> Hai lần bấm đầu minh họa trạm sạc. Từ lần thứ ba, đi theo nhánh trên từ trái sang phải, rồi theo phản hồi trở về thiết bị.

**[Bấm 1]** Trở lại ví dụ trạm sạc. Nếu chỉ hỏi từ một điểm đã làm nhiễu, trạm gần điểm ấy chưa chắc đã gần xe. Em cho thiết bị hỏi từ nhiều nơi để thu được một danh sách rộng hơn.

**[Bấm 2]** Khi đã có danh sách, máy dùng vị trí thật để xếp lại. Như vậy, nơi gửi truy vấn và nơi dùng để chọn kết quả có thể khác nhau.

**[Bấm 3]** Ở nhánh trên, GPS qua cơ chế bảo vệ tạo ra mốc Z màu cam. **[Bấm 4]** Từ lịch sử các mốc, máy ước lượng vị trí rồi chọn các điểm Q màu xanh lá.

**[Bấm 5]** Máy chủ chỉ nhận Q và trả về danh sách địa điểm. **[Bấm 6]** Ở nhánh dưới, GPS và nhu cầu thật được dùng để xếp hạng ngay trên thiết bị.

## 11. Từ GPS đến phân phối vị trí trên mạng đường · 4:52–5:38

> Chỉ kích thước chấm cam rồi đến phép thử giữ mốc. Ở hàng dưới, đọc công thức dự đoán trước và công thức cập nhật sau.

**[Bấm 1]** Sau khi kiểm tra lịch và ngân sách, lần đầu thiết bị dùng REM lấy mẫu mốc Z trên mạng đường. Chấm cam càng lớn, xác suất chọn càng cao.

**[Bấm 2]** Nếu cứ cách mốc cũ hơn hai trăm mét là đổi, quyết định ấy cũng tiết lộ vị trí. Máy cộng nhiễu Laplace vào khoảng cách trước khi so với ngưỡng. Kiểm tra và tạo mốc đều tốn ngân sách.

**[Bấm 3]** Vì nhiều vị trí có thể sinh cùng một Z, máy duy trì phân phối xác suất trên các vùng, gọi là belief. Mô hình chuyển động dự đoán nơi xe có thể tới.

**[Bấm 4]** Bộ lọc Bayes cập nhật cả khi giữ mốc.

## 12. Chọn một đoạn Q cho ba lần gửi · 5:38–6:16

> Chỉ ba khung trên cùng rồi đến tập ứng viên. So sánh điểm A và B trước khi hiện hai xác suất cuối.

**[Bấm 1]** Một đoạn gồm ba khung, mỗi khung năm tọa độ, gửi cách nhau hai mươi giây.

**[Bấm 2]** Bản đồ và lịch sử công khai xác định các đoạn khả thi. **[Bấm 3]** Máy chấm điểm từng đoạn theo khả năng tìm lại địa điểm ở mỗi vùng, có trọng số theo belief.

Nếu luôn chọn đoạn tốt nhất, máy chủ có thể loại ngay một số giả thuyết. **[Bấm 4]** Vì vậy em chỉ điều chỉnh xác suất. Trong ví dụ, đoạn A tăng lên 55%, đoạn B vẫn còn 45%.

## 13. Truy hồi và xếp hạng địa điểm trên thiết bị · 6:16–6:36

> Theo mũi tên từ máy chủ về bộ nhớ. Chỉ vào GPS và nhu cầu khi bắt đầu nói về xếp hạng.

**[Bấm 1]** Mỗi điểm Q hỏi sáu loại địa điểm. **[Bấm 2]** Máy lập kế hoạch với cả danh mục, nhưng chỉ trả lời từ các kết quả đã nhận, còn hiệu lực và đã loại trùng.

**[Bấm 3]** Máy dùng GPS và nhu cầu thật để lọc, xếp hạng tại chỗ.

## 14. Ba phút đầu của chuyến đi trong Bảng 3.1 · 6:36–7:00

> Bản đồ trái là Q đã gửi. Bên phải là GPS và Z. Mỗi lần bấm, chỉ các cột vừa hiện dưới bản đồ.

**[Bấm 1]** Đầu chuyến, máy tạo Z và chọn đoạn đầu. **[Bấm 2]** Ở giây hai mươi và bốn mươi, máy gửi tiếp hai khung đã chọn.

**[Bấm 3]** Ở giây sáu mươi và một trăm hai mươi, máy đổi mốc. **[Bấm 4]** Đến giây một trăm tám mươi, máy giữ Z cũ nhưng chọn đoạn thứ tư. Cập nhật mốc, chọn đoạn và gửi khung là ba thao tác riêng.

## 15. REM bảo toàn Geo-I trên mạng đường · 7:00–7:55

> Dành khoảng 15 giây cho hai nhánh. Dùng hai màu trong công thức để chỉ từng thừa số.

**[Bấm 1]** Em xét hai quỹ đạo giả thuyết trong cùng bối cảnh công khai. Xác suất quan sát được cùng một chuỗi truy vấn có thể chênh lệch bao nhiêu lần giữa hai quỹ đạo? Em trả lời từ hai phía, thông tin đi vào từ GPS và các đoạn Q gửi ra ngoài.

**[Bấm 2]** Trước hết, với hai vị trí thật, Geo-I giới hạn tỷ số xác suất sinh cùng một đầu ra theo khoảng cách giữa hai vị trí. REM lấy mẫu trên cùng tập trạng thái đường.

**[Bấm 3]** Khi chia hai xác suất, em tách được tỷ số trọng số và tỷ số tổng chuẩn hóa theo chiều ngược lại. Bất đẳng thức tam giác chặn mỗi phần bằng cùng một thừa số. Đó là lý do có hệ số một phần hai. Nhân lại, ta thu được đúng cận Geo-I.

## 16. Từ phép thử giữ mốc đến ngân sách cả phiên · 7:55–8:43

> Chỉ cột chi phí khi nói “một đơn vị”. Phân biệt đơn vị ngân sách với số lần đọc GPS.

**[Bấm 1]** Ngay cả quyết định giữ hay đổi mốc cũng dùng GPS thật. Với cùng mốc cũ, khoảng cách tới mốc thay đổi nhiều nhất bằng khoảng cách giữa hai vị trí đầu vào.

**[Bấm 2]** Vì vậy, cộng nhiễu Laplace với tham số tỷ lệ bằng một chia cho u cho ta cùng cận Geo-I. So với ngưỡng chỉ là hậu xử lý. Phép thử tốn một đơn vị. Tạo mốc mới tốn thêm một đơn vị.

**[Bấm 3]** Trước khi đọc GPS, máy kiểm tra xem có đủ cho trường hợp tốn nhất không. Nhân các xác suất có điều kiện rồi lấy log, em thu được cận bằng ngân sách phiên nhân với độ lệch lớn nhất giữa hai quỹ đạo tại cùng thời điểm.

## 17. Belief ảnh hưởng thế nào đến xác suất chọn đoạn Q? · 8:43–9:38

> Chỉ vào trọng số nền ở tử và mẫu. Ký hiệu epsilon ở đây là ngân sách của một lần chọn.

Bây giờ em xét trực tiếp một đoạn Q. **[Bấm 1]** Với cùng lịch sử, hai belief khác nhau phải dùng cùng tập đoạn và cùng phân phối nền. Nếu một đoạn chỉ có thể xuất hiện ở một phía, quan sát đoạn đó sẽ loại ngay giả thuyết còn lại.

**[Bấm 2]** Khi điều chỉnh xác suất, em trừ đi điểm trung bình có trọng số. Vì vậy các phần điều chỉnh cộng lại bằng không. Tổng xác suất vẫn bằng một. Điểm số nằm từ không đến một nên xác suất mỗi đoạn vẫn dương và nằm giữa hai cận này.

**[Bấm 3]** Chia cận trên cho cận dưới, trọng số nền triệt tiêu. Với cách chọn alpha của luận văn, tỷ số không vượt quá một cộng epsilon. Cận này vẫn đúng ngay cả khi belief chỉ là xấp xỉ.

## 18. Hợp thành qua nhiều đoạn khi chưa biết thời lượng · 9:38–10:26

> Lướt qua hai hàng đầu của bảng. Phép tính tích vô hạn nằm ở trang dự phòng 40.

**[Bấm 1]** Ở lần chọn tiếp theo, xác suất có thể phụ thuộc các đoạn đã chọn trước đó. Em so sánh hai quỹ đạo trên cùng lịch sử rồi nhân các tỷ số có điều kiện. Như vậy không cần giả sử các đoạn độc lập.

**[Bấm 2]** Vì chưa biết chuyến đi kéo dài bao lâu, em chia ngân sách theo lịch giảm dần. Khi viết mỗi phần thành hiệu hai phân số liên tiếp, các số hạng ở giữa triệt tiêu. Tổng luôn nằm trong ngân sách.

**[Bấm 3]** Với ngân sách Q bằng một, chặn trực tiếp tích cho kết quả dưới 2,437372 với mọi độ dài phiên. Đổi lại, càng về sau, belief càng ít ảnh hưởng đến quyết định chọn đoạn.

## 19. Hai cận cho cùng một chuỗi quan sát · 10:26–11:18

> Đi từ trái sang phải rồi chỉ vào công thức đóng khung. Dừng một nhịp ở phép lấy giá trị nhỏ hơn.

**[Bấm 1]** Ở nhánh thứ nhất, sau khi có lịch sử đã bảo vệ, thiết bị chỉ cần lịch sử này và thông tin công khai để tính belief rồi chọn Q. Với cùng lịch sử đó, quy luật sinh truy vấn giống nhau dù người dùng đi tuyến nào. Vì vậy cận theo khoảng cách được giữ qua hậu xử lý.

**[Bấm 2]** Nhánh thứ hai cho một cận trực tiếp từ xác suất chọn các đoạn Q.

**[Bấm 3]** Hai cận cùng áp dụng cho xác suất quan sát chính chuỗi truy vấn này. Khi cả hai nhóm giả thiết đều đúng, em lấy cận nhỏ hơn. Đây là kết quả chính về riêng tư trong một phiên. Khi hai quỹ đạo rất gần nhau, cận theo khoảng cách có ích. Khi chúng ở xa nhau, cận Q vẫn giới hạn mức phân biệt.

## 20. Từ xác suất ban đầu đến xác suất sau quan sát · 11:18–12:00

> Chỉ mốc 50% rồi hai đầu của khoảng. Không đọc 70,91% thành tỷ lệ đoán đúng vị trí.

**[Bấm 1]** Trở lại hai tuyến ở phần đầu, theo Bayes, tỷ lệ cược sau quan sát bằng tỷ lệ cược ban đầu nhân với tỷ số khả năng quan sát được chuỗi truy vấn.

**[Bấm 2]** Giả sử ban đầu chỉ có hai tuyến và mỗi tuyến có xác suất năm mươi phần trăm. Với ngân sách Q bằng một, sau khi xem cả chuỗi, xác suất của mỗi tuyến không vượt quá khoảng 70,91%.

**[Bấm 3]** Cơ chế giới hạn phần bằng chứng mà truy vấn bổ sung. Nếu nhà cung cấp đã biết khá chắc tuyến đi từ trước, xác suất sau quan sát vẫn có thể cao hơn con số này.

## 21. Điểm lập kế hoạch tăng thì Recall có tăng không? · 12:00–12:43

> Đọc hai dòng kết quả theo hai trường hợp của cùng một công thức.

Vậy điều chỉnh theo belief có giúp tìm đúng địa điểm hơn không? **[Bấm 1]** Em so hai cách chọn đoạn ở cùng trạng thái. Trừ hai kỳ vọng, ta được alpha nhân với hiệp phương sai giữa điểm lập kế hoạch và đại lượng cần đánh giá.

**[Bấm 2]** Với chính điểm lập kế hoạch, hiệp phương sai trở thành phương sai. Vì vậy điểm kỳ vọng không giảm.

**[Bấm 3]** Với chất lượng thật, dấu của hiệp phương sai mới quyết định kết quả. Nếu các đoạn điểm cao lại bỏ sót địa điểm cần tìm, Recall có thể giảm. Em sẽ quay lại điều này ở phần thực nghiệm.

## 22. Khi nào độ phủ của bộ nhớ bằng Recall@5? · 12:43–13:15

> Chỉ ba hàng từ trên xuống. Năm là độ sâu đánh giá, ứng dụng vẫn trả toàn bộ danh sách.

**[Bấm 1]** Đây là năm nhà thuốc tốt nhất nếu biết toàn bộ danh mục. Thiết bị chỉ nhận được một phần danh mục.

**[Bấm 2]** Trong năm nhà thuốc chuẩn, máy có B, C và E. Với cùng quy tắc xếp hạng, không nhà thuốc nào ngoài nhóm chuẩn có thể đẩy ba địa điểm này ra khỏi năm kết quả đầu.

**[Bấm 3]** Recall do đó bằng ba phần năm. Giữ nguyên GPS và nhu cầu, thêm địa điểm hợp lệ không làm giảm Recall.

## 23. Mức chênh lệch chất lượng kỳ vọng trong cả phiên · 13:15–14:00

> Nếu chậm giờ, bấm qua bước biến đổi và nói thẳng kết quả. Giữ 5 giây cuối để chuyển sang thực nghiệm.

Đoạn được chọn ở đầu phiên còn ảnh hưởng tới bộ nhớ ở các bước sau. **[Bấm 1]** Vì vậy em so sánh cả phiên với phương án nền dùng cùng quy tắc nhưng không điều chỉnh theo belief.

**[Bấm 2]** Từ điểm số bị chặn, em giới hạn độ lệch ở từng lần chọn, rồi dùng kỳ vọng có điều kiện để chặn khoảng cách biến phân của hai lịch sử.

**[Bấm 3]** Với ngân sách Q bằng một, chênh lệch chất lượng kỳ vọng theo cả hai chiều dưới 5,53 điểm phần trăm. Muốn biết chất lượng tại GPS thật còn phải đo sai số ước lượng. Sau đây em trình bày kết quả thực nghiệm.

## 24. Sáu phương pháp được so sánh như thế nào? · 14:00–14:45

> Đối chiếu trên cùng chuyến. Phân biệt 384 chuyến trong bộ dữ liệu với 120 lượt kiểm tra của mỗi phương pháp.

**[Bấm 1]** Em mô phỏng 384 chuyến bằng SUMO trên mạng đường Bắc Kinh, với 418 địa điểm thuộc sáu loại.

**[Bấm 2]** Để tránh học thuộc tuyến, em chia theo nhóm trước khi huấn luyện. Hai mươi nhóm để học, tám nhóm chọn bộ suy luận và hai mươi nhóm để kiểm tra.

**[Bấm 3]** Em so GeoI-BQ với GPS thật, REM-Z và ba bản điều chỉnh trên cùng sáu trăm giây. Mỗi nhóm kiểm tra có hai chuyến, mỗi chuyến chạy ba lần, tổng cộng một trăm hai mươi lượt. Khi tính khoảng tin cậy, em lấy mẫu lại theo nhóm tuyến.

## 25. Xem cả chuyến giúp định vị chính xác hơn bao nhiêu? · 14:45–15:45

> Chỉ S2 trước, rồi mới hiện hai đầu chuyến. Bảng đủ sáu phương pháp ở trang 33. Không quy chênh lệch S1 và S2 riêng cho lịch sử vì điểm cần đoán cũng thay đổi.

**[Bấm 1]** S1 xem một gói, S3 xem cả chuyến.

**[Bấm 2]** Với Fake-query, sai số trung bình hơn một cây số nhưng vẫn trúng 53%. Xem cả chuyến, tỷ lệ trúng lên gần 99%, sai số còn mười ba mét.

**[Bấm 3]** Với GeoI-BQ, cả hai tỷ lệ đều khoảng 0,19%, sai số khoảng 2,1 cây số.

**[Bấm 4]** Nơi dừng có thể là nhà riêng. S2 chỉ xem truy vấn trong phút cuối để đoán vị trí trung bình của bốn mốc GPS. REM-Z đạt 37,5%.

**[Bấm 5]** S9 và S10 dùng cả chuyến để đoán điểm đầu và cuối. REM-Z đạt 5,83% và 35%. Với GeoI-BQ, các bộ suy luận đã thử không trúng lần nào ở cả ba kịch bản.

## 26. Đoán đúng gần 50\% có đủ để kết luận về tính riêng tư? · 15:45–16:25

> Giữ đối chiếu S5 với S6 ngay cả khi thiếu giờ. Chỉ hai cột GPS thật trước khi nhắc tới GeoI-BQ.

**[Bấm 1]** Khi liên kết hai chuyến cùng nhóm tuyến, độ chính xác cân bằng với GeoI-BQ là 47,5%. Dữ liệu chưa cho phép kết luận về danh tính người hay xe.

**[Bấm 2]** Vậy đoán đúng gần một nửa có nghĩa là bảo vệ tốt không? Trước ngã rẽ, ngay cả GPS thật cũng chỉ giúp đoán đúng một nửa số lần. Ta chưa tách được tác dụng của cơ chế.

**[Bấm 3]** Sau tín hiệu rẽ, GPS thật cho phép chọn đúng đích trong mọi lượt, còn GeoI-BQ chỉ khoảng 51%. Lúc này sự khác biệt mới rõ.

## 27. Đổi nhu cầu hoặc thêm một kênh quan sát thì sao? · 16:25–16:55

> Khi nói đến GPS thật, chỉ cột cuối. Trường hợp mô phỏng trùng vị trí là điều kiện quan trọng.

**[Bấm 1]** Đổi nhu cầu trên máy không làm đổi bản tin ở cả sáu phương pháp vì cùng dùng một giao diện.

**[Bấm 2]** Nhưng khi ghép thêm chuỗi đã bảo vệ của người đi cùng, tỷ lệ định vị trúng của bản Fake-query tăng từ khoảng 17 lên 68%.

**[Bấm 3]** Khi hai người trùng vị trí, GPS thật của người kia cho biết ngay vị trí cần tìm. Cận cho một chuỗi không bao phủ kênh này.

## 28. Tìm lại được bao nhiêu địa điểm và với chi phí nào? · 16:55–17:30

> Bảng chi phí ở trang 55, khoảng tin cậy của chênh lệch ở trang 56.

**[Bấm 1]** Với tỷ lệ định vị trúng thấp như vậy, người dùng còn tìm được địa điểm mình cần không? Em xét nơi gần nhất, đến nhanh nhất, trong bán kính và ít vòng đường nhất.

**[Bấm 2]** Trung bình cả phiên, GeoI-BQ tìm lại khoảng 99,6% các địa điểm trong năm kết quả chuẩn, thấp hơn ba bản điều chỉnh khoảng 0,4 điểm phần trăm.

**[Bấm 3]** Cái giá nằm ở số tọa độ. Cùng gửi ba mươi mốt gói, GeoI-BQ dùng một trăm năm mươi lăm tọa độ, gấp năm lần REM-Z.

## 29. Thành phần nào giúp tìm lại đúng địa điểm? · 17:30–18:30

> Đừng bỏ so sánh với phương án nền. Chỉ dấu của hiệp phương sai rồi chuyển sang hai thanh độ phủ.

Điều gì giúp tìm lại được nhiều địa điểm như vậy?

**[Bấm 1]** Giữ nguyên truy vấn và phản hồi, chỉ chuyển từ gói hiện tại sang tích lũy cả phiên đã giúp Recall tăng gần ba điểm phần trăm.

**[Bấm 2]** Tăng số địa điểm trả về mỗi loại, mỗi tọa độ từ ba mươi lên sáu mươi giúp tăng hơn năm điểm.

**[Bấm 3]** Nhưng khi tắt điều chỉnh theo belief, phương án nền lại nhỉnh hơn khoảng 0,12 điểm phần trăm.

**[Bấm 4]** Điều này có mâu thuẫn với định lý không? Ở cùng một bước, điểm lập kế hoạch tăng chưa chắc giúp tìm đúng địa điểm. Điều đó còn phụ thuộc hiệp phương sai. Chênh lệch cả phiên không cho biết dấu ở từng bước.

**[Bấm 5]** Ngay gói đầu đã lấy được gần 91% danh mục. Cuối phiên là gần 99,5%. Trong điều kiện đó, lợi ích riêng của belief vẫn chưa rõ.

## 30. Những điều cần kiểm chứng thêm · 18:30–19:05

> Chỉ phép tính 21 trên 23. Đây là mức tối đa có thể dùng trong thí nghiệm.

**[Bấm 1]** Trước hết, em muốn thử danh mục lớn hơn, thay đổi theo thời gian và máy chỉ biết trước một phần.

**[Bấm 2]** Trong sáu trăm giây, dù luôn đổi mốc, máy chỉ dùng tối đa hai mươi mốt trên hai mươi ba đơn vị. Muốn đo chất lượng sau khi hết ngân sách phải thử chuyến dài hơn.

**[Bấm 3]** Cuối cùng, em muốn kiểm tra trên dữ liệu thật ở địa bàn khác, với người quan sát có thêm thông tin, đồng thời đo cả độ trễ và năng lượng trên thiết bị.

## 31. Bảo vệ quỹ đạo khi tìm địa điểm liên tục · 19:05–19:30

> Dừng ở trang 31 khi nhận câu hỏi. Chỉ chuyển sang phần dự phòng khi cần.

**[Bấm 1]** Tóm lại, em xây dựng khung đánh giá với bốn mục tiêu và mười kịch bản, đồng thời đề xuất GeoI-BQ với cận riêng tư cho cả phiên.

**[Bấm 2]** Trong mô phỏng, phương pháp hạn chế khả năng định vị và duy trì chất lượng tìm kiếm với chi phí truy vấn cao hơn. Em xin cảm ơn quý thầy cô.

## Khi tập có nguy cơ quá giờ

- Nếu đến trang 23 sau 13:15, nêu cận 5,53 điểm phần trăm rồi chuyển sang thực nghiệm ở 14:00.
- Giữ so sánh trước và sau khi rẽ ở trang 26. Trang 29 ưu tiên kết quả của belief và độ phủ danh mục.
- Bắt đầu kết luận ở 19:05. Giữ trang 31 khi nhận câu hỏi. Trang 32–56 chỉ dùng cho phản biện.

## Khi hội đồng hỏi · Ngoài 20 phút

| Trang dự phòng | Câu hỏi có thể gặp | Cách trả lời ngắn |
|---|---|---|
| 32 | Tại sao lấy giá trị nhỏ hơn của hai cận? 0,23 có bắt buộc không? | Hai cận đều giới hạn tỷ số xác suất của cùng chuỗi quan sát dưới cùng hai quỹ đạo. Cận chặt hơn vẫn đúng khi cả hai nhóm giả thiết đều thỏa. 0,23 trên mét là kết quả của 23 đơn vị, mỗi đơn vị 0,01 trên mét, trong cấu hình tham chiếu. Bộ đếm phải theo suốt phiên. Nếu giờ kết thúc tự tiết lộ tuyến hoặc hai phiên được liên kết, cần xét lại bối cảnh và phép hợp thành. |
| 33 | Có thể kết luận người quan sát không bao giờ đoán trúng điểm cuối không? | Với cách suy luận chọn trước, ở S10 có 0 lần trúng trong 120 lượt của 20 nhóm tuyến. Con số ấy mô tả mẫu đã chấm. Một bên có thông tin khác hoặc dữ liệu ở địa bàn khác có thể đạt tỷ lệ cao hơn. **Vì sao tách S2 khỏi S10?** S2 lấy trung bình GPS ở giây 540, 560, 580 và 600, chỉ xem các truy vấn trong phút cuối. S10 dùng toàn bộ chuyến để đoán GPS ở giây 600. Nếu xe đã đứng yên, hai đáp án có thể trùng nhau. Với REM-Z, Hit100 tăng từ 18,522% ở S1 lên 37,5% ở S2, nhưng cả mục tiêu lẫn cửa sổ quan sát đều thay đổi. Muốn tách vai trò của lịch sử, hãy đối chiếu S1 và S3. |
| 34 | S5 và S6 đều đo tương lai, sao kết luận khác nhau? | Ở S5, ngay cả khi thấy GPS thật, độ chính xác chọn nhánh cũng chỉ ở mức 50% trong phép thử hai nhánh. Ở S6 sau rẽ, GPS thật phân biệt được hai đích với 100%, còn GeoI-BQ đạt 50,83%. Với S8, nếu người đi cùng công bố GPS và đang ở sát người dùng thì có thêm một kênh định vị ngoài dữ liệu Q. |
| 35 | Nếu chỉ dùng thông tin công khai đã đạt Recall cao hơn, vì sao cần belief? | Belief cho phép điều chỉnh việc truy hồi theo vùng có khả năng chứa người dùng trong ngân sách cho phép. Định lý cho biết mức cải thiện của điểm dùng để chọn đoạn. Trên danh mục tĩnh này, bản công khai đạt 99,711% so với 99,595% của bản có belief. Thí nghiệm chưa chứng tỏ lợi ích tăng thêm về Recall của việc điều chỉnh đó. |
| 36 | Tại sao vài thước đo của bài gốc ghi N/A? | Mỗi phép đo đòi hỏi đúng đầu ra và đầu vào. Thước đo chênh lệch chi phí đường đi ở công thức 13 cho 47,44 m với TransProtect điều chỉnh và 688,65 m với REM-Z trên các trường hợp đủ điều kiện. GeoI-BQ gửi một tập tọa độ, nên không có một tọa độ báo cáo duy nhất để thay trực tiếp vào cùng công thức. |

**Nghiên cứu ở trang chiếu 3.** [12] de Montjoye và cộng sự (2013), [Unique in the Crowd: The privacy bounds of human mobility](https://doi.org/10.1038/srep01376). Nhóm tác giả khảo sát 15 tháng dữ liệu di động, ghi thời gian theo giờ và vị trí theo trạm phát sóng. 95% là tỷ lệ dấu vết có thể phân biệt duy nhất trong tập dữ liệu. Để gắn một dấu vết với danh tính thật cần thêm thông tin bên ngoài.

**Nguồn để ôn.** Khung bốn mục tiêu và mười kịch bản ở Chương 1, đầu ra của từng công trình ở Chương 2. Công thức và điều kiện của các cận ở Chương 3, đặc biệt trang in 22–32. Hình bản đồ ở trang chiếu 14 dùng đúng chuyến ở Bảng 3.1, mục 3.4.8. Kết quả chính ở Chương 4, trang in 39–41. Thí nghiệm so với cách chọn đoạn hoàn toàn công khai ở trang in 49.

## Điểm mới của GeoI-BQ · Trang chiếu dự phòng 37

### EV Querying đã kết hợp Geo-I với điểm giả và xử lý cục bộ. Luận văn đóng góp thêm điều gì?

Đúng là Atmaca và cộng sự đã kết hợp ba ý đó khi tìm trạm sạc. Trong luận văn, em xét trường hợp thiết bị liên tục chọn nơi hỏi dịch vụ dựa trên những gì nó đã biết về hành trình. Khi đó, ngay cả cách chọn truy vấn cũng có thể tiết lộ thông tin. Vì vậy, em cần giải thích cả cách chọn lẫn mức tiết lộ sau nhiều lần chọn.

**Cách chọn.** Với cùng lịch sử công khai, thiết bị giữ cùng tập đoạn khả thi. Belief chỉ thay đổi xác suất chọn từng đoạn. Thiết bị lấy điểm chuẩn hóa của mỗi đoạn trừ đi điểm trung bình theo phân phối nền công khai. Ngân sách từng lần chọn giới hạn mức điều chỉnh xác suất theo hiệu này.

**Điều chứng minh được.** Một cận đi từ các lần dùng GPS, cận kia đi từ các lần chọn đoạn. Nếu cả hai cùng áp dụng cho một chuỗi quan sát, ta lấy cận chặt hơn. Với dịch vụ, luận văn nêu điều kiện để chuyển từ điểm dùng khi lập kế hoạch sang chất lượng danh sách địa điểm thực nhận. Điểm lập kế hoạch tăng chưa đủ để kết luận Recall tăng.

**Cách đối chiếu.** Các phương pháp có thể gửi số gói và số điểm khác nhau. Em cố định hành trình, thời gian quan sát và mục tiêu suy luận. Sau đó em đo sai số định vị, kiểm tra danh sách POI trả về và tính cả chi phí của các gói chèn thêm.

### Các công trình cần phân biệt khi phản biện

EV Querying (2024) [4] là tiền lệ về truy vấn trạm sạc. CPCROK (2025) [5] xét khả năng liên kết các lần phát tín hiệu của cùng một xe. DP-FETC (2025) [6] phát hành quỹ đạo tổng hợp sau chuyến đi.

PTPPM [7] xét mạng đường, tương quan và ngân sách riêng tư. Bản tiền công bố ra năm 2025, bản tạp chí năm 2026. SoK (2024) [8] phân biệt bảo vệ một điểm, một quỹ đạo và một người dùng. Geo-I của Andrés và cộng sự (2013) [9] là nền tảng cho bất đẳng thức ở trang chiếu 6.

**Đối chiếu luận văn.** Chương 2, mục 2.1 về Geo-I, mục 2.2–2.5 và Bảng 2.1 về các công trình. Trang chiếu 5 mô tả cơ chế gốc [1]–[3]. Trang chiếu 24 dùng các bản điều chỉnh có dấu sao. TransProtect dùng Markov, Semantic Correlation dùng dữ liệu POI công khai và chuyển động học từ tập huấn luyện, còn Fake-query Insertion dùng mạng đường và lịch sử.

## Phản biện về phần toán · Trang chiếu 38–47

### 38. Vì sao đôi lúc dùng cận theo từng thời điểm?

Mỗi lần cập nhật sau mốc đầu chỉ tốn tối đa hai đơn vị. Nếu hai tuyến chỉ cách xa ở một mốc, tính tất cả các đơn vị theo độ lệch tại mốc đó sẽ quá lỏng. Ta giữ mốc đầu rồi cộng các độ lệch lớn nhất có thể được tính phí.

### 39. Tại sao lấy mẫu số nguyên vẫn đúng?

Chia trọng số nguyên của từng đoạn cho tổng cho đúng phân phối sau lượng tử hóa. Mỗi số nguyên được rút đều nên xác suất rơi vào khoảng của đoạn bằng đúng phần độ dài khoảng ấy. Cần nguồn bit đều và mới.

### 40. Con số 2,437372 lấy từ đâu?

Giữ nguyên tích 11 thừa số đầu, rồi chặn phần đuôi bằng 12 chia 11. Tích hai phần nhỏ hơn 2,437372. Đây là cận trên. Tương tự, mốc 3,874 m dùng cận trên này và ngân sách 0,23 trên mét của cấu hình tham chiếu.

### 41. Vì sao không dùng 70,91% để dự đoán Hit100?

Để đo Hit100, câu hỏi đúng là trước khi xem truy vấn, một hình tròn bán kính một trăm mét chứa được bao nhiêu xác suất vị trí. Khi cận tỷ số đúng cho mọi cặp tuyến, ta áp dụng Bayes cho từng hình tròn và chặn bằng mức tập trung lớn nhất. Tiên nghiệm ấy chưa biết ngoài thực địa.

### 42. Nếu quan sát nhiều chuyến hoặc người đi cùng thì sao?

Chỉ nhân các cận khi từng kênh vẫn thỏa cận sau khi biết lịch sử chung, với điều kiện về nguồn ngẫu nhiên. GPS thật của người đi cùng có thể tiết lộ vị trí qua kênh riêng.

### 43. Khi không dùng belief, truy vấn có độc lập với GPS không?

Có, nếu điểm số là đường duy nhất để dữ liệu riêng ảnh hưởng đến gói gửi. Khi ngân sách Q bằng không, mọi đoạn được chọn theo phân phối nền chung. Quy nạp theo lịch sử cho cùng phân phối truy vấn. Bản nền mạnh hơn về riêng tư và có Recall nhỉnh hơn trên danh mục đã thử.

### 44. Phải kiểm tra gì để kết luận điều chỉnh theo belief có ích?

Cần biết sai số giữa điểm đại diện và chất lượng thật. Khi mức điều chỉnh dương, nếu hiệp phương sai giữa điểm lập kế hoạch và điểm đại diện lớn hơn phần phạt do sai số, chất lượng kỳ vọng tại lần chọn này tăng. Độ chính xác số học không thay thế được phép đo sai số dự báo.

### 45. Cận 5,53 điểm phần trăm được kiểm tra thế nào?

Giới hạn phương sai tại từng lần chọn, rồi nhân các cận của mômen bậc hai bằng kỳ vọng có điều kiện. Cauchy–Schwarz chuyển kết quả sang khoảng cách biến phân. Tính 64 thừa số đầu bằng phân số và chặn phần đuôi bằng tích phân.

### 46. Recall 99,595% có phải mức tối thiểu được bảo đảm?

Đó là kết quả quan sát. Để chuyển cận dưới trên miền tham chiếu sang GPS thật, cần trừ sai lệch phân phối và sai số dự báo chất lượng. Cả hai chưa được hiệu chuẩn trên dữ liệu người dùng thực. Phản hồi và thông tin trong bộ nhớ cũng phải đủ, còn hiệu lực.

### 47. Mô phỏng đã chứng nhận bảo đảm trên thiết bị chưa?

Chưa. Định lý dùng các phân phối lý tưởng. Khi triển khai còn phải kiểm tra sai số số học, nguồn ngẫu nhiên, việc khôi phục trạng thái sau gián đoạn và các tín hiệu ngoài tập quan sát đã mô hình hóa.


## Phản biện về thực nghiệm · Trang chiếu 48–56

### 48. Vì sao chia theo nhóm tuyến và chỉ có 120 lượt kiểm tra?

Nếu chia ngẫu nhiên từng chuyến, mô hình có thể gặp lại một hành trình gần giống lúc huấn luyện. Em giữ các chuyến cùng nhóm ở một tập. Tập kiểm tra có 20 nhóm, mỗi nhóm dùng hai chuyến ở hai ngày cuối, mỗi chuyến chạy ba lần. Tổng cộng là 120 lượt trên 40 chuyến. Đây vẫn là bản đồ và tập tuyến từng dùng khi phát triển.

### 49. Các bản điều chỉnh khác bài báo gốc ở đâu?

Với TransProtect, em thay bộ dự đoán gốc bằng Markov. Với Semantic correlation, em dùng thông tin POI công khai và chuyển động thực nghiệm. Với Fake-query insertion, em dựa trên mạng đường và lịch sử mô phỏng để chèn gói giả. Kết quả chỉ áp dụng cho ba bản điều chỉnh này. Em giữ lịch gửi và tính cả gói chèn thêm.

### 50. Nếu bộ suy luận mạnh hơn thì Hit100 có còn thấp?

Ví dụ ở S1, đổi từ trọng tâm sang trung vị theo trục trên cùng dữ liệu thì số lần trúng tăng từ 7 lên 18 trong 3.720 mốc. Em giữ bộ đã chọn trước khi kiểm tra để báo cáo chính và ghi riêng phép thử độ nhạy. Cận lý thuyết giới hạn tỷ số xác suất trong mô hình quan sát đã nêu, không hứa mọi bộ suy luận đều đạt Hit100 dưới 0,2%.

### 51. Khoảng tin cậy có phản ánh 120 mẫu độc lập không?

Không. Hai chuyến cùng nhóm có đường đi tương tự và ba lần chạy lại mỗi chuyến dùng chung quỹ đạo. Nếu coi 120 lượt là độc lập, ta có thể đánh giá thấp độ bất định.

Mỗi lần bootstrap, em rút 20 nhóm có hoàn lại. Nếu một nhóm được chọn hai lần, cả sáu lượt của nhóm ấy được tính hai lần cho cả hai phương án. Em tính hiệu Recall của GeoI-BQ trừ nền công khai trên chính mẫu đó. Sau 10.000 lần, hai phân vị 2,5% và 97,5% của các hiệu cho khoảng tin cậy 95%.

Hiệu quan sát là −0,116 điểm phần trăm. Khoảng từ −0,253 đến −0,006 điểm phần trăm nằm hoàn toàn dưới 0, nên dữ liệu ủng hộ lợi thế nhỏ của phương án nền trên tập này. Đây là khoảng cho chênh lệch ghép cặp. Chưa thể suy rộng sang địa bàn khác hay kết luận belief luôn làm giảm Recall.

### 52. Cùng dự đoán đúng gần một nửa, vì sao S6 có ý nghĩa hơn S5?

Đối chứng GPS thật ở S5 vẫn chỉ chọn đúng nhánh 50%. Tín hiệu rẽ có thể chưa xuất hiện ở lần gửi gần nhất. Ở S6 sau tín hiệu rẽ, GPS thật phân biệt đúng cả hai đích trong mọi lượt, còn GeoI-BQ đạt 50,83%. Kết quả này đáng chú ý trong bài toán hai đích, chưa đủ để suy rộng sang mọi dự báo đích đến.

### 53. Có thể tuyên bố đã bảo vệ danh tính và ý định không?

S4 chỉ kiểm tra hai chuyến có cùng nhóm tuyến. Không có nhãn chủ xe hoặc phương tiện. S7 thay mục đích và loại địa điểm trong khi giữ cố định lịch sử còn lại. Nội dung truyền giống nhau cho thấy yêu cầu thật không đi trực tiếp vào bản tin. Bên quan sát vẫn có thể dùng hướng di chuyển hoặc tài khoản để đoán ý định.

### 54. Đi cùng người khác có làm thay đổi kết quả không?

Có. Khi bổ sung cách kết hợp hai chuỗi đã bảo vệ, Hit100 của bản Fake-query tăng từ 16,67% lên 68,33%. GeoI-BQ vẫn có 0 lần trúng trong phép thử đó. Nếu người đi cùng công bố GPS thật đúng lúc hai người trùng vị trí thì chỉ cần dùng vị trí ấy. Phải kiểm tra từng nguồn quan sát trước khi áp dụng cận nhiều kênh.

### 55. Chi phí cao gấp năm lần có nghĩa là tốn pin gấp năm lần không?

Hệ số năm chỉ so số tọa độ. REM-Z và GeoI-BQ đều gửi 31 gói, lần lượt chứa 31 và 155 tọa độ cả phiên. Kích thước được đo trên JSON của yêu cầu và chỉ mục trả về. Chưa đo đủ siêu dữ liệu, giao thức truyền, độ trễ hay năng lượng. Không thể suy ra tỷ lệ pin từ số tọa độ.

### 56. Có thể coi Recall của GeoI-BQ và REM-Z là tương đương không?

Chênh lệch là −0,105 điểm phần trăm. Khoảng tin cậy 95% từ −0,542 đến 0,275 chứa 0, nên chưa kết luận được khác biệt hay tương đương. Với ba bản điều chỉnh, cả ba khoảng đều âm.

## Bản đầy đủ của phần giới thiệu

Phần này dùng để ôn và lựa chọn cách diễn đạt. Khi bấm giờ, dùng lời trình bày ở trang chiếu 1–4.

### Trang chiếu 1–2 · Bối cảnh và phạm vi bài toán

Dạ, em xin phép trình bày đề tài luận văn của mình là Bảo vệ tính riêng tư về quỹ đạo cho người dùng dịch vụ dựa trên vị trí.

Để đặt vấn đề, em xin bắt đầu từ một ứng dụng khá quen thuộc là Google Maps. Khi sử dụng những ứng dụng như thế này, chúng ta có thể có nhiều nhu cầu khác nhau, chẳng hạn như tìm đường, dẫn đường hay tìm kiếm các địa điểm xung quanh.

Đối với bài toán tìm đường thông thường, về nguyên tắc, chúng ta hoàn toàn có thể tải trước bản đồ và thực hiện việc tìm đường ngay trên thiết bị thông qua GPS.

Tuy nhiên, với những dịch vụ cần thông tin được cập nhật từ phía nhà cung cấp, ví dụ như tìm kiếm các trạm sạc còn khả dụng trong quá trình di chuyển, người dùng vẫn có nhu cầu thường xuyên tương tác với máy chủ.

Đây cũng là phạm vi bài toán mà luận văn tập trung nghiên cứu, cụ thể là truy vấn liên tục các địa điểm quan tâm, hay Continuous Point of Interest Queries.

### Trang chiếu 3 · Động cơ nghiên cứu

Để cung cấp dịch vụ, cách tiếp cận thông thường là người dùng gửi vị trí hiện tại của mình đến nhà cung cấp tại mỗi lần truy vấn.

Một thông tin vị trí riêng lẻ có thể chưa tiết lộ quá nhiều về người dùng. Chẳng hạn, một người xuất hiện gần bệnh viện có thể đến khám bệnh, làm việc hoặc thăm người thân.

Tuy nhiên, khi tích lũy những thông tin này theo thời gian, nhà cung cấp có thể dần tái dựng quỹ đạo di chuyển, từ đó suy luận về nơi ở, nơi làm việc, thói quen sinh hoạt, thậm chí là những thông tin nhạy cảm về sức khỏe của người dùng.

Trên thực tế, một nghiên cứu của de Montjoye và cộng sự trên dữ liệu của 1,5 triệu người cho thấy chỉ với bốn quan sát ngẫu nhiên về vị trí và thời gian, đã có thể phân biệt duy nhất khoảng 95% dấu vết di chuyển trong tập dữ liệu này.

Đó là lý do em quan tâm đến việc bảo vệ tính riêng tư ở cấp độ quỹ đạo.

### Trang chiếu 4 · Hai vấn đề nghiên cứu

Trong quá trình khảo sát các công trình liên quan, em nhận thấy có hai vấn đề chính.

Thứ nhất, mặc dù cùng nghiên cứu về bảo vệ quỹ đạo, các công trình lại có sự khác biệt về mục tiêu bảo vệ, giả thiết về khả năng của bên quan sát, hình thức dữ liệu được công bố cũng như các thước đo được sử dụng. Điều này gây khó khăn trong việc đánh giá và so sánh hiệu quả giữa các phương pháp.

Thứ hai, ngay cả khi từng vị trí đã được bảo vệ, bên quan sát vẫn có thể khai thác sự tương quan về không gian và thời gian giữa các lần truy vấn để suy luận lại đường đi. Trong khi đó, việc tăng mức độ bảo vệ vị trí cũng có thể ảnh hưởng đến chất lượng dịch vụ mà người dùng nhận được.

### Trang chiếu 4 · Hai đóng góp của luận văn

Xuất phát từ hai vấn đề trên, luận văn của em tập trung vào hai đóng góp chính.

Thứ nhất là hệ thống hóa bài toán bảo vệ quỹ đạo và đề xuất một khung đánh giá chung, bao gồm các kịch bản suy luận, mô hình toán học, các thước đo tương ứng và bộ dữ liệu phục vụ thực nghiệm.

Thứ hai là đề xuất phương pháp GeoI-BQ dựa trên nền tảng Geo-Indistinguishability, xây dựng bảo đảm toán học cho toàn bộ chuỗi tương tác trong một phiên di chuyển, đồng thời đánh giá sự đánh đổi giữa tính riêng tư, chất lượng dịch vụ và chi phí truy vấn.

Sau đây, em xin đi vào các công trình nghiên cứu liên quan để làm rõ hơn hai vấn đề vừa nêu.

## Bản đầy đủ của phần 2

Khi tập với đồng hồ, dùng lời trình bày ở trang chiếu 5–6. Dưới đây là lời nói đầy đủ theo dàn ý.

### Các hướng nghiên cứu hiện tại

Trong phạm vi bài toán bảo vệ truy vấn vị trí liên tục, em xin điểm qua một số hướng tiếp cận tiêu biểu.

Đầu tiên là TransProtect, một phương pháp đề xuất thay thế vị trí thật bằng một tọa độ tổng hợp, có xét đến lịch sử di chuyển và bối cảnh mạng đường để đảm bảo tính hợp lý của chuỗi tọa độ được công bố.

Một hướng tiếp cận khác là sử dụng các vị trí giả, hay dummy locations. Chẳng hạn, nghiên cứu về Semantic Correlation đề xuất gửi vị trí thật cùng một tập các vị trí giả, trong đó các điểm giả được lựa chọn có xét đến tương quan về thời gian và ngữ nghĩa địa điểm.

Ngoài ra, phương pháp Fake-query Insertion còn chèn thêm những lượt truy vấn hoàn toàn giả vào giữa các lượt truy vấn thật, nhằm gây khó khăn cho việc tái dựng quỹ đạo.

### Sự khác biệt trong cách đánh giá

Có thể thấy, ngay trong ba công trình này, thông tin mà nhà cung cấp dịch vụ nhận được đã có sự khác biệt đáng kể.

Chẳng hạn, nếu một gói truy vấn chứa một vị trí thật và bốn vị trí giả, ta có thể đánh giá mức độ bảo vệ thông qua xác suất bên quan sát xác định đúng vị trí thật trong năm điểm đó.

Tuy nhiên, nếu cả năm điểm đều là những tọa độ được sinh ra để truy vấn, thước đo này sẽ không còn phù hợp, mặc dù bên quan sát vẫn có thể ước lượng được vị trí thực tế của người dùng.

Tương tự, về chất lượng dịch vụ, độ lệch giữa tọa độ công bố và vị trí thật cũng chưa phản ánh đầy đủ chất lượng danh sách địa điểm mà người dùng nhận được.

### Bảo đảm riêng tư và khoảng trống nghiên cứu

Một hướng nghiên cứu khác là Geo-Indistinguishability, cho phép xây dựng bảo đảm riêng tư dựa trên khoảng cách giữa các vị trí.

Tuy nhiên, khi áp dụng vào bài toán truy vấn liên tục, chúng ta cần xem xét thêm mức độ tiết lộ thông tin tích lũy qua toàn bộ phiên tương tác.

Từ những quan sát trên, trước khi đi vào phương pháp bảo vệ đề xuất, em xin trình bày đóng góp đầu tiên của luận văn là hệ thống hóa bài toán và xây dựng một khung đánh giá chung.

## Bản đầy đủ của phần 3

### Bài toán và giả thiết về bên quan sát

Để xây dựng một khung đánh giá chung, trước tiên em mô hình hóa bài toán bằng cách phân biệt hai chuỗi thông tin.

Chuỗi thứ nhất là quỹ đạo thực tế của người dùng, ký hiệu là \(X\), bao gồm các vị trí GPS theo thời gian.

Chuỗi thứ hai là toàn bộ thông tin mà nhà cung cấp dịch vụ có thể quan sát được trong quá trình tương tác, ký hiệu là \(O\), hay transcript. Thông tin này có thể bao gồm các tọa độ truy vấn, thời điểm gửi, nội dung yêu cầu và phản hồi tương ứng.

Trong mô hình này, em giả định nhà cung cấp dịch vụ biết thuật toán bảo vệ, các tham số công khai, cấu trúc mạng đường và có khả năng lưu trữ toàn bộ lịch sử tương tác.

Bài toán đặt ra là từ những thông tin quan sát được, nhà cung cấp có thể suy luận được bao nhiêu thông tin về người dùng.

### Bốn mục tiêu và mười kịch bản

Từ việc khảo sát các công trình liên quan, em hệ thống hóa thành bốn nhóm mục tiêu bảo vệ, bao gồm vị trí và quỹ đạo, danh tính, chuyển động trong tương lai và nội dung truy vấn.

Để cụ thể hóa từng mục tiêu, em xác định ba yếu tố. Thứ nhất, bên quan sát muốn suy luận thông tin gì. Thứ hai, họ được tiếp cận những dữ liệu nào. Và thứ ba, việc suy luận diễn ra tại thời điểm nào.

Chẳng hạn, cùng là xác định vị trí của người dùng tại một thời điểm, nhưng việc chỉ quan sát một gói truy vấn và việc được phép quan sát toàn bộ hành trình rồi mới suy luận lại vị trí đó là hai bài toán khác nhau.

Tương tự, việc dự đoán đích đến khi người dùng còn đang di chuyển cũng khác với việc xác định điểm kết thúc sau khi chuyến đi đã hoàn thành.

Trên cơ sở đó, em đề xuất mười kịch bản suy luận. Trong đó, luận văn tập trung vào năm kịch bản liên quan trực tiếp đến vị trí và quỹ đạo đã đi, năm kịch bản còn lại được khảo sát mở rộng.

### Thước đo đánh giá

Đối với mỗi kịch bản, em xây dựng các thước đo tương ứng và đánh giá phương pháp trên ba khía cạnh.

Thứ nhất là tính riêng tư. Với các tác vụ định vị, em sử dụng sai số định vị trung bình và tỷ lệ định vị chính xác trong phạm vi 100 mét.

Thứ hai là chất lượng dịch vụ. Em sử dụng Recall@5 để đo tỷ lệ các địa điểm thuộc năm kết quả tốt nhất tại GPS thật mà thiết bị có thể truy hồi được.

Cuối cùng là chi phí, bao gồm số lượt truy vấn và dung lượng dữ liệu trao đổi.

Các phương pháp được đánh giá trên cùng hành trình, cùng nhu cầu dịch vụ và cùng cửa sổ thời gian quan sát, đồng thời giữ nguyên hình thức dữ liệu công bố đặc trưng của từng phương pháp.

### Chuyển sang phương pháp đề xuất

Tuy nhiên, khi một bộ suy luận cho kết quả kém, vẫn có hai khả năng. Hoặc cơ chế bảo vệ thực sự hạn chế được thông tin tiết lộ, hoặc bộ suy luận chưa đủ mạnh để khai thác những thông tin sẵn có.

Đây là động cơ để em xây dựng một phương pháp có bảo đảm toán học về tính riêng tư.

## Bản đầy đủ của phần 4

### Ý tưởng chính

Tiếp theo, em xin trình bày đóng góp thứ hai của luận văn là phương pháp GeoI-BQ.

Ý tưởng của phương pháp xuất phát từ một quan sát khá đơn giản. Trong bài toán tìm kiếm địa điểm, điều người dùng thực sự quan tâm là danh sách các địa điểm phù hợp với vị trí và nhu cầu của mình.

Chẳng hạn, nếu người dùng muốn tìm năm trạm sạc gần nhất, chúng ta hoàn toàn có thể truy hồi một tập trạm sạc rộng hơn từ nhiều vị trí khác nhau, sau đó sử dụng GPS thật để xác định năm trạm phù hợp nhất ngay trên thiết bị.

Như vậy, tọa độ gửi đến nhà cung cấp dịch vụ không nhất thiết phải gần với vị trí thật, miễn là các truy vấn có thể thu thập đủ thông tin cần thiết để trả lời nhu cầu của người dùng.

Đây là cơ sở để em tách quá trình lựa chọn vị trí truy vấn khỏi quá trình xác định kết quả dịch vụ cuối cùng.

### Kiến trúc hệ thống

Trong kiến trúc GeoI-BQ, em phân biệt ba loại tọa độ với ba vai trò khác nhau.

Thứ nhất là \(X\), vị trí GPS thật của người dùng.

Thứ hai là \(Z\), điểm tham chiếu được tạo ra thông qua cơ chế bảo vệ Geo-I. Điểm này được sử dụng nội bộ trên thiết bị để ước lượng vị trí của người dùng.

Thứ ba là \(Q\), tập các tọa độ được lựa chọn để truy vấn thông tin địa điểm từ máy chủ.

Trong ba loại tọa độ này, chỉ có các tọa độ \(Q\) được gửi đến nhà cung cấp dịch vụ. GPS thật và điểm tham chiếu \(Z\) đều được giữ lại trên thiết bị.

### Tạo và cập nhật mốc

Cụ thể, ở bước đầu tiên, thiết bị sử dụng Road Exponential Mechanism, gọi tắt là REM, để sinh một điểm tham chiếu \(Z\) trên mạng đường.

Các trạng thái đường gần vị trí thật có xác suất được lựa chọn cao hơn và xác suất này giảm dần theo khoảng cách đến GPS.

Ở những lần cập nhật tiếp theo, nếu người dùng vẫn ở gần điểm tham chiếu cũ, thiết bị có thể tiếp tục sử dụng điểm này để tiết kiệm ngân sách riêng tư.

Tuy nhiên, bản thân quyết định giữ lại hay thay đổi điểm tham chiếu cũng có thể tiết lộ thông tin về vị trí người dùng. Vì vậy, em sử dụng một phép kiểm tra có bổ sung nhiễu Laplace trước khi so sánh khoảng cách với ngưỡng quyết định.

Cả việc kiểm tra và việc sinh điểm tham chiếu mới đều được tính vào ngân sách riêng tư của phiên.

## Từ belief đến kết quả dịch vụ

### Ước lượng phân phối vị trí

Sau khi có điểm tham chiếu, thay vì giả định người dùng đang ở chính xác vị trí \(Z\), thiết bị duy trì một phân phối xác suất trên các trạng thái vị trí khả dĩ, em gọi là belief.

Phân phối này được cập nhật theo nguyên lý Bayesian filtering.

Ở bước prediction, thiết bị sử dụng mô hình chuyển động để dự đoán phân phối vị trí sau một khoảng thời gian. Khi có thêm một quan sát đã được bảo vệ, thiết bị sử dụng likelihood của quan sát đó để cập nhật lại phân phối.

Như vậy, việc lập kế hoạch truy vấn có thể sử dụng thông tin từ lịch sử di chuyển mà không cần truy cập trực tiếp vào GPS thật.

### Lập kế hoạch và chọn đoạn Q

Từ belief này, thiết bị tiến hành lựa chọn các tọa độ truy vấn.

Thay vì lựa chọn độc lập từng tọa độ tại mỗi thời điểm, GeoI-BQ lựa chọn đồng thời một đoạn truy vấn. Trong cấu hình thực nghiệm, mỗi đoạn gồm ba khung, mỗi khung gồm năm tọa độ và được gửi cách nhau 20 giây.

Đầu tiên, thiết bị xây dựng một tập các đoạn truy vấn khả thi dựa trên mạng đường và lịch sử truy vấn đã chọn.

Đối với mỗi đoạn, thiết bị ước lượng khả năng truy hồi các địa điểm hữu ích tại từng trạng thái vị trí, sau đó tính điểm kỳ vọng dựa trên belief hiện tại.

Một cách lựa chọn đơn giản là luôn sử dụng đoạn có điểm cao nhất. Tuy nhiên, khi đó quyết định lựa chọn có thể phụ thuộc quá nhiều vào thông tin vị trí riêng của người dùng.

Vì vậy, em đề xuất sử dụng một cơ chế lấy mẫu có tên là centered kernel. Cơ chế này ưu tiên những đoạn có điểm cao hơn, đồng thời giới hạn mức độ mà belief có thể làm thay đổi xác suất lựa chọn.

Tất cả các đoạn trong tập ứng viên chung vẫn duy trì xác suất được lựa chọn lớn hơn không.

### Truy hồi và xử lý POI

Sau khi lựa chọn được một đoạn, thiết bị lần lượt gửi các khung truy vấn đã xác định đến máy chủ.

Tại mỗi tọa độ, thiết bị sử dụng cùng một yêu cầu truy vấn chung cho tất cả các loại địa điểm trong danh mục khảo sát, qua đó giữ lại nhu cầu tìm kiếm cụ thể của người dùng trên thiết bị.

Các địa điểm nhận được từ máy chủ được hợp nhất, loại bỏ trùng lặp và lưu vào bộ nhớ.

Cuối cùng, thiết bị sử dụng GPS thật và nhu cầu thực tế để lọc và xếp hạng các địa điểm phù hợp trước khi trả kết quả cho người dùng.

## Ví dụ và chuyển sang chứng minh

### Chuyến đi minh họa

Để minh họa quá trình này, em lấy ba phút đầu tiên của một chuyến đi trong dữ liệu mô phỏng.

Tại thời điểm bắt đầu, thiết bị tạo điểm tham chiếu đầu tiên và lựa chọn một đoạn truy vấn gồm ba khung.

Đến giây thứ 20 và 40, mặc dù người dùng vẫn đang di chuyển, thiết bị chỉ cần phát tiếp hai khung đã lựa chọn mà không cần đọc lại GPS cho cơ chế bảo vệ.

Ở giây thứ 60 và 120, thiết bị kiểm tra rồi tạo mốc mới để chọn đoạn tiếp theo. Đến giây thứ 180, thiết bị giữ mốc cũ nhưng vẫn chọn đoạn thứ tư.

Qua ví dụ này, có thể thấy việc truy cập GPS cho lớp bảo vệ, việc lựa chọn một đoạn truy vấn và việc gửi một gói truy vấn là ba thao tác riêng biệt.

### Chuyển sang chứng minh

Với kiến trúc như vậy, câu hỏi tiếp theo là liệu chúng ta có thể định lượng được mức độ mà toàn bộ chuỗi truy vấn giúp nhà cung cấp phân biệt hai quỹ đạo thật hay không.

Để trả lời câu hỏi này, em sẽ trình bày hai nhánh phân tích bảo đảm riêng tư của GeoI-BQ.

### Các mốc cần nhớ khi trả lời hội đồng

Mốc 20 và 40 giây chỉ phát khung đã chọn. Đến giây 60 và 120, lớp bảo vệ kiểm tra rồi lấy mẫu mốc mới. Ở giây 180, máy kiểm tra và giữ Z cũ. Đây vẫn là một quan sát mới cho bộ lọc Bayes. Đoạn thứ tư được chọn với ngân sách Q riêng.

Sau sáu mốc trong bảng, chi phí GPS tích lũy lần lượt là 1, 1, 1, 3, 5 và 6 đơn vị. Với mỗi đơn vị bằng 0,01 trên mét, đến giây 180 tổng chi phí là 0,06 trên mét. Bộ nhớ có 381, 381, 381, 385, 402 và 407 POI khác nhau. Số POI trong bộ nhớ không phải Recall@5.

Bên trái là các tọa độ của mười khung từ giây 0 đến 180, gồm cả các điểm trùng nhau. Bên phải phóng to GPS và Z trên cùng mạng đường. Máy chủ chỉ nhận các tọa độ Q cùng các thông tin giao dịch. Sáu cột của bảng là các mốc chọn để minh họa.

## Bản đầy đủ của phần 5 · Phân tích toán học

### Trang chiếu 15 · Hai nhánh chứng minh

Để phân tích tính riêng tư của GeoI-BQ, em xét hai quỹ đạo giả thuyết \(X\) và \(X'\) trong cùng một bối cảnh công khai.

Câu hỏi đặt ra là xác suất quan sát được cùng một chuỗi truy vấn có thể chênh lệch bao nhiêu lần giữa hai quỹ đạo này.

Em tiếp cận câu hỏi đó thông qua hai nhánh chứng minh. Nhánh thứ nhất kiểm soát thông tin từ GPS thật đi vào cơ chế. Nhánh thứ hai kiểm soát trực tiếp xác suất lựa chọn các đoạn truy vấn được gửi ra ngoài.

### Trang chiếu 15 · Mệnh đề 3.2. REM trên mạng đường

Trước hết, em chứng minh REM thỏa ràng buộc Geo-I trên mạng đường.

Theo định nghĩa Geo-I, với hai vị trí thật \(x\) và \(x'\), tỷ số xác suất tạo ra cùng một đầu ra phải được giới hạn bởi hàm mũ của khoảng cách giữa hai vị trí đó.

\[
\frac{\Pr[M(x)=z]}{\Pr[M(x')=z]}
\leq e^{ud(x,x')}
\]

Đối với REM, xác suất lựa chọn một trạng thái đường được xác định bởi trọng số dạng hàm mũ và một hệ số chuẩn hóa.

Với \(d=d(x,x')\), miền \(V\) hữu hạn, khác rỗng và giống nhau ở cả hai phía, ta đặt
\[
w_v(x)=e^{-u d(x,a_v)/2},\qquad N(x)=\sum_{v\in V}w_v(x),\qquad R_u(v\mid x)=\frac{w_v(x)}{N(x)}.
\]

Khi xét tỷ số giữa hai xác suất, ta có thể tách thành hai thành phần, tương ứng với tỷ số giữa các trọng số và tỷ số giữa các hệ số chuẩn hóa.

Ta có \(|d(x,a_v)-d(x',a_v)|\le d\). Đổi vai hai điểm rồi cộng theo \(v\) để chặn tỷ số thứ hai. Mỗi thành phần vì vậy được chặn trên bởi \(e^{ud/2}\).

\[
\frac{R_u(v\mid x)}{R_u(v\mid x')}
=\frac{w_v(x)}{w_v(x')}\frac{N(x')}{N(x)}
\leq e^{ud/2}e^{ud/2}
=e^{ud}
\]

Đây cũng là lý do xuất hiện hệ số một phần hai trong công thức REM. Như vậy, việc lấy mẫu trực tiếp trên miền mạng đường công khai vẫn đảm bảo tính chất Geo-I.

### Trang chiếu 16 · Mệnh đề 3.3. Phép thử và ngân sách phiên

Tiếp theo, em xét những lần cập nhật điểm tham chiếu trong quá trình di chuyển.

Với cùng một điểm tham chiếu cũ \(h\), khoảng cách từ người dùng đến điểm này là một hàm 1-Lipschitz.

\[
|d(x,h)-d(x',h)|\leq d(x,x')
\]

Điều này có nghĩa là khi thay đổi vị trí đầu vào, mức thay đổi của đại lượng cần kiểm tra không vượt quá khoảng cách giữa hai vị trí đầu vào.

Do đó, bằng cách bổ sung nhiễu Laplace với tham số tỷ lệ bằng \(1/u\), phép kiểm tra giữ hay đổi điểm tham chiếu cũng thỏa mãn cận Geo-I tương ứng. Việc so sánh với ngưỡng chỉ là một bước hậu xử lý. Trước khi đọc GPS, thiết bị kiểm tra ngân sách cho trường hợp tốn nhất.

Cụ thể, gọi \(g_h(x)=d(x,h)\) và \(f_x\) là mật độ sau khi thêm nhiễu. Tại cùng giá trị quan sát \(y\),
\[
\frac{f_x(y)}{f_{x'}(y)}=e^{u(|y-g_h(x')|-|y-g_h(x)|)}
\le e^{u|g_h(x)-g_h(x')|}\le e^{u d(x,x')}.
\]

Như vậy, mỗi lần kiểm tra tiêu tốn một đơn vị ngân sách. Nếu cần sinh điểm tham chiếu mới thì tiêu tốn thêm một đơn vị.

Gọi \(c_i(e)\) là số đơn vị đã dùng ở bước \(i\) trên cùng lịch sử \(e\). Nếu bỏ qua bước cập nhật thì chi phí bằng 0. Đặt \(D_\infty=\max_i d(x_i,x_i')\).

Khi xét toàn bộ lịch sử, em áp dụng quy tắc nhân xác suất có điều kiện và sử dụng giới hạn tổng số đơn vị ngân sách được phép sử dụng trong phiên.

\[
\log\frac{\Pr_X(E=e)}{\Pr_{X'}(E=e)}
\leq u\sum_i c_i d(x_i,x'_i)
\leq MuD_\infty(X,X')
\]

Từ đó, em thu được cận thứ nhất, phụ thuộc vào ngân sách Geo-I của phiên và khoảng cách lớn nhất giữa hai quỹ đạo tại cùng thời điểm.

\[
\boxed{C_sD_\infty(X,X')}
\]

Với \(M=23\) và \(u=0{,}01\,\mathrm{m}^{-1}\), cấu hình tham chiếu cho \(C_s=Mu=0{,}23\,\mathrm{m}^{-1}\). Tổng quát, \(M=\lfloor C_s/u\rfloor\), nên \(Mu\le C_s\). Khi không đủ ngân sách, máy vẫn có thể gửi truy vấn dựa trên thông tin đã bảo vệ.

### Trang chiếu 17 · Mệnh đề 3.4. Phân phối chọn một đoạn

Ở nhánh chứng minh thứ hai, em xét trực tiếp cơ chế lựa chọn một đoạn truy vấn Q.

Điều kiện đầu tiên là với cùng một lịch sử mở rộng gồm các lựa chọn, làn đường và phản hồi trước đó, hai belief khác nhau vẫn phải có cùng tập ứng viên và cùng phân phối xác suất nền.

Lý do là nếu một đoạn truy vấn có xác suất xuất hiện dương dưới một giả thuyết nhưng bằng không dưới giả thuyết còn lại, việc quan sát đoạn đó có thể loại bỏ hoàn toàn một trong hai giả thuyết.

Em sử dụng công thức centered kernel đã giới thiệu ở phần trước.

\[
p_a=w_a[1+\alpha(z_a-\mu)],\qquad\mu=\sum_a w_a z_a,\qquad\alpha=\frac{\varepsilon}{2+\varepsilon}.
\]

Do điểm số \(z_a\) và giá trị trung bình \(\mu\) đều thuộc đoạn từ 0 đến 1, hiệu của chúng luôn nằm trong khoảng từ âm 1 đến 1.

Mặt khác, vì \(\mu\) là trung bình có trọng số của các điểm số, tổng phần điều chỉnh bằng không. Do đó, tổng xác suất sau khi điều chỉnh vẫn bằng 1.

\[
\sum_a p_a=1+\alpha\left(\sum_a w_a z_a-\mu\sum_a w_a\right)=1.
\]
Vì \(0\le\alpha<1\) và \(w_a>0\), mọi lựa chọn vẫn có xác suất dương. Ta thu được cận trên và cận dưới cho xác suất lựa chọn mỗi đoạn.

\[
w_a(1-\alpha)
\leq p_a
\leq w_a(1+\alpha)
\]

Vì vậy, khi so sánh cùng một đoạn truy vấn dưới hai belief bất kỳ, tỷ số xác suất được giới hạn như sau.

\[
\frac{p_a(b)}{p_a(b')}
\leq\frac{1+\alpha}{1-\alpha}
\]

Thay giá trị của \(\alpha\) vào cận trên, ta được

\[
\frac{1+\alpha}{1-\alpha}
=1+\varepsilon
\leq e^\varepsilon
\]

Như vậy, dù hai belief khác nhau đến mức nào, mức thay đổi xác suất lựa chọn một đoạn Q vẫn được kiểm soát.

Cận riêng tư vẫn đúng khi belief chỉ là xấp xỉ. Tuy nhiên, nếu đánh giá sai vùng có người dùng, máy có thể bỏ sót địa điểm cần tìm.

### Trang chiếu 18 · Mệnh đề 3.5. Hợp thành thích nghi

Sau khi có cận cho một đoạn truy vấn, em mở rộng kết quả cho toàn bộ phiên.

Tại mỗi lần lựa chọn, em xét xác suất có điều kiện trên cùng lịch sử trước đó. Theo quy tắc nhân xác suất, tỷ số xác suất của toàn bộ chuỗi được chặn bởi tích các tỷ số tương ứng với từng đoạn.

\[
R_n=\prod_{j=1}^{n}(1+\varepsilon_{Q,j})
\]

Lập luận này không yêu cầu các đoạn truy vấn phải độc lập với nhau. Phản hồi phải có cùng quy luật ở cùng lịch sử. Thiết bị giữ bộ đếm xuyên suốt phiên và không chọn lại đoạn khi gửi lại.

Một vấn đề đặt ra là tại thời điểm bắt đầu, chúng ta có thể chưa biết người dùng sẽ di chuyển trong bao lâu. Vì vậy, em phân bổ ngân sách cho lần lựa chọn thứ \(j\) theo công thức:

\[
\varepsilon_{Q,j}
=\frac{\Gamma_Q}{j(j+1)}
\]

Mỗi phần bằng \(\Gamma_Q(1/j-1/(j+1))\). Khi cộng, các số hạng ở giữa triệt tiêu.

\[
\sum_{j=1}^{n}\varepsilon_{Q,j}
=\Gamma_Q\frac{n}{n+1}
\leq\Gamma_Q
\]

Kết hợp với bất đẳng thức \(1+x\leq e^x\), ta thu được:

\[
\boxed{R_n\leq e^{\Gamma_Q}}
\]

Như vậy, cận riêng tư vẫn được duy trì ngay cả khi chưa biết trước thời lượng của phiên.

Đổi lại, mức độ thích nghi theo belief sẽ giảm dần khi số đoạn truy vấn tăng lên.

Với \(\Gamma_Q=1\), ta còn có thể giữ nguyên tích 11 thừa số đầu và chỉ chặn phần đuôi. Phần ngân sách còn lại bằng \(1/12\), nên
\[
R_\infty\le R_{11}e^{1/12}\le R_{11}\frac{12}{11}<2{,}437372.
\]
Đây là cách thu được cận chặt hơn để dùng ở phần diễn giải Bayes.

### Trang chiếu 19 · Định lý 3.1. Bảo đảm cho chuỗi quan sát

Đến đây, em đã có hai kết quả riêng biệt. Một cận cho lịch sử quan sát GPS đã được bảo vệ và một cận cho quá trình lựa chọn các đoạn truy vấn.

Để kết nối hai kết quả này, em sử dụng tính chất hậu xử lý của Geo-I.

Trong kiến trúc đề xuất, sau khi tạo ra lịch sử tham chiếu đã bảo vệ, việc ước lượng belief và lựa chọn các đoạn Q chỉ sử dụng lịch sử này cùng với những thông tin công khai được phép.

Do đó, cận riêng tư của lịch sử tham chiếu tiếp tục được bảo toàn trên transcript mà nhà cung cấp quan sát được.

Mặt khác, mệnh đề trước đó đã cho một cận trực tiếp trên chính transcript này.

Khi các giả thiết của cả hai nhánh đều được thỏa mãn, cùng một tỷ số xác suất phải đồng thời thỏa mãn cả hai bất đẳng thức. Vì vậy, ta có thể sử dụng cận nhỏ hơn. Với sự kiện có xác suất dương dưới mẫu số, ta viết

\[
\boxed{
\frac{\Pr_X(O_n\in B)}
{\Pr_{X'}(O_n\in B)}
\leq
\exp\left(
\min\left\{
C_sD_\infty(X,X'),\log R_n
\right\}
\right)
}
\]

Đây là kết quả chính về bảo đảm riêng tư của luận văn, trong một phiên và dưới các giả thiết của cơ chế lý tưởng.

Cận thứ nhất có ý nghĩa khi hai quỹ đạo ở gần nhau. Cận thứ hai đặt ra một giới hạn chung, ngay cả khi khoảng cách giữa hai quỹ đạo trở nên rất lớn.

### Trang chiếu 20 · Diễn giải theo Bayes

Để diễn giải ý nghĩa của kết quả này, em sử dụng định lý Bayes.

Theo Bayes, tỷ lệ cược hậu nghiệm giữa hai giả thuyết bằng tỷ lệ cược tiên nghiệm nhân với tỷ số khả năng quan sát cùng chuỗi truy vấn.

\[
\underbrace{\frac{P(X\mid O)}{P(X'\mid O)}}_{\text{Cược hậu nghiệm}}
=
\underbrace{\frac{P(X)}{P(X')}}_{\text{Cược tiên nghiệm}}
\cdot
\underbrace{\frac{P(O\mid X)}{P(O\mid X')}}_{\text{Tỷ số xác suất}}
\]

Với cấu hình thực nghiệm sử dụng ngân sách Q bằng 1, luận văn tính được một cận chặt hơn cho tích các hệ số, nhỏ hơn 2,437372 với mọi độ dài phiên.

Giả sử ban đầu nhà cung cấp đang cân nhắc đúng hai quỹ đạo với xác suất ngang nhau.

Ngay cả sau khi quan sát toàn bộ chuỗi truy vấn, xác suất hậu nghiệm của một trong hai giả thuyết cũng không vượt quá khoảng 70,91%.

\[
P_{\text{posterior}}
\leq\frac{R_n}{1+R_n}
<70{,}91\%
\]

Điều mà cơ chế kiểm soát ở đây là lượng bằng chứng bổ sung từ transcript. Nếu nhà cung cấp đã có thông tin tiên nghiệm rất mạnh về người dùng, chúng ta vẫn phải tính đến thông tin đó khi đánh giá khả năng suy luận.

### Trang chiếu 21 · Định lý 3.4. Điểm lập kế hoạch và chất lượng thật

Sau khi phân tích tính riêng tư, câu hỏi tiếp theo là việc điều chỉnh xác suất lựa chọn theo belief có thực sự cải thiện chất lượng dịch vụ hay không.

Tại cùng lịch sử và trạng thái thiết bị, từ công thức centered kernel, với một đại lượng bất kỳ \(f\) trên tập các đoạn truy vấn, ta có thể khai triển chênh lệch kỳ vọng giữa phân phối đã điều chỉnh và phân phối nền.

\[
\mathbb E_p[f]-\mathbb E_w[f]
=
\alpha\operatorname{Cov}_w(z,f)
\]

Nếu chọn \(f\) là chính điểm số dùng để lập kế hoạch, kết quả trở thành phương sai, luôn không âm.

\[
\mathbb E_p[z]-\mathbb E_w[z]
=
\alpha\operatorname{Var}_w(z)\geq0
\]

Tuy nhiên, nếu thay bằng chất lượng dịch vụ thực tế \(r\), ta thu được:

\[
\mathbb E_p[r]-\mathbb E_w[r]
=
\alpha\operatorname{Cov}_w(z,r)
\]

Như vậy, centered kernel đảm bảo kỳ vọng của điểm lập kế hoạch không giảm. Còn chất lượng dịch vụ thực tế có được cải thiện hay không phụ thuộc vào mối tương quan giữa điểm số này và lợi ích thực sự của từng đoạn truy vấn.

Kết quả này sẽ giúp giải thích một trong những quan sát ở phần thực nghiệm.

### Trang chiếu 22 · Mệnh đề 3.7. Truy hồi và xếp hạng cục bộ

Tiếp theo, em xét mối quan hệ giữa những địa điểm được truy hồi và danh sách cuối cùng mà người dùng nhận được.

Gọi \(T_t\) là tập năm địa điểm tốt nhất khi biết toàn bộ danh mục tại GPS thật, \(U_t\) là tập địa điểm còn đủ thông tin hợp lệ mà thiết bị đã nhận được và \(A_t\) là năm kết quả đầu sau khi xếp hạng cục bộ.

Khi sử dụng cùng bộ lọc và cùng thứ tự xếp hạng, kể cả cách xử lý đồng hạng, một địa điểm thuộc năm kết quả tốt nhất của toàn bộ danh mục, nếu đã được truy hồi, sẽ không thể bị một địa điểm nằm ngoài nhóm này đẩy khỏi năm kết quả đầu trên thiết bị.

Do đó, ta có:

\[
\boxed{
\frac{|T_t\cap A_t|}{|T_t|}
=
\frac{|T_t\cap U_t|}{|T_t|}
}
\]

Kết quả này cho thấy tại cùng vị trí và nhu cầu, việc mở rộng tập địa điểm hợp lệ trong bộ nhớ sẽ không làm giảm Recall.

### Trang chiếu 23 · Định lý 3.5. Chất lượng cả phiên

Cuối cùng, để phân tích chất lượng dịch vụ trên toàn phiên, em so sánh phương pháp đề xuất với một phương án nền sử dụng cùng cơ chế truy vấn nhưng không điều chỉnh xác suất theo belief.

Từ giới hạn mức thay đổi xác suất của centered kernel, em chặn độ lệch giữa hai phân phối lịch sử thông qua khoảng cách Total Variation.

Với cùng các điều kiện ngoại sinh và cùng quy luật cho mọi bước khác, khi ngân sách Q bằng 1, cận sai khác kỳ vọng của một đại lượng utility chuẩn hóa trong đoạn từ 0 đến 1 nhỏ hơn 0,0553.

\[
|\mathbb E_{P_n}[h]-\mathbb E_{W_n}[h]|
\leq\delta_n<0{,}0553
\]

Trong đó \(P_n,W_n\) là hai phân phối lịch sử, còn \(h\) là cùng một thước đo chất lượng. Cụ thể,
\[
\operatorname{TV}(P_n,W_n)\le\delta_n=\frac12\sqrt{\prod_{j=1}^{n}(1+\alpha_j^2/4)-1}.
\]

Cận này cho biết mức độ mà việc thích nghi có thể làm thay đổi utility so với phương án nền, theo cả hai chiều.

Để có một bảo đảm tuyệt đối về chất lượng tại GPS thật, chúng ta còn cần kiểm soát sai số của mô hình ước lượng và điểm đại diện. Đây là những đại lượng cần được kiểm chứng thêm trên dữ liệu thực tế.

Nếu \(c_t\) là mức tối thiểu đã kiểm tra trên phân phối tham chiếu, \(\tau_t\) là cận sai lệch phân phối và \(\nu_t\) là cận sai số dự báo chất lượng, thì với các điều kiện về phản hồi và bộ nhớ,
\[
\mathbb E[r_t\mid H_t]\ge\max\{0,c_t-\tau_t-\nu_t\}.
\]
Không thể coi hai sai số chưa hiệu chuẩn này bằng 0.

Sau đây, em xin trình bày kết quả thực nghiệm để đánh giá các đặc tính vừa phân tích.

### Mạch chứng minh cần nhớ

Từ điểm số bị chặn, giới hạn phương sai và độ lệch ở từng lần chọn. Hợp thành bằng kỳ vọng có điều kiện, rồi dùng Cauchy–Schwarz để chặn khoảng cách biến phân. Khi thiếu thời gian, chỉ nói kết quả ở trang 23. Phép tính đầy đủ ở trang dự phòng 45.

## Bản đầy đủ của phần 6 · Thực nghiệm và kết luận

Dùng phần này để ôn cách diễn đạt. Khi bấm giờ, dùng lời ngắn cho trang 24–31.

### Trang chiếu 24 · Thiết lập thực nghiệm

Để kiểm chứng phương pháp đề xuất, em xây dựng một môi trường mô phỏng sử dụng SUMO trên mạng đường được trích xuất từ OpenStreetMap tại khu vực Bắc Kinh, với hơn 66 nghìn trạng thái đường và 418 địa điểm thuộc sáu nhóm dịch vụ.

Bộ dữ liệu gồm 384 chuyến đi thuộc 48 nhóm tuyến khác nhau. Những chuyến có cấu trúc hành trình liên quan được xếp vào cùng một nhóm trước khi phân chia dữ liệu, nhằm hạn chế việc mô hình suy luận ghi nhớ những tuyến đường đã xuất hiện trong tập huấn luyện.

Em sử dụng 20 nhóm để huấn luyện, 8 nhóm để lựa chọn bộ suy luận và 20 nhóm còn lại để đánh giá cuối cùng.

GeoI-BQ được so sánh với năm phương pháp đối chứng, bao gồm GPS thật, cơ chế công bố trực tiếp điểm tham chiếu REM-Z và ba phiên bản được điều chỉnh từ các công trình đã giới thiệu trước đó.

Các phương pháp được đánh giá trên cùng hành trình trong khoảng thời gian 600 giây. Khoảng tin cậy 95% được ước lượng bằng bootstrap với 10 nghìn lần lấy mẫu lại theo nhóm tuyến.

### Trang chiếu 25 · Một gói, phút cuối và cả hành trình

Đầu tiên, em xin trình bày kết quả của năm kịch bản định vị trọng tâm.

Ở đây, em muốn đối chiếu hai kịch bản S1 và S3, tương ứng với việc suy luận vị trí từ một lần truy vấn và việc tái dựng vị trí sau khi đã quan sát toàn bộ hành trình.

Một kết quả khá đáng chú ý là với phương pháp Fake-query Insertion, khi chỉ quan sát một gói truy vấn, sai số định vị trung bình lên tới hơn 1,2 kilomet, nhưng tỷ lệ định vị chính xác trong phạm vi 100 mét vẫn đạt khoảng 53%.

Khi được phép quan sát toàn bộ hành trình, tỷ lệ này tăng lên gần 99%, đồng thời sai số trung bình giảm xuống chỉ còn khoảng 13 mét.

Kết quả này cho thấy hai vấn đề. Thứ nhất, chỉ sử dụng sai số trung bình có thể khiến chúng ta đánh giá chưa đầy đủ mức độ riêng tư. Thứ hai, thông tin có thể trở nên hữu ích hơn đáng kể khi được kết hợp theo thời gian.

Đối với GeoI-BQ, Hit100 ở cả S1 và S3 đều ở mức khoảng 0,19%, với sai số định vị trung bình khoảng 2,1 kilomet.

Em cũng xét riêng khả năng suy luận nơi dừng và hai đầu hành trình, vì đây là những vị trí có thể gắn với các địa điểm nhạy cảm như nhà riêng hoặc nơi làm việc.

Ở S2, khi quan sát các truy vấn trong phút cuối để suy luận vị trí đại diện cho nơi dừng, REM-Z có Hit100 là 37,5%. Ở S9 và S10, khi suy luận điểm xuất phát và kết thúc từ toàn bộ hành trình, tỷ lệ này lần lượt là 5,83% và 35%.

Trong khi đó, với GeoI-BQ, các bộ suy luận được lựa chọn không định vị trúng trong phạm vi 100 mét ở cả ba kịch bản trên tập kiểm thử.

Đây là kết quả thực nghiệm với những bộ suy luận đã khảo sát. Bảo đảm tổng quát được xác lập riêng trong phần chứng minh toán học.

### Trang chiếu 26 · Liên kết và chuyển động tương lai

Bên cạnh năm kịch bản chính, em cũng khảo sát thêm những khả năng suy luận khác từ dữ liệu quỹ đạo.

Ở S4, khi kiểm tra khả năng liên kết hai phiên di chuyển thuộc cùng một nhóm tuyến, độ chính xác cân bằng của bộ suy luận đối với GeoI-BQ là 47,5%, gần mức ngẫu nhiên. Tuy nhiên, dữ liệu hiện tại chỉ cho phép đánh giá việc liên kết nhóm tuyến, chưa đủ để kết luận về danh tính thực tế của người dùng.

Hai kịch bản S5 và S6 cho thấy một điểm mà em cho rằng khá quan trọng trong việc đánh giá các cơ chế bảo vệ.

Ở S5, khi dự đoán nhánh đường tiếp theo trước khi xe rẽ, ngay cả khi được cung cấp GPS thật, bộ suy luận cũng chỉ đạt độ chính xác 50%. Vì vậy, kết quả gần mức ngẫu nhiên của GeoI-BQ trong trường hợp này chưa đủ để kết luận về hiệu quả của cơ chế bảo vệ.

Ngược lại, ở S6, sau khi đã quan sát được tín hiệu rẽ, bộ suy luận sử dụng GPS thật có thể xác định chính xác đích đến trong 100% trường hợp, trong khi với GeoI-BQ, tỷ lệ này chỉ còn khoảng 51% khi lựa chọn giữa hai đích.

### Trang chiếu 27 · Nhu cầu và kênh quan sát

Ở S7, việc thay đổi nhu cầu tìm kiếm trên thiết bị trong khi giữ nguyên hành trình không làm thay đổi nội dung truy vấn gửi đi.

Cuối cùng, ở S8, khi cho phép bên quan sát kết hợp thêm dữ liệu từ một hành trình tương quan, khả năng định vị của một số phương pháp tăng lên đáng kể. Đặc biệt, nếu bên quan sát có GPS thật của người đi cùng tại thời điểm hai vị trí trùng nhau, vị trí của người dùng vẫn có thể bị xác định chính xác.

Kết quả này cho thấy tầm quan trọng của việc xác định rõ quyền quan sát và phạm vi áp dụng của bảo đảm riêng tư.

> S7 kiểm tra giao diện chung ở cả sáu phương pháp. Nếu chọn đều, xác suất đoán đúng mục đích, loại địa điểm và cả hai lần lượt là 25%, 16,67% và 4,17%. Hướng đi vẫn có thể gợi ý nhu cầu. Ở S8, hai chuyến mô phỏng trùng vị trí tại mốc đánh giá. Trang 54 so sánh hai nhóm bộ suy luận.

### Trang chiếu 28 · Chất lượng dịch vụ và chi phí

Về chất lượng dịch vụ, em đánh giá trên bốn mục đích tìm kiếm, bao gồm địa điểm gần nhất, đến nhanh nhất, nằm trong một bán kính xác định và ít làm thay đổi lộ trình nhất.

GeoI-BQ đạt Recall@5 trung bình khoảng 99,6%, với khoảng tin cậy 95% từ 99,22% đến 99,90%. Kết quả này thấp hơn khoảng 0,4 điểm phần trăm so với ba phương pháp đối chứng được điều chỉnh từ các nghiên cứu liên quan.

Về chi phí, mặc dù GeoI-BQ và REM-Z đều gửi 31 gói trong một phiên, GeoI-BQ sử dụng tổng cộng 155 tọa độ truy vấn, nhiều hơn năm lần.

Như vậy, để duy trì chất lượng dịch vụ trong khi hạn chế khả năng định vị, phương pháp đề xuất phải đánh đổi bằng chi phí truy hồi dữ liệu lớn hơn.

### Trang chiếu 29 · Đóng góp của từng thành phần

Để xác định những thành phần nào thực sự đóng góp vào chất lượng dịch vụ, em thực hiện thêm ba thí nghiệm ablation.

Đầu tiên, khi giữ nguyên toàn bộ truy vấn và phản hồi từ máy chủ, việc chuyển từ chỉ sử dụng gói hiện tại sang tích lũy kết quả trong toàn bộ phiên giúp Recall tăng từ 96,78% lên 99,6%.

Thứ hai, khi giảm số lượng địa điểm tối đa được trả về cho mỗi loại tại mỗi tọa độ từ 60 xuống 30, Recall giảm xuống còn khoảng 94,17%.

Thứ ba, em kiểm tra đóng góp riêng của việc lựa chọn truy vấn theo belief bằng cách đặt ngân sách Q bằng 0. Khi đó, các đoạn truy vấn được lựa chọn hoàn toàn theo phân phối nền công khai.

Khá thú vị là phương án này lại đạt Recall khoảng 99,71%, nhỉnh hơn phiên bản sử dụng belief khoảng 0,116 điểm phần trăm.

Kết quả này phù hợp với giới hạn mà em đã phân tích trong phần lý thuyết. Việc tăng kỳ vọng của điểm lập kế hoạch chưa đảm bảo chất lượng dịch vụ thực tế sẽ được cải thiện.

Khi kiểm tra lại dữ liệu, em nhận thấy ngay gói truy vấn đầu tiên, thiết bị đã truy hồi được trung bình khoảng 91% toàn bộ danh mục địa điểm. Đến cuối phiên, con số này đạt gần 99,5%.

Điều này cho thấy trong môi trường hiện tại, chất lượng dịch vụ cao chịu ảnh hưởng lớn từ khả năng truy hồi và tích lũy dữ liệu, trong khi lợi ích riêng của việc lựa chọn truy vấn thích nghi theo belief vẫn cần được kiểm chứng thêm.

> Cùng một lịch sử, hiệp phương sai quyết định dấu thay đổi của chất lượng kỳ vọng ở bước đó. Mức giảm Recall cả phiên không cho biết dấu ở từng bước. Xem trang 56 để đối chiếu khoảng tin cậy.

### Trang chiếu 30 · Giới hạn và hướng phát triển

Từ những kết quả trên, em nhận thấy một số giới hạn của nghiên cứu hiện tại.

Thứ nhất, danh mục địa điểm còn tương đối nhỏ và tĩnh. Trong nghiên cứu tiếp theo, em muốn đánh giá phương pháp trên những danh mục lớn hơn, có sự thay đổi theo thời gian và giới hạn lượng thông tin mà thiết bị có thể biết trước khi truy vấn.

Thứ hai, với độ dài phiên 600 giây, ngay cả trong trường hợp tiêu tốn ngân sách lớn nhất, cơ chế cũng chỉ sử dụng 21 trên tổng số 23 đơn vị Geo-I. Vì vậy, chất lượng dịch vụ sau khi hết ngân sách vẫn là một câu hỏi mở.

Cuối cùng, em muốn mở rộng thực nghiệm trên dữ liệu di chuyển thực tế, với các mô hình suy luận mạnh hơn và những nguồn thông tin bổ sung mà bên quan sát có thể tiếp cận.

### Trang chiếu 31 · Kết luận

Tóm lại, luận văn của em có hai đóng góp chính.

Thứ nhất là hệ thống hóa bài toán bảo vệ quỹ đạo thành một khung đánh giá chung gồm bốn mục tiêu bảo vệ và mười kịch bản suy luận.

Thứ hai là đề xuất phương pháp GeoI-BQ, xây dựng bảo đảm toán học cho toàn bộ phiên tương tác và phân tích cả về lý thuyết lẫn thực nghiệm sự đánh đổi giữa tính riêng tư, chất lượng dịch vụ và chi phí truy vấn.

Dạ, em xin kết thúc phần trình bày của mình tại đây. Em cảm ơn thầy đã lắng nghe và mong nhận được những góp ý của thầy.

> Khi nhận câu hỏi, giữ trang 31. Với S5 và S6, quay lại trang 26 để đối chiếu GPS thật. Với mức giảm Recall khi dùng belief, quay lại trang 29 và liên hệ công thức ở trang 21.
