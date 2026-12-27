# Lời trình bày bảo vệ luận văn của Ngô Minh Hạnh

**Bài nói từ trang chiếu 1 đến 23.** Bấm giờ khi chào hội đồng. Phần chứng minh bắt đầu ở 9:35, phần thực nghiệm ở 15:35 và bài nói kết thúc ở 19:30. Dành 30 giây cuối để dự phòng. Ở trang chiếu 2–14, bấm phím mũi tên phải trước cụm từ có dấu [Bấm]. Đếm lại từ 1 khi sang slide mới. Theo dõi số ở chân slide vì mỗi lần bấm tạo một trang PDF. Lời đầy đủ của bốn phần đầu nằm sau phần hỏi đáp. Giọng máy đọc thử mất khoảng 17 phút 37 giây, chưa tính lúc bấm và chỉ hình.

| Khi đồng hồ đến | Trang chiếu | Nội dung |
|---|---|---|
| 2:10 | 5 | Công trình liên quan |
| 3:40 | 7 | Mô hình bài toán và khung đánh giá |
| 5:40 | 10 | Kiến trúc GeoI-BQ |
| 9:00 | 14 | Ví dụ trong Bảng 3.1 |
| 9:35 | 15 | Bắt đầu chứng minh |
| 12:35 | 17 | Cận toàn phiên và diễn giải Bayes |
| 15:35 | 19 | Thực nghiệm |
| 17:45 | 22 | Chất lượng dịch vụ và chi phí |
| 18:50 | 23 | Kết luận |

## 1. Mở đầu · 0:00–0:10

Dạ, em xin phép trình bày đề tài luận văn của mình là Bảo vệ tính riêng tư về quỹ đạo cho người dùng dịch vụ dựa trên vị trí.

## 2. Bối cảnh và phạm vi bài toán · 0:10–0:35

> Chỉ tuyến đường trước, rồi đến các trạm sạc. Khi ba mũi tên xuất hiện, chỉ từng lần xe hỏi máy chủ.

Khi dùng Google Maps, nếu đã tải bản đồ, chúng ta có thể tìm đường ngay trên thiết bị nhờ GPS. **[Bấm 1]** Nhưng nếu đang lái xe và muốn biết trạm sạc nào còn chỗ, lại thuận đường, **[Bấm 2]** ứng dụng có thể phải hỏi lại máy chủ nhiều lần. Luận văn tập trung vào bài toán truy vấn liên tục các địa điểm quan tâm trong lúc di chuyển.

## 3. Tại sao cần bảo vệ tính riêng tư về quỹ đạo? · 0:35–1:10

> Chỉ đoạn đường chung rồi đến lượt hỏi sau ngã rẽ. Dành khoảng 10 giây cho kết quả của de Montjoye và cộng sự.

Một người xuất hiện gần bệnh viện có thể đến khám, làm việc hoặc thăm người thân. **[Bấm 1]** Khi người dùng gửi vị trí ở mỗi lần hỏi, nhà cung cấp có thể ghép các lần đó để dựng lại đường đi, suy ra nơi ở, nơi làm việc, thậm chí cả thói quen đi khám bệnh.

**[Bấm 2]** Trong dữ liệu của 1,5 triệu người, nhóm de Montjoye cho thấy chỉ bốn quan sát ngẫu nhiên về vị trí và thời gian đã đủ để phân biệt duy nhất khoảng 95% dấu vết di chuyển.

## 4. Vấn đề nghiên cứu và đóng góp của luận văn · 1:10–2:10

> Từ 1:10 đến 1:45, trình bày hai vấn đề ở cột trái. Sau đó nối từng vấn đề với đóng góp tương ứng ở cột phải.

Qua khảo sát, em nhận thấy hai vấn đề. Thứ nhất, các công trình khác nhau về mục tiêu bảo vệ, những gì bên quan sát được thấy, dạng dữ liệu công bố và thước đo. Vì vậy, rất khó đối chiếu trực tiếp kết quả.

**[Bấm 1]** Thứ hai, dù từng vị trí đã được làm nhiễu, bên quan sát vẫn có thể dựa vào khoảng cách và thời gian giữa các lần hỏi để suy ra đường đi. Tăng nhiễu lại có thể làm giảm chất lượng dịch vụ.

**[Bấm 2]** Từ đó, em đề xuất một khung đánh giá chung, gồm mô hình toán học cho bốn mục tiêu và mười kịch bản, các thước đo và bộ dữ liệu. **[Bấm 3]** Em cũng đề xuất GeoI-BQ dựa trên Geo-Indistinguishability, chứng minh cận riêng tư cho cả phiên và đánh giá chất lượng dịch vụ cùng chi phí truy vấn.

Sau đây, em xin trình bày các công trình liên quan.

## 5. Ba cách bảo vệ truy vấn vị trí liên tục · 2:10–2:50

> Chỉ ba mốc thời gian. Màu chỉ để minh họa, máy chủ không nhận nhãn thật hay giả.

Cùng một hành trình, máy chủ sẽ thấy gì nếu ta dùng ba cách bảo vệ khác nhau? Với TransProtect, mỗi lần hỏi, thiết bị gửi một tọa độ thay thế. Phương pháp này xét lịch sử di chuyển và mạng đường để chuỗi tọa độ trông hợp lý.

**[Bấm 1]** Semantic Correlation vẫn gửi vị trí thật, kèm các vị trí giả, hay dummy. Việc chọn điểm giả có xét đến thời gian và ý nghĩa của những địa điểm đã đi qua.

**[Bấm 2]** Fake-query Insertion còn chèn những gói hoàn toàn giả giữa các lượt hỏi thật. Như vậy, cả số lần gửi và thời điểm gửi đều thay đổi, khiến việc dựng lại đường đi khó hơn.

## 6. Khoảng trống nghiên cứu · 2:50–3:40

> Dành 30 giây cho hai bản đồ và chất lượng dịch vụ. Đến 3:20, chuyển sang Geo-I.

Giả sử mỗi gói có năm điểm. Ở hình A, một điểm là GPS thật. Ta có thể đo xác suất người quan sát chọn đúng điểm đó.

**[Bấm 1]** Ở hình B, cả năm điểm đều dùng để hỏi dịch vụ. GPS thật có thể nằm ngoài tập. Dù vậy, ở cả hai hình, ta vẫn đo được sai số khi người quan sát ước lượng vị trí trên bản đồ.

**[Bấm 2]** Về dịch vụ, độ lệch tọa độ cũng chưa cho biết danh sách trả về có đúng những địa điểm người dùng cần hay không.

**[Bấm 3]** Geo-Indistinguishability giúp hai vị trí gần nhau khó phân biệt qua đầu ra. Nhưng khi máy chủ thấy cả lịch sử truy vấn, ta giới hạn mức tiết lộ tích lũy thế nào?

Trước khi trình bày phương pháp bảo vệ, em xin đi vào đóng góp đầu tiên của luận văn là hệ thống hóa bài toán và xây dựng khung đánh giá chung.

## 7. Mô hình bài toán và bên quan sát · 3:40–4:15

> Bắt đầu từ X. Khi hiện O, đi theo sơ đồ từ trái sang phải.

Để so sánh các phương pháp, em tách hai chuỗi thông tin. X là quỹ đạo GPS thật. Người dùng còn có nhu cầu riêng, chẳng hạn tìm trạm sạc.

**[Bấm 1]** O là lịch sử máy chủ quan sát được, gồm tọa độ, thời điểm gửi, yêu cầu, phản hồi và cả những lần gửi lại.

**[Bấm 2]** Em giả định máy chủ biết thuật toán, tham số công khai, mạng đường và lịch gửi, nhưng không đọc được trạng thái riêng trên thiết bị. Từ lịch sử đó, máy chủ suy ra được gì?

## 8. Bốn mục tiêu bảo vệ và mười kịch bản suy luận · 4:15–5:00

> Chỉ bốn nhóm rồi so sánh hai cặp kịch bản. Trong S1, j(t) là chỉ số gói ở mốc t.

Em xét bốn mục tiêu bảo vệ trên slide. Với mỗi mục tiêu, em xác định người quan sát muốn biết gì, được xem dữ liệu nào và suy luận vào lúc nào.

**[Bấm 1]** Chẳng hạn, cùng hỏi xe ở đâu tại một thời điểm, S1 chỉ cho xem một gói lúc đó. S3 cho xem cả chuyến rồi mới dựng lại từng vị trí.

**[Bấm 2]** Còn ở S6, xe đang chạy và ta phải đoán trước đích đến. S10 cho phép chờ tới cuối chuyến mới xác định nơi xe dừng.

**[Bấm 3]** Trong mười kịch bản, em tập trung vào năm kịch bản màu xanh vì có thể đối chiếu trực tiếp với quỹ đạo thật. Riêng S2 lấy GPS trung bình trong phút cuối làm đại diện. Năm kịch bản còn lại là phần mở rộng.

## 9. Khung đánh giá chung · 5:00–5:40

> Từ 5:30, dành mười giây cuối cho câu hỏi chuyển sang phương pháp đề xuất.

Với tác vụ định vị, em đo sai số trung bình và tỷ lệ đoán trúng trong vòng một trăm mét. Sai số cao và tỷ lệ trúng thấp có lợi cho riêng tư.

**[Bấm 1]** Recall@5 cho biết thiết bị tìm lại được bao nhiêu trong năm địa điểm tốt nhất theo GPS và nhu cầu thật.

**[Bấm 2]** Chi phí gồm số gói, số tọa độ và dung lượng trao đổi.

**[Bấm 3]** Em giữ cùng hành trình, nhu cầu và cửa sổ quan sát. Mỗi phương pháp giữ cách gửi riêng.

**[Bấm 4]** Nếu bên quan sát đoán sai, liệu cơ chế bảo vệ tốt hay bộ suy luận chưa đủ mạnh? Vì vậy, em cần thêm một bảo đảm toán học.

## 10. Ý tưởng và kiến trúc tổng thể của GeoI-BQ · 5:40–6:45

> Đến 6:15, chuyển từ ví dụ trạm sạc sang ba loại tọa độ. Chỉ cả hai đường đi từ GPS.

Đóng góp thứ hai của luận văn là GeoI-BQ. Em xin quay lại ví dụ tìm trạm sạc. Giả sử người dùng muốn tìm năm trạm gần nhất. Nếu hỏi từ một vị trí đã làm nhiễu, trạm gần vị trí đó chưa chắc đã gần xe.

Thay vào đó, thiết bị có thể hỏi từ nhiều nơi để lấy về một tập trạm rộng hơn. **[Bấm 1]** Khi đã có danh sách này, thiết bị dùng GPS thật để xếp lại. Điều quan trọng là trong số các trạm lấy về có những trạm người dùng thực sự cần. Vì vậy, em tách việc chọn nơi truy vấn khỏi việc chọn kết quả cuối cùng.

**[Bấm 2]** Trên sơ đồ, màu xanh dương là GPS thật tại thời điểm đang xét. Nó có hai vai trò. Ở nhánh trên, GPS đi qua cơ chế Geo-I để tạo mốc Z màu cam. Từ lịch sử các mốc, thiết bị ước lượng vị trí và chọn các tọa độ Q màu xanh lá. Ở nhánh dưới, GPS giúp xếp hạng kết quả theo nhu cầu thật. Trong ba loại tọa độ, máy chủ chỉ nhận Q.

## 11. Từ GPS đến phân phối vị trí trên mạng đường · 6:45–7:45

> Ở 7:20, chuyển sang bộ lọc Bayes. Chỉ vào kích thước các chấm cam khi nói về REM.

Thiết bị kiểm tra lịch và ngân sách trước khi đọc GPS. Lần đầu, cơ chế REM lấy mẫu một mốc Z trên mạng đường. Các chấm cam lớn hơn ở gần GPS biểu thị xác suất được chọn cao hơn.

**[Bấm 1]** Những lần sau, nếu cứ vượt hai trăm mét là đổi mốc, quyết định ấy có thể tiết lộ xe ở gần hay xa mốc cũ. Thiết bị cộng nhiễu Laplace vào khoảng cách trước khi so với ngưỡng. Cả kiểm tra và tạo mốc đều tốn ngân sách.

**[Bấm 2]** Nhiều vị trí thật có thể sinh ra cùng một Z. Vì vậy, thiết bị duy trì một phân phối xác suất trên các vùng, gọi là belief. Mô hình chuyển động dự đoán xe có thể tới đâu. Khi có quan sát mới, bộ lọc Bayes cập nhật xác suất từng vùng, kể cả khi giữ mốc. Nếu không đọc GPS thì chỉ dự đoán.

## 12. Chọn một đoạn Q cho ba lần gửi · 7:45–8:35

> Đọc bảng theo từng hàng. Hai đoạn A và B là ví dụ tính toán ở mục 3.4.7.

Một lần chọn đoạn cho ra ba khung, mỗi khung có năm tọa độ. Thiết bị gửi từng khung cách nhau hai mươi giây.

**[Bấm 1]** Mạng đường, các đoạn đã chọn và phản hồi trước đó xác định thư viện đoạn khả thi. Điểm mỗi đoạn là trung bình khả năng truy hồi tại từng vùng, có trọng số theo belief.

Nếu luôn chọn đoạn cao nhất thì khi quan sát lựa chọn, máy chủ có thể loại ngay một số giả thuyết về vị trí.

**[Bấm 2]** Em dùng centered kernel để giới hạn ảnh hưởng của belief. Trong ví dụ này, A có điểm cao hơn B. Từ mức nền ngang nhau, xác suất chọn A tăng lên 55%, còn B vẫn có 45%. Mọi đoạn trong thư viện chung đều có cơ hội được chọn.

## 13. Truy hồi và xếp hạng địa điểm trên thiết bị · 8:35–9:00

Thiết bị hỏi sáu loại địa điểm tại mỗi điểm Q. Một khung nhận tối đa một nghìn tám trăm lượt kết quả trước khi loại trùng.

**[Bấm 1]** Cả 418 địa điểm trong danh mục được dùng để lập kế hoạch. Khi trả lời, máy chỉ dùng kết quả đã nhận, đã loại trùng và còn hiệu lực.

**[Bấm 2]** Thiết bị dùng GPS và nhu cầu thật để lọc, xếp hạng trên máy.

## 14. Ba phút đầu của chuyến đi trong Bảng 3.1 · 9:00–9:35

> Bản đồ trái là Q đã gửi. Bản đồ phải phóng to vùng có GPS và Z. Bảng chỉ chọn sáu mốc trong mười lần phát khung.

Đầu chuyến, thiết bị tạo Z và chọn đoạn đầu. Ở giây hai mươi và bốn mươi, máy phát tiếp hai khung đã chọn mà không đọc lại GPS cho lớp bảo vệ.

Ở giây sáu mươi và một trăm hai mươi, thiết bị tạo mốc mới. **[Bấm 1]** Đến giây một trăm tám mươi, thiết bị giữ mốc cũ nhưng vẫn chọn đoạn thứ tư.

Cập nhật Z, chọn đoạn và phát khung là ba thao tác riêng. Để biết cả chuỗi giúp phân biệt hai quỹ đạo đến đâu, em phân tích hai nhánh, từ GPS và từ cách chọn Q.

## 15. Tạo mốc và kiểm tra giữ mốc đều dùng ngân sách · 9:35–11:05

Geo-I đặt một yêu cầu cụ thể. Nếu hai vị trí thật gần nhau, xác suất sinh ra cùng một mốc cũng chỉ được chênh nhau trong một giới hạn. Mệnh đề đầu tiên kiểm tra điều đó khi mốc phải nằm trên mạng đường. REM cho mọi trạng thái trong tập đường công khai một trọng số giảm theo khoảng cách tới GPS rồi lấy mẫu theo trọng số ấy. Bất đẳng thức tam giác chặn được mức thay đổi của từng trọng số. Cũng lập luận đó chặn được mức thay đổi của tổng trọng số dùng để chuẩn hóa. Nhân hai hệ số cho ra đúng cận Geo-I ở trên slide.

Mệnh đề hai xử lý những lần sau. Quyết định giữ hay đổi mốc cũng dùng GPS vì nó kiểm tra xe đã cách mốc cũ bao xa. Thiết bị thêm nhiễu vào khoảng cách trước khi so với ngưỡng. Mỗi lần kiểm tra tốn một đơn vị ngân sách. Nếu tạo mốc mới, lần lấy mẫu ấy tốn thêm một đơn vị. Trong cấu hình được thử, hai mươi ba đơn vị nhân với 0,01 cho ngân sách 0,23 trên mét. Khi hết ngân sách thiết bị vẫn có thể phát truy vấn dựa trên thông tin đã bảo vệ, nhưng khả năng thích nghi với vị trí mới giảm đi.

## 16. Giới hạn ảnh hưởng của belief lên một lần chọn · 11:05–12:35

Bây giờ em xét nhánh thứ hai. Giả sử có hai ước lượng khác nhau về vị trí người dùng. Nếu nhà cung cấp quan sát thấy cùng một đoạn Q, xác suất chọn đoạn đó dưới hai belief có thể khác nhau đến đâu?

Ở đây cần hai điều kiện. Thứ nhất, khi cố định lịch sử các đoạn đã chọn, kể cả làn đường và phản hồi, hai belief phải dùng chung thư viện và xác suất nền. Nếu một đoạn có thể xuất hiện ở bên này nhưng không thể xuất hiện ở bên kia thì chỉ cần thấy đoạn đó là ta đã loại được một giả thuyết.

Thứ hai, điểm sau chuẩn hóa nằm trong khoảng từ không đến một. Lấy điểm của một đoạn trừ đi trung bình theo phân phối nền, hiệu này nằm giữa âm một và một. Thay hai đầu mút vào công thức chọn, ta có cận dưới và cận trên ở bên trái.

Chia cận trên cho cận dưới, xác suất nền của cùng một đoạn triệt tiêu. Ở lần chọn đầu, tỷ số tối đa là một phẩy năm. Đây là cận cho hai belief bất kỳ. Còn 55 và 45 phần trăm trước đó là xác suất của hai đoạn khác nhau trong cùng một lần chọn.

## 17. Cả chuỗi truy vấn giúp phân biệt hai quỹ đạo đến đâu? · 12:35–14:15

> Dừng một nhịp sau “ban đầu ngang nhau”. Đọc ý nghĩa của công thức, không đọc từng ký hiệu.

Đến lần chọn tiếp theo, nhà cung cấp đã biết những khung gửi trước đó. Vì vậy em xét xác suất của từng lần chọn khi đã biết lịch sử tương ứng, rồi nhân các tỷ số lại. Đây là quy tắc nhân xác suất có điều kiện, dùng được cả khi lần chọn sau phụ thuộc lần trước. Ngân sách cho những lần chọn sau nhỏ dần theo một lịch đã định. Các khung phát tiếp trong một đoạn dùng lại lựa chọn đầu đoạn. Cách phân bổ đó giữ được cận chung dù lúc khởi hành chưa biết chuyến đi dài bao lâu.

Có hai cách chặn cùng một quan sát. Cách thứ nhất đi theo lịch sử GPS đã bảo vệ rồi lấy hậu xử lý để sang Q. Cách thứ hai đi thẳng theo xác suất chọn các đoạn Q. Khi các giả thiết cùng thỏa, em dùng cận nhỏ hơn.

Giả sử sau khi đã biết bối cảnh và lịch công khai, người quan sát cân nhắc hai đường đi với xác suất ban đầu ngang nhau. Ở cấu hình ngân sách Q bằng một, cả chuỗi chỉ có thể nhân tỷ lệ cược giữa hai giả thuyết lên tối đa khoảng 2,44 lần. Theo Bayes, ngay cả khi thấy cả chuỗi, mức tin vào một trong hai tuyến vẫn chỉ lên tới khoảng 70,91%. Đây là cận suy luận cho hai giả thuyết đang xét. Nếu người quan sát vốn biết người dùng thường đi đường nào, tỷ lệ cược ban đầu đã khác. Khi đó phải thay xác suất ban đầu tương ứng vào công thức.

## 18. Thiết bị tìm lại được bao nhiêu địa điểm cần thiết? · 14:15–15:35

Về phía người dùng, em cần biết sau tất cả những lần gửi ấy, ứng dụng còn trả về được bao nhiêu đáp án đúng. Có thể hình dung người dùng đang tìm một nhà thuốc trên đường về. Có hai nơi gần như nhau nếu đo thẳng, nhưng để vào nơi bên kia dải phân cách phải đi vòng. Việc tìm ra nhà thuốc phù hợp phụ thuộc cả nơi nào có trong phản hồi và tiêu chí người dùng áp dụng trên thiết bị.

Chứng minh cho thấy việc ưu tiên đoạn có điểm cao làm tăng kỳ vọng của chính điểm lập kế hoạch ở cùng một trạng thái. Còn để đánh giá danh sách trả về, em lập đáp án chuẩn từ toàn bộ danh mục tại GPS thật. Trên hình, trong năm địa điểm đứng đầu, bộ nhớ đã nhận được B, C và E. Dùng cùng bộ lọc và thứ tự xếp hạng, thiết bị tìm lại đúng ba trong năm đáp án, cho Recall bằng 60%. Ứng dụng vẫn trả toàn bộ danh sách phù hợp đã xếp. Năm chỉ là độ sâu dùng để chấm. Vậy trên các chuyến thử, những địa điểm cần tìm thực sự xuất hiện trong phản hồi thường xuyên đến đâu?

## 19. Sáu phương pháp được chấm trên cùng chuyến đi · 15:35–16:15

Em dùng SUMO để mô phỏng các chuyến đi trên mạng đường Bắc Kinh với danh mục tĩnh 418 địa điểm. Em tách 48 nhóm tuyến thành ba tập. Hai mươi nhóm kiểm tra cho 120 lượt với mỗi phương pháp.

Ngoài GeoI-BQ và ba bản điều chỉnh từ các công trình đã giới thiệu, em dùng thêm hai đối chứng. GPS thật giúp kiểm tra phép đo. REM-Z cho biết điều gì xảy ra nếu gửi thẳng mốc đã bảo vệ.

Em chọn bộ suy luận trên tập lựa chọn, rồi giữ nguyên khi chấm trên tập kiểm tra. Mỗi phương pháp được quan sát trong cùng sáu trăm giây. Những gói chèn thêm đều được tính.

## 20. Nhìn cả chuỗi giúp định vị chính xác hơn tới đâu? · 16:15–17:05

> Đọc ngang hàng Fake-query trước, sau đó so sánh REM-Z với GeoI-BQ.

Với bản điều chỉnh của phương pháp chèn truy vấn giả, nếu chỉ nhìn một gói, bên quan sát định vị đúng trong vòng một trăm mét ở khoảng 53% số mốc. Khi dùng cả chuỗi, tỷ lệ này lên gần 99%. Như vậy, lịch sử có thể giúp khôi phục thông tin khó thấy ở một gói riêng lẻ.

Với S3, gửi trực tiếp REM-Z cho sai số trung bình khoảng 339 mét. Với GeoI-BQ, sai số khoảng 2,1 kilômét.

Các số này phụ thuộc vào cách suy luận. Chẳng hạn, ở S1 với GeoI-BQ, dùng trọng tâm thì trúng 7 lần trong 3.720 mốc. Đổi sang trung vị thì trúng 18 lần. Đó là lý do em báo cáo cả cận toán học và kết quả của từng phép thử.

## 21. Người quan sát xác định hai đầu chuyến ra sao? · 17:05–17:45

Khi xem cả chuỗi, người quan sát có thể tìm lại nơi xuất phát và nơi kết thúc. Ở S10, khi gửi REM-Z, bộ suy luận đoán đúng điểm cuối trong vòng một trăm mét ở 35% số lượt. Với GeoI-BQ, bộ suy luận đã chọn không trúng lần nào trong 120 lượt. Điều đó chỉ đúng trên mẫu đã chấm.

Cần phân biệt với S2, nơi em lấy vị trí trung bình của phút cuối, và S6, nơi phải đoán đích trước khi xe tới nơi. Với các tình huống mở rộng, dữ liệu có giới hạn riêng. Chẳng hạn, cùng nhóm tuyến chưa đủ để kết luận hai chuyến thuộc cùng một người.

## 22. Chất lượng tìm địa điểm và chi phí truy vấn · 17:45–18:50

Với bốn mục đích tìm kiếm, GeoI-BQ tìm lại trung bình khoảng 99,6% địa điểm tham chiếu. Kết quả này thấp hơn ba bản điều chỉnh khoảng 0,4 điểm phần trăm.

Vì sao sai số định vị lớn mà chất lượng dịch vụ vẫn cao? Ngay khung đầu, thiết bị đã nhận được khoảng 91% danh mục. Khi xe di chuyển, bộ nhớ cho phép tiếp tục sử dụng những địa điểm đó. Đổi lại, trong mười phút, GeoI-BQ gửi 155 tọa độ, còn REM-Z chỉ gửi 31.

Em cũng thử bỏ ảnh hưởng của belief và chỉ lấy mẫu theo phân phối nền công khai. Recall khi đó khoảng 99,71%, nhỉnh hơn bản có belief. Vì thế, thí nghiệm này cho thấy hệ thống vẫn tìm được phần lớn địa điểm cần thiết, nhưng chưa chứng minh được riêng belief làm tăng Recall. Muốn tách rõ tác dụng ấy, em cần thử trên danh mục lớn hơn hoặc thay đổi theo thời gian.

## 23. Đóng góp và hướng kiểm chứng tiếp theo · 18:50–19:30

Trở lại ví dụ trạm sạc, điều em quan tâm là sau nhiều lần hỏi, nhà cung cấp có thể suy ra bao nhiêu về cả hành trình.

Luận văn có hai đóng góp chính. Thứ nhất là khung đánh giá chung cho các cách công bố vị trí khác nhau. Thứ hai là GeoI-BQ với cận riêng tư cho cả phiên. Trên những chuyến đã thử, người dùng vẫn tìm lại được phần lớn địa điểm cần thiết, với chi phí truy hồi cao hơn.

Bước tiếp theo là thử bộ suy luận có thêm thông tin và danh mục thay đổi theo thời gian. Em xin cảm ơn quý thầy cô và xin tiếp nhận câu hỏi của hội đồng.

---

## Khi tập có nguy cơ quá giờ

- Nếu bắt đầu trang chiếu 17 sau 13:00, giữ phần diễn giải Bayes. Sang trang chiếu 18, bỏ ví dụ nhà thuốc và bắt đầu ở câu “Chứng minh cho thấy…”.
- Nếu tới trang chiếu 21 sau 17:30, chỉ nói đoạn đầu về S10 rồi chuyển sang trang chiếu 22. Giữ phần đánh đổi giữa chất lượng dịch vụ và chi phí.
- Kết ở trang chiếu 23 trước 19:30. Trang 24–29 dành cho hỏi đáp.

## Khi hội đồng hỏi · Ngoài 20 phút

| Trang dự phòng | Câu hỏi có thể gặp | Cách trả lời ngắn |
|---|---|---|
| 24 | Tại sao lấy giá trị nhỏ hơn của hai cận? 0,23 có bắt buộc không? | Hai cận đều giới hạn tỷ số xác suất của cùng chuỗi quan sát dưới cùng hai quỹ đạo. Cận chặt hơn vẫn đúng khi cả hai nhóm giả thiết đều thỏa. 0,23 trên mét là kết quả của 23 đơn vị, mỗi đơn vị 0,01 trên mét, trong cấu hình tham chiếu. Bộ đếm phải theo suốt phiên. Nếu giờ kết thúc tự tiết lộ tuyến hoặc hai phiên được liên kết, cần xét lại bối cảnh và phép hợp thành. |
| 25 | Có thể kết luận người quan sát không bao giờ đoán trúng điểm cuối không? | Với cách suy luận chọn trước, ở S10 có 0 lần trúng trong 120 lượt của 20 nhóm tuyến. Con số ấy mô tả mẫu đã chấm. Một bên có thông tin khác hoặc dữ liệu ở địa bàn khác có thể đạt tỷ lệ cao hơn. |
| 26 | S5 và S6 đều đo tương lai, sao kết luận khác nhau? | Ở S5, ngay cả khi thấy GPS thật, độ chính xác chọn nhánh cũng chỉ ở mức 50% trong phép thử hai nhánh. Ở S6 sau rẽ, GPS thật phân biệt được hai đích với 100%, còn GeoI-BQ đạt 50,83%. Với S8, nếu người đi cùng công bố GPS và đang ở sát người dùng thì có thêm một kênh định vị ngoài dữ liệu Q. |
| 27 | Nếu chỉ dùng thông tin công khai đã đạt Recall cao hơn, vì sao cần belief? | Belief cho phép điều chỉnh việc truy hồi theo vùng có khả năng chứa người dùng trong ngân sách cho phép. Định lý cho biết mức cải thiện của điểm dùng để chọn đoạn. Trên danh mục tĩnh này, bản công khai đạt 99,711% so với 99,595% của bản có belief. Thí nghiệm chưa chứng tỏ lợi ích tăng thêm về Recall của việc điều chỉnh đó. |
| 28 | Tại sao vài thước đo của bài gốc ghi N/A? | Mỗi phép đo đòi hỏi đúng đầu ra và đầu vào. Thước đo chênh lệch chi phí đường đi ở công thức 13 cho 47,44 m với TransProtect điều chỉnh và 688,65 m với REM-Z trên các trường hợp đủ điều kiện. GeoI-BQ gửi một tập tọa độ, nên không có một tọa độ báo cáo duy nhất để thay trực tiếp vào cùng công thức. |

**Nghiên cứu ở trang chiếu 3.** [12] de Montjoye và cộng sự (2013), [Unique in the Crowd: The privacy bounds of human mobility](https://doi.org/10.1038/srep01376). Nhóm tác giả khảo sát 15 tháng dữ liệu di động, ghi thời gian theo giờ và vị trí theo trạm phát sóng. 95% là tỷ lệ dấu vết có thể phân biệt duy nhất trong tập dữ liệu. Để gắn một dấu vết với danh tính thật cần thêm thông tin bên ngoài.

**Nguồn để ôn.** Khung bốn mục tiêu và mười kịch bản ở Chương 1, đầu ra của từng công trình ở Chương 2. Công thức và điều kiện của các cận ở Chương 3, đặc biệt trang in 25–26. Hình bản đồ ở trang chiếu 14 dùng đúng chuyến ở Bảng 3.1, mục 3.4.8. Kết quả chính ở Chương 4, trang in 39–40. Thí nghiệm so với cách chọn đoạn hoàn toàn công khai ở trang in 49.

## Điểm mới của GeoI-BQ · Trang chiếu dự phòng 29

### EV Querying đã kết hợp Geo-I với điểm giả và xử lý cục bộ. Luận văn đóng góp thêm điều gì?

Đúng là Atmaca và cộng sự đã kết hợp ba ý đó khi tìm trạm sạc. Trong luận văn, em xét trường hợp thiết bị liên tục chọn nơi hỏi dịch vụ dựa trên những gì nó đã biết về hành trình. Khi đó, ngay cả cách chọn truy vấn cũng có thể tiết lộ thông tin. Vì vậy, em cần giải thích cả cách chọn lẫn mức tiết lộ sau nhiều lần chọn.

**Cách chọn.** Với cùng lịch sử công khai, thiết bị giữ cùng tập đoạn khả thi. Belief chỉ thay đổi xác suất chọn từng đoạn. Thiết bị lấy điểm chuẩn hóa của mỗi đoạn trừ đi điểm trung bình theo phân phối nền công khai. Ngân sách từng lần chọn giới hạn mức điều chỉnh xác suất theo hiệu này.

**Điều chứng minh được.** Một cận đi từ các lần dùng GPS, cận kia đi từ các lần chọn đoạn. Nếu cả hai cùng áp dụng cho một chuỗi quan sát, ta lấy cận chặt hơn. Với dịch vụ, luận văn nêu điều kiện để chuyển từ điểm dùng khi lập kế hoạch sang chất lượng danh sách địa điểm thực nhận. Điểm lập kế hoạch tăng chưa đủ để kết luận Recall tăng.

**Cách đối chiếu.** Các phương pháp có thể gửi số gói và số điểm khác nhau. Em cố định hành trình, thời gian quan sát và mục tiêu suy luận. Sau đó em đo sai số định vị, kiểm tra danh sách POI trả về và tính cả chi phí của các gói chèn thêm.

### Các công trình cần phân biệt khi phản biện

EV Querying (2024) [4] là tiền lệ về truy vấn trạm sạc. CPCROK (2025) [5] xét khả năng liên kết các lần phát tín hiệu của cùng một xe. DP-FETC (2025) [6] phát hành quỹ đạo tổng hợp sau chuyến đi.

PTPPM [7] xét mạng đường, tương quan và ngân sách riêng tư. Bản tiền công bố ra năm 2025, bản tạp chí năm 2026. SoK (2024) [8] phân biệt bảo vệ một điểm, một quỹ đạo và một người dùng. Geo-I của Andrés và cộng sự (2013) [9] là nền tảng cho bất đẳng thức ở trang chiếu 6.

**Đối chiếu luận văn.** Chương 2, mục 2.1 về Geo-I, mục 2.2–2.5 và Bảng 2.1 về các công trình. Trang chiếu 5 mô tả cơ chế gốc [1]–[3]. Trang chiếu 19 dùng các bản điều chỉnh có dấu sao. TransProtect dùng Markov, Semantic Correlation dùng dữ liệu POI công khai và chuyển động học từ tập huấn luyện, còn Fake-query Insertion dùng mạng đường và lịch sử.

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

### Các hướng nghiên cứu hiện tại · 40 giây

Trong phạm vi bài toán bảo vệ truy vấn vị trí liên tục, em xin điểm qua một số hướng tiếp cận tiêu biểu.

Đầu tiên là TransProtect, một phương pháp đề xuất thay thế vị trí thật bằng một tọa độ tổng hợp, có xét đến lịch sử di chuyển và bối cảnh mạng đường để đảm bảo tính hợp lý của chuỗi tọa độ được công bố.

Một hướng tiếp cận khác là sử dụng các vị trí giả, hay dummy locations. Chẳng hạn, nghiên cứu về Semantic Correlation đề xuất gửi vị trí thật cùng một tập các vị trí giả, trong đó các điểm giả được lựa chọn có xét đến tương quan về thời gian và ngữ nghĩa địa điểm.

Ngoài ra, phương pháp Fake-query Insertion còn chèn thêm những lượt truy vấn hoàn toàn giả vào giữa các lượt truy vấn thật, nhằm gây khó khăn cho việc tái dựng quỹ đạo.

### Sự khác biệt trong cách đánh giá · 30 giây

Có thể thấy, ngay trong ba công trình này, thông tin mà nhà cung cấp dịch vụ nhận được đã có sự khác biệt đáng kể.

Chẳng hạn, nếu một gói truy vấn chứa một vị trí thật và bốn vị trí giả, ta có thể đánh giá mức độ bảo vệ thông qua xác suất bên quan sát xác định đúng vị trí thật trong năm điểm đó.

Tuy nhiên, nếu cả năm điểm đều là những tọa độ được sinh ra để truy vấn, thước đo này sẽ không còn phù hợp, mặc dù bên quan sát vẫn có thể ước lượng được vị trí thực tế của người dùng.

Tương tự, về chất lượng dịch vụ, độ lệch giữa tọa độ công bố và vị trí thật cũng chưa phản ánh đầy đủ chất lượng danh sách địa điểm mà người dùng nhận được.

### Bảo đảm riêng tư và khoảng trống nghiên cứu · 20 giây

Một hướng nghiên cứu khác là Geo-Indistinguishability, cho phép xây dựng bảo đảm riêng tư dựa trên khoảng cách giữa các vị trí.

Tuy nhiên, khi áp dụng vào bài toán truy vấn liên tục, chúng ta cần xem xét thêm mức độ tiết lộ thông tin tích lũy qua toàn bộ phiên tương tác.

Từ những quan sát trên, trước khi đi vào phương pháp bảo vệ đề xuất, em xin trình bày đóng góp đầu tiên của luận văn là hệ thống hóa bài toán và xây dựng một khung đánh giá chung.

## Bản đầy đủ của phần 3

### Bài toán và giả thiết về bên quan sát · 35 giây

Để xây dựng một khung đánh giá chung, trước tiên em mô hình hóa bài toán bằng cách phân biệt hai chuỗi thông tin.

Chuỗi thứ nhất là quỹ đạo thực tế của người dùng, ký hiệu là \(X\), bao gồm các vị trí GPS theo thời gian.

Chuỗi thứ hai là toàn bộ thông tin mà nhà cung cấp dịch vụ có thể quan sát được trong quá trình tương tác, ký hiệu là \(O\), hay transcript. Thông tin này có thể bao gồm các tọa độ truy vấn, thời điểm gửi, nội dung yêu cầu và phản hồi tương ứng.

Trong mô hình này, em giả định nhà cung cấp dịch vụ biết thuật toán bảo vệ, các tham số công khai, cấu trúc mạng đường và có khả năng lưu trữ toàn bộ lịch sử tương tác.

Bài toán đặt ra là từ những thông tin quan sát được, nhà cung cấp có thể suy luận được bao nhiêu thông tin về người dùng.

### Bốn mục tiêu và mười kịch bản · 45 giây

Từ việc khảo sát các công trình liên quan, em hệ thống hóa thành bốn nhóm mục tiêu bảo vệ, bao gồm vị trí và quỹ đạo, danh tính, chuyển động trong tương lai và nội dung truy vấn.

Để cụ thể hóa từng mục tiêu, em xác định ba yếu tố. Thứ nhất, bên quan sát muốn suy luận thông tin gì. Thứ hai, họ được tiếp cận những dữ liệu nào. Và thứ ba, việc suy luận diễn ra tại thời điểm nào.

Chẳng hạn, cùng là xác định vị trí của người dùng tại một thời điểm, nhưng việc chỉ quan sát một gói truy vấn và việc được phép quan sát toàn bộ hành trình rồi mới suy luận lại vị trí đó là hai bài toán khác nhau.

Tương tự, việc dự đoán đích đến khi người dùng còn đang di chuyển cũng khác với việc xác định điểm kết thúc sau khi chuyến đi đã hoàn thành.

Trên cơ sở đó, em đề xuất mười kịch bản suy luận. Trong đó, luận văn tập trung vào năm kịch bản liên quan trực tiếp đến vị trí và quỹ đạo đã đi, năm kịch bản còn lại được khảo sát mở rộng.

### Thước đo đánh giá · 30 giây

Đối với mỗi kịch bản, em xây dựng các thước đo tương ứng và đánh giá phương pháp trên ba khía cạnh.

Thứ nhất là tính riêng tư. Với các tác vụ định vị, em sử dụng sai số định vị trung bình và tỷ lệ định vị chính xác trong phạm vi 100 mét.

Thứ hai là chất lượng dịch vụ. Em sử dụng Recall@5 để đo tỷ lệ các địa điểm thuộc năm kết quả tốt nhất tại GPS thật mà thiết bị có thể truy hồi được.

Cuối cùng là chi phí, bao gồm số lượt truy vấn và dung lượng dữ liệu trao đổi.

Các phương pháp được đánh giá trên cùng hành trình, cùng nhu cầu dịch vụ và cùng cửa sổ thời gian quan sát, đồng thời giữ nguyên hình thức dữ liệu công bố đặc trưng của từng phương pháp.

### Chuyển sang phương pháp đề xuất · 10 giây

Tuy nhiên, khi một bộ suy luận cho kết quả kém, vẫn có hai khả năng. Hoặc cơ chế bảo vệ thực sự hạn chế được thông tin tiết lộ, hoặc bộ suy luận chưa đủ mạnh để khai thác những thông tin sẵn có.

Đây là động cơ để em xây dựng một phương pháp có bảo đảm toán học về tính riêng tư.

## Bản đầy đủ của phần 4

### Ý tưởng chính · 35 giây

Tiếp theo, em xin trình bày đóng góp thứ hai của luận văn là phương pháp GeoI-BQ.

Ý tưởng của phương pháp xuất phát từ một quan sát khá đơn giản. Trong bài toán tìm kiếm địa điểm, điều người dùng thực sự quan tâm là danh sách các địa điểm phù hợp với vị trí và nhu cầu của mình.

Chẳng hạn, nếu người dùng muốn tìm năm trạm sạc gần nhất, chúng ta hoàn toàn có thể truy hồi một tập trạm sạc rộng hơn từ nhiều vị trí khác nhau, sau đó sử dụng GPS thật để xác định năm trạm phù hợp nhất ngay trên thiết bị.

Như vậy, tọa độ gửi đến nhà cung cấp dịch vụ không nhất thiết phải gần với vị trí thật, miễn là các truy vấn có thể thu thập đủ thông tin cần thiết để trả lời nhu cầu của người dùng.

Đây là cơ sở để em tách quá trình lựa chọn vị trí truy vấn khỏi quá trình xác định kết quả dịch vụ cuối cùng.

### Kiến trúc hệ thống · 30 giây

Trong kiến trúc GeoI-BQ, em phân biệt ba loại tọa độ với ba vai trò khác nhau.

Thứ nhất là \(X\), vị trí GPS thật của người dùng.

Thứ hai là \(Z\), điểm tham chiếu được tạo ra thông qua cơ chế bảo vệ Geo-I. Điểm này được sử dụng nội bộ trên thiết bị để ước lượng vị trí của người dùng.

Thứ ba là \(Q\), tập các tọa độ được lựa chọn để truy vấn thông tin địa điểm từ máy chủ.

Trong ba loại tọa độ này, chỉ có các tọa độ \(Q\) được gửi đến nhà cung cấp dịch vụ. GPS thật và điểm tham chiếu \(Z\) đều được giữ lại trên thiết bị.

### Tạo và cập nhật mốc · 35 giây

Cụ thể, ở bước đầu tiên, thiết bị sử dụng Road Exponential Mechanism, gọi tắt là REM, để sinh một điểm tham chiếu \(Z\) trên mạng đường.

Các trạng thái đường gần vị trí thật có xác suất được lựa chọn cao hơn và xác suất này giảm dần theo khoảng cách đến GPS.

Ở những lần cập nhật tiếp theo, nếu người dùng vẫn ở gần điểm tham chiếu cũ, thiết bị có thể tiếp tục sử dụng điểm này để tiết kiệm ngân sách riêng tư.

Tuy nhiên, bản thân quyết định giữ lại hay thay đổi điểm tham chiếu cũng có thể tiết lộ thông tin về vị trí người dùng. Vì vậy, em sử dụng một phép kiểm tra có bổ sung nhiễu Laplace trước khi so sánh khoảng cách với ngưỡng quyết định.

Cả việc kiểm tra và việc sinh điểm tham chiếu mới đều được tính vào ngân sách riêng tư của phiên.

## Từ belief đến kết quả dịch vụ

### Ước lượng phân phối vị trí · 25 giây

Sau khi có điểm tham chiếu, thay vì giả định người dùng đang ở chính xác vị trí \(Z\), thiết bị duy trì một phân phối xác suất trên các trạng thái vị trí khả dĩ, em gọi là belief.

Phân phối này được cập nhật theo nguyên lý Bayesian filtering.

Ở bước prediction, thiết bị sử dụng mô hình chuyển động để dự đoán phân phối vị trí sau một khoảng thời gian. Khi có thêm một quan sát đã được bảo vệ, thiết bị sử dụng likelihood của quan sát đó để cập nhật lại phân phối.

Như vậy, việc lập kế hoạch truy vấn có thể sử dụng thông tin từ lịch sử di chuyển mà không cần truy cập trực tiếp vào GPS thật.

### Lập kế hoạch và chọn đoạn Q · 50 giây

Từ belief này, thiết bị tiến hành lựa chọn các tọa độ truy vấn.

Thay vì lựa chọn độc lập từng tọa độ tại mỗi thời điểm, GeoI-BQ lựa chọn đồng thời một đoạn truy vấn. Trong cấu hình thực nghiệm, mỗi đoạn gồm ba khung, mỗi khung gồm năm tọa độ và được gửi cách nhau 20 giây.

Đầu tiên, thiết bị xây dựng một tập các đoạn truy vấn khả thi dựa trên mạng đường và lịch sử truy vấn đã chọn.

Đối với mỗi đoạn, thiết bị ước lượng khả năng truy hồi các địa điểm hữu ích tại từng trạng thái vị trí, sau đó tính điểm kỳ vọng dựa trên belief hiện tại.

Một cách lựa chọn đơn giản là luôn sử dụng đoạn có điểm cao nhất. Tuy nhiên, khi đó quyết định lựa chọn có thể phụ thuộc quá nhiều vào thông tin vị trí riêng của người dùng.

Vì vậy, em đề xuất sử dụng một cơ chế lấy mẫu có tên là centered kernel. Cơ chế này ưu tiên những đoạn có điểm cao hơn, đồng thời giới hạn mức độ mà belief có thể làm thay đổi xác suất lựa chọn.

Tất cả các đoạn trong tập ứng viên chung vẫn duy trì xác suất được lựa chọn lớn hơn không.

### Truy hồi và xử lý POI · 25 giây

Sau khi lựa chọn được một đoạn, thiết bị lần lượt gửi các khung truy vấn đã xác định đến máy chủ.

Tại mỗi tọa độ, thiết bị sử dụng cùng một yêu cầu truy vấn chung cho tất cả các loại địa điểm trong danh mục khảo sát, qua đó giữ lại nhu cầu tìm kiếm cụ thể của người dùng trên thiết bị.

Các địa điểm nhận được từ máy chủ được hợp nhất, loại bỏ trùng lặp và lưu vào bộ nhớ.

Cuối cùng, thiết bị sử dụng GPS thật và nhu cầu thực tế để lọc và xếp hạng các địa điểm phù hợp trước khi trả kết quả cho người dùng.

## Ví dụ và chuyển sang chứng minh

### Chuyến đi minh họa · 25 giây

Để minh họa quá trình này, em lấy ba phút đầu tiên của một chuyến đi trong dữ liệu mô phỏng.

Tại thời điểm bắt đầu, thiết bị tạo điểm tham chiếu đầu tiên và lựa chọn một đoạn truy vấn gồm ba khung.

Đến giây thứ 20 và 40, mặc dù người dùng vẫn đang di chuyển, thiết bị chỉ cần phát tiếp hai khung đã lựa chọn mà không cần đọc lại GPS cho cơ chế bảo vệ.

Đến giây thứ 60, thiết bị mới thực hiện phép kiểm tra cập nhật điểm tham chiếu và lựa chọn đoạn truy vấn tiếp theo.

Qua ví dụ này, có thể thấy việc truy cập GPS cho lớp bảo vệ, việc lựa chọn một đoạn truy vấn và việc gửi một gói truy vấn là ba thao tác riêng biệt.

### Chuyển sang chứng minh · 10 giây

Với kiến trúc như vậy, câu hỏi tiếp theo là liệu chúng ta có thể định lượng được mức độ mà toàn bộ chuỗi truy vấn giúp nhà cung cấp phân biệt hai quỹ đạo thật hay không.

Để trả lời câu hỏi này, em sẽ trình bày hai nhánh phân tích bảo đảm riêng tư của GeoI-BQ.

### Các mốc cần nhớ khi trả lời hội đồng

Mốc 20 và 40 giây chỉ phát khung đã chọn. Đến giây 60 và 120, lớp bảo vệ kiểm tra rồi lấy mẫu mốc mới. Ở giây 180, máy kiểm tra và giữ Z cũ. Đây vẫn là một quan sát mới cho bộ lọc Bayes. Đoạn thứ tư được chọn với ngân sách Q riêng.

Sau sáu mốc trong bảng, chi phí GPS tích lũy lần lượt là 1, 1, 1, 3, 5 và 6 đơn vị. Với mỗi đơn vị bằng 0,01 trên mét, đến giây 180 tổng chi phí là 0,06 trên mét. Bộ nhớ có 381, 381, 381, 385, 402 và 407 POI khác nhau. Số POI trong bộ nhớ không phải Recall@5.

Bên trái là các tọa độ của mười khung từ giây 0 đến 180, gồm cả các điểm trùng nhau. Bên phải phóng to GPS và Z trên cùng mạng đường. Máy chủ chỉ nhận các tọa độ Q cùng các thông tin giao dịch. Sáu cột của bảng là các mốc chọn để minh họa.
