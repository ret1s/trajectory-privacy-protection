# Lời trình bày bảo vệ luận văn của Ngô Minh Hạnh

**Bài nói từ trang chiếu 1 đến 18.** Bấm giờ khi chào hội đồng. Phần giới thiệu kết thúc ở **2:10**, cả bài ở **19:30**. Dành 30 giây cuối cho những lần chuyển trang hoặc dừng lâu hơn dự kiến. Các dòng trích dẫn là chỉ dẫn khi tập. Ở trang chiếu 2–6, nhấn phím mũi tên phải ngay trước cụm từ có dấu **[Bấm]**. Đếm lại từ 1 khi sang trang chiếu mới. Dùng số ở chân slide, vì một slide có thể gồm nhiều trang PDF. Lời đầy đủ của hai phần đầu nằm sau phần hỏi đáp.

| Khi đồng hồ đến | Trang chiếu | Nội dung |
|---|---|---|
| 2:10 | 5 | Công trình liên quan |
| 2:50 | 6 | Khoảng trống nghiên cứu |
| 3:40 | 7 | Khung đánh giá chung |
| 4:15 | 8 | Sơ đồ thiết bị và máy chủ |
| 7:00 | 10 | Bắt đầu chứng minh |
| 10:00 | 12 | Ghép bằng chứng trong cả phiên |
| 12:55 | 14 | Bắt đầu thực nghiệm |
| 17:10 | 17 | Chất lượng dịch vụ và chi phí |
| 18:40 | 18 | Kết luận |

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

## 7. Bốn mục tiêu bảo vệ dẫn đến mười kịch bản · 3:40–4:15

Với mỗi mục tiêu trên slide, em đặt hai câu hỏi. Bên quan sát thấy gì và họ muốn suy ra điều gì? Từ đó, em xây dựng mười kịch bản.

Em tập trung vào năm kịch bản có thể đối chiếu trực tiếp với quỹ đạo thật. S1 dùng một gói để định vị, S3 dùng cả chuỗi để dựng lại đường đi. S2 dùng vị trí trung bình trong phút cuối để đại diện cho nơi dừng. S9 và S10 xét hai đầu chuyến. Sau đây là cách GeoI-BQ bảo vệ chuỗi truy vấn.

## 8. Từ GPS trên thiết bị đến danh sách địa điểm · 4:15–5:40

> Đi theo nhánh trên của sơ đồ từ trái sang phải. Đến máy chủ, quay về nhánh nhận và xếp hạng trên thiết bị.

Ở đây em tách hai việc dễ nhầm. Việc thứ nhất là kiểm soát việc dùng GPS để tạo dữ liệu gửi ra ngoài. Khi lịch và ngân sách cho phép, thiết bị tạo hoặc cập nhật một mốc trên mạng đường, ký hiệu là Z. Từ lịch sử các mốc ấy và một mô hình di chuyển, thiết bị ước lượng xác suất người dùng có thể ở từng vùng. Em gọi cả phân phối đó là belief.

Việc thứ hai là chọn nơi để hỏi máy chủ. Mỗi phương án là một đoạn gồm ba khung truy vấn. Mỗi khung có năm tọa độ Q. Thiết bị rút thăm một đoạn rồi gửi lần lượt các khung cách nhau hai mươi giây. Tại mỗi tọa độ, máy chủ nhận cùng yêu cầu tìm sáu loại địa điểm, tối đa sáu mươi kết quả mỗi loại. Vì thế dù người dùng đang tìm nhà thuốc hay quan tâm tới một loại khác, trường nội dung gửi đi vẫn giống nhau.

Khi có phản hồi, thiết bị gộp các địa điểm trùng nhau rồi mới dùng GPS hiện tại và nhu cầu thật để lọc, sắp xếp danh sách. Như vậy Z nằm bên trong lớp bảo vệ, còn những tọa độ nhà cung cấp thực sự thấy là Q.

## 9. Ba phút đầu của một chuyến có nhiều lần rẽ · 5:40–7:00

> Chỉ bản đồ toàn khu vực trước, sau đó chỉ hình phóng lớn và các cột 0, 20, 40, 60, 180 giây.

Đây là một chuyến lấy từ mô phỏng trên mạng đường. Hai hình dùng hai tỷ lệ vì các điểm truy vấn trải khá rộng, trong khi quãng xe đi trong ba phút chỉ chiếm một phần nhỏ của bản đồ. Bên trái cho thấy phạm vi các điểm Q được gửi. Bên phải là phần phóng lớn để hội đồng nhìn được đường đi của xe và các mốc Z trên thiết bị. Máy chủ không có phần nhìn bên phải này.

Ở đầu chuyến, thiết bị đọc GPS cho lớp bảo vệ, tạo mốc đầu và chọn cả đoạn. Khung đầu tiên đem về 381 địa điểm khác nhau. Đến giây hai mươi và bốn mươi, xe vẫn đi, khung thứ hai và thứ ba vẫn được gửi, nhưng lớp bảo vệ không đọc lại GPS hay thử đổi mốc tại hai nhịp ấy.

Đến giây sáu mươi mới có lần kiểm tra tiếp theo. Trong chuyến này kết quả dẫn tới một mốc mới và một đoạn truy vấn mới. Bộ nhớ khi đó có 384 địa điểm, đến giây 180 có 415. Qua ví dụ này có thể thấy vì sao em phải tính riêng lần đọc GPS, lần chọn đoạn và lần phát một khung đã chọn.

## 10. Tạo mốc và kiểm tra giữ mốc đều dùng ngân sách · 7:00–8:30

Geo-I đặt một yêu cầu cụ thể. Nếu hai vị trí thật gần nhau, xác suất sinh ra cùng một mốc cũng chỉ được chênh nhau trong một giới hạn. Mệnh đề đầu tiên kiểm tra điều đó khi mốc phải nằm trên mạng đường. REM cho mọi trạng thái trong tập đường công khai một trọng số giảm theo khoảng cách tới GPS rồi lấy mẫu theo trọng số ấy. Bất đẳng thức tam giác chặn được mức thay đổi của từng trọng số. Cũng lập luận đó chặn được mức thay đổi của tổng trọng số dùng để chuẩn hóa. Nhân hai hệ số cho ra đúng cận Geo-I ở trên slide.

Mệnh đề hai xử lý những lần sau. Quyết định giữ hay đổi mốc cũng dùng GPS vì nó kiểm tra xe đã cách mốc cũ bao xa. Thiết bị thêm nhiễu vào khoảng cách trước khi so với ngưỡng. Mỗi lần kiểm tra tốn một đơn vị ngân sách. Nếu tạo mốc mới, lần lấy mẫu ấy tốn thêm một đơn vị. Trong cấu hình được thử, hai mươi ba đơn vị nhân với 0,01 cho ngân sách 0,23 trên mét. Khi hết ngân sách thiết bị vẫn có thể phát truy vấn dựa trên thông tin đã bảo vệ, nhưng khả năng thích nghi với vị trí mới giảm đi.

## 11. Belief điều chỉnh xác suất chọn đoạn Q đến đâu? · 8:30–10:00

Một mốc Z có thể phù hợp với nhiều nơi mà người dùng có thể đang ở. Để xem một đoạn Q có ích đến đâu, thiết bị xét từng vùng, ước lượng đoạn đó sẽ giúp lấy được những địa điểm nào và tính điểm trung bình theo xác suất của các vùng. Một đoạn phủ tốt vùng có xác suất cao thường sẽ được ưu tiên. Nhưng nếu cứ chọn chắc chắn đoạn có điểm cao nhất thì chỉ cần quan sát đoạn được gửi, nhà cung cấp có thể loại ngay nhiều giả thuyết khác.

Thiết kế ở đây giữ một thư viện đoạn khả thi chung khi cố định cùng lịch sử dùng để lập kế hoạch, kể cả các làn đường của đoạn đã chọn trước. Mọi đoạn trong thư viện đều có xác suất nền dương. Belief chỉ làm thay đổi xác suất rút một đoạn trong giới hạn cho phép.

Trong ví dụ trên hình, thiết bị ước lượng 75% khả năng người dùng ở vùng A. Đoạn thứ nhất phủ vùng này tốt hơn. Từ xác suất nền bằng nhau, quy tắc chọn cho đoạn ấy 55% cơ hội được gửi, còn đoạn kia vẫn có 45%. Mệnh đề ba chặn tỷ số xác suất chọn cùng một đoạn dưới hai belief bất kỳ. Đây là đại lượng ta có thể đem sang bước tính cho cả chuyến.

## 12. Cả chuỗi truy vấn giúp phân biệt hai quỹ đạo đến đâu? · 10:00–11:35

> Dừng một nhịp sau “ban đầu ngang nhau”. Đọc ý nghĩa của công thức, không đọc từng ký hiệu.

Đến lần chọn tiếp theo, nhà cung cấp đã biết những khung gửi trước đó. Vì vậy em xét xác suất của từng lần chọn khi đã biết lịch sử tương ứng, rồi nhân các tỷ số lại. Đây là quy tắc nhân xác suất có điều kiện, dùng được cả khi lần chọn sau phụ thuộc lần trước. Ngân sách cho những lần chọn sau nhỏ dần theo một lịch đã định. Các khung phát tiếp trong một đoạn dùng lại lựa chọn đầu đoạn. Cách phân bổ đó giữ được cận chung dù lúc khởi hành chưa biết chuyến đi dài bao lâu.

Có hai cách chặn cùng một quan sát. Cách thứ nhất đi theo lịch sử GPS đã bảo vệ rồi lấy hậu xử lý để sang Q. Cách thứ hai đi thẳng theo xác suất chọn các đoạn Q. Khi các giả thiết cùng thỏa, em dùng cận nhỏ hơn.

Giả sử sau khi đã biết bối cảnh và lịch công khai, người quan sát cân nhắc hai đường đi với xác suất ban đầu ngang nhau. Ở cấu hình ngân sách Q bằng một, cả chuỗi chỉ có thể nhân tỷ lệ cược giữa hai giả thuyết lên tối đa khoảng 2,44 lần. Theo Bayes, ngay cả khi thấy cả chuỗi, mức tin vào một trong hai tuyến vẫn chỉ lên tới khoảng 70,91%. Đây là cận suy luận cho hai giả thuyết đang xét. Nếu người quan sát vốn biết người dùng thường đi đường nào, tỷ lệ cược ban đầu đã khác. Khi đó phải thay xác suất ban đầu tương ứng vào công thức.

## 13. Thiết bị tìm lại được bao nhiêu địa điểm cần thiết? · 11:35–12:55

Về phía người dùng, em cần biết sau tất cả những lần gửi ấy, ứng dụng còn trả về được bao nhiêu đáp án đúng. Có thể hình dung người dùng đang tìm một nhà thuốc trên đường về. Có hai nơi gần như nhau nếu đo thẳng, nhưng để vào nơi bên kia dải phân cách phải đi vòng. Việc tìm ra nhà thuốc phù hợp phụ thuộc cả nơi nào có trong phản hồi và tiêu chí người dùng áp dụng trên thiết bị.

Chứng minh cho thấy việc ưu tiên đoạn có điểm cao làm tăng kỳ vọng của chính điểm lập kế hoạch ở cùng một trạng thái. Còn để đánh giá danh sách trả về, em lập đáp án chuẩn từ toàn bộ danh mục tại GPS thật. Trên hình, trong năm địa điểm đứng đầu, bộ nhớ đã nhận được B, C và E. Dùng cùng bộ lọc và thứ tự xếp hạng, thiết bị tìm lại đúng ba trong năm đáp án, cho Recall bằng 60%. Ứng dụng vẫn trả toàn bộ danh sách phù hợp đã xếp. Năm chỉ là độ sâu dùng để chấm. Vậy trên các chuyến thử, những địa điểm cần tìm thực sự xuất hiện trong phản hồi thường xuyên đến đâu?

## 14. Sáu phương pháp được chấm trên cùng chuyến đi · 12:55–14:10

Để trả lời, em cần biết tại cùng một giây xe thực sự ở đâu, mỗi phương pháp đã gửi gì và người dùng lẽ ra nhận được những địa điểm nào. Vì cần đồng bộ ba thứ ấy, em dựng chuyến bằng SUMO trên mạng đường có hướng ở Bắc Kinh, dùng danh mục tĩnh gồm 418 địa điểm. Trạng thái trạm sạc thay đổi theo thời gian là ví dụ đặt vấn đề, nằm ngoài phép thử này. Các nhóm tuyến được tách thành hai mươi nhóm huấn luyện, tám nhóm lựa chọn và hai mươi nhóm kiểm tra. Mỗi nhóm kiểm tra có hai chuyến, mỗi chuyến được đánh giá ba lần, cho 120 lượt trên mỗi phương pháp.

Ngoài ba phương pháp điều chỉnh từ bài báo, em dùng GPS thật để kiểm tra cách chấm và REM-Z để xem nếu gửi trực tiếp mốc đã bảo vệ thì kết quả thế nào. Bộ suy luận chỉ thấy dữ liệu mà phương pháp thực sự công bố. Ứng viên được chọn theo từng thước đo trên tập lựa chọn trước khi đánh giá trên tập kiểm tra. Khoảng tin cậy lấy mẫu lại theo nhóm tuyến vì nhiều lượt của cùng chuyến có liên hệ với nhau.

## 15. Nhìn cả chuỗi giúp định vị chính xác hơn tới đâu? · 14:10–15:40

> Đọc ngang hàng chèn truy vấn giả trước, rồi so hàng REM-Z và GeoI-BQ. Đơn vị của MAE là mét.

Em xin đọc hai chỗ trong bảng. Trước hết là phương pháp chèn truy vấn giả. Nếu chỉ nhìn một gói, bên quan sát đoán trúng trong bán kính một trăm mét khoảng 53% số mốc. Khi được dùng cả chuỗi để suy lại từng vị trí, tỷ lệ này gần 99%. Trong phép thử này, bộ suy luận dùng cả chuỗi tận dụng được thông tin mà một gói riêng lẻ không có. Đó chính là rủi ro mà ví dụ hai nhánh đường ở đầu bài đặt ra.

Tiếp theo, nếu gửi thẳng mốc REM-Z, sai số khi suy đường đã đi trung bình khoảng 339 mét. Với GeoI-BQ, bộ suy luận được chọn cho sai số khoảng 2,1 kilômét. Các hàng có dấu sao là bản điều chỉnh của ba phương pháp để cùng chạy được trên dữ liệu này.

Tỷ lệ rất thấp ở hàng cuối cũng cần đọc đúng mẫu số. Ở S1, lấy trọng tâm năm điểm Q đoán trúng 7 trong 3.720 mốc. Nếu dùng trung vị theo từng trục, cũng trên đúng các gói đó, có 18 lần trúng. Do đó mức 0,188% trong bảng mô tả kết quả của cách suy luận đã chọn trước. Chính vì có thể có một bộ suy luận tốt hơn nên phần chứng minh toàn phiên vẫn cần thiết.

## 16. Người quan sát xác định hai đầu chuyến ra sao? · 15:40–17:10

Vị trí đầu và cuối thường đáng quan tâm vì có thể gắn với nhà ở hoặc nơi làm việc. Ở S9 và S10, người quan sát biết mốc bắt đầu hoặc kết thúc và xem được cả chuỗi. Nếu gửi trực tiếp REM-Z thì bộ suy luận ở S10 đoán đúng điểm cuối trong bán kính một trăm mét ở 35% số lượt. Với GeoI-BQ, bộ suy luận đã chọn đoán trượt cả 120 lượt. Sai số trung bình khoảng 2,12 kilômét. Khi đổi tập chuyến hoặc cách suy luận, tỷ lệ có thể khác. S2 cũng thấp trong phép thử, nhưng đáp án ở đây là vị trí trung bình trong phút cuối, còn S10 lấy GPS tại đúng thời điểm kết thúc.

S6 cũng hỏi về đích, nhưng phải đoán trước khi xe đến nơi. Sau dấu hiệu rẽ, khi chọn giữa hai đích, người thấy GPS thật đoán đúng 100%, còn người chỉ thấy Q đúng khoảng 51%. Với S4, dữ liệu cho biết hai chuyến có cùng nhóm tuyến. Muốn kiểm tra nhận diện người hoặc xe thật cần nhãn riêng cho từng đối tượng. Với S7, đổi nhu cầu trên máy giữ nguyên gói gửi đi, nhưng một hành trình ghé bệnh viện vẫn có thể gợi ý người dùng đang tìm gì.

## 17. Chất lượng tìm địa điểm và chi phí truy vấn · 17:10–18:40

Ở phía dịch vụ, em cho người dùng bốn cách tìm địa điểm trên cùng danh mục. Họ có thể chọn nơi gần nhất, đến nhanh nhất, trong một bán kính hoặc ít phải đi vòng nhất. Khi tích lũy kết quả suốt phiên, GeoI-BQ tìm lại trung bình khoảng 99,6% đáp án tham chiếu. Cận dưới của khoảng tin cậy vẫn trên 99,2%. Kết quả thấp hơn các bản điều chỉnh từ ba bài báo khoảng 0,4 điểm phần trăm.

Điều giúp hiểu con số rất cao này là ngay khung đầu, thiết bị đã lấy về khoảng 91% danh mục. Trong mười phút, GeoI-BQ gửi tổng cộng 155 tọa độ, so với 31 nếu mỗi nhịp chỉ gửi một mốc REM-Z. Hệ thống đã trả chi phí truy hồi để đổi lấy vùng phủ rộng, rồi bộ nhớ giúp tái sử dụng những kết quả ấy cho nhu cầu sau.

Trong thử nghiệm nội bộ, ngay cả cách chọn đoạn chỉ dựa trên thông tin công khai cũng đạt khoảng 99,71%. Trên bản đồ này, người dùng vẫn nhận được danh sách tốt. Để đo phần lợi ích riêng của belief, em muốn thử với danh mục lớn hơn hoặc thay đổi thường xuyên hơn.

## 18. Đóng góp và hướng kiểm chứng tiếp theo · 18:40–19:30

Trở lại ví dụ tìm trạm sạc, điều em quan tâm là sau nhiều lần hỏi, nhà cung cấp có thể suy ra bao nhiêu về cả hành trình. Luận văn hệ thống hóa những gì bên quan sát thấy và muốn suy ra, rồi xây dựng cơ chế Geo-I có cận cho cả chuỗi truy vấn. Trên những chuyến đã thử, bên quan sát khó định vị hơn, còn người dùng vẫn tìm lại được phần lớn địa điểm cần thiết. Bước tiếp theo em muốn thử với bộ suy luận có thêm thông tin phụ và với danh mục thay đổi theo thời gian. Em xin cảm ơn quý thầy cô và xin tiếp nhận câu hỏi của hội đồng.

---

## Khi tập có nguy cơ quá giờ

- **Nếu tới trang chiếu 12 sau 10:30**, vẫn giữ cả lập luận Bayes. Sang trang chiếu 13, bỏ ví dụ nhà thuốc bên kia dải phân cách và bắt đầu ở câu “Chứng minh cho thấy…”. Tiết kiệm khoảng 20–25 giây.
- **Nếu tới trang chiếu 16 sau 16:15**, trình bày đoạn đầu, kết thúc bằng một câu “Các tình huống mở rộng cần dữ liệu riêng, em xin trao đổi khi hội đồng quan tâm”, rồi sang trang chiếu 17. Tiết kiệm khoảng 30–40 giây.
- **19:30–20:00** là khoảng đệm. Kết ở lời cảm ơn trên trang chiếu 18. Các trang sau để mở khi có câu hỏi.

## Khi hội đồng hỏi · Ngoài 20 phút

| Trang dự phòng | Câu hỏi có thể gặp | Cách trả lời ngắn |
|---|---|---|
| 19 | Tại sao lấy giá trị nhỏ hơn của hai cận? 0,23 có bắt buộc không? | Hai cận đều giới hạn tỷ số xác suất của cùng chuỗi quan sát dưới cùng hai quỹ đạo. Cận chặt hơn vẫn đúng khi cả hai nhóm giả thiết đều thỏa. 0,23 trên mét là kết quả của 23 đơn vị, mỗi đơn vị 0,01 trên mét, trong cấu hình tham chiếu. Bộ đếm phải theo suốt phiên. Nếu giờ kết thúc tự tiết lộ tuyến hoặc hai phiên được liên kết, cần xét lại bối cảnh và phép hợp thành. |
| 20 | Có thể kết luận người quan sát không bao giờ đoán trúng điểm cuối không? | Với cách suy luận chọn trước, ở S10 có 0 lần trúng trong 120 lượt của 20 nhóm tuyến. Con số ấy mô tả mẫu đã chấm. Một bên có thông tin khác hoặc dữ liệu ở địa bàn khác có thể đạt tỷ lệ cao hơn. |
| 21 | S5 và S6 đều đo tương lai, sao kết luận khác nhau? | Ở S5, ngay cả khi thấy GPS thật, độ chính xác chọn nhánh cũng chỉ ở mức 50% trong phép thử hai nhánh. Ở S6 sau rẽ, GPS thật phân biệt được hai đích với 100%, còn GeoI-BQ đạt 50,83%. Với S8, nếu người đi cùng công bố GPS và đang ở sát người dùng thì có thêm một kênh định vị ngoài dữ liệu Q. |
| 22 | Nếu chỉ dùng thông tin công khai đã đạt Recall cao hơn, vì sao cần belief? | Belief cho phép điều chỉnh việc truy hồi theo vùng có khả năng chứa người dùng trong ngân sách cho phép. Định lý cho biết mức cải thiện của điểm dùng để chọn đoạn. Trên danh mục tĩnh này, bản công khai đạt 99,711% so với 99,595% của bản có belief. Thí nghiệm chưa chứng tỏ lợi ích tăng thêm về Recall của việc điều chỉnh đó. |
| 23 | Tại sao vài thước đo của bài gốc ghi N/A? | Mỗi phép đo đòi hỏi đúng đầu ra và đầu vào. Thước đo chênh lệch chi phí đường đi ở công thức 13 cho 47,44 m với TransProtect điều chỉnh và 688,65 m với REM-Z trên các trường hợp đủ điều kiện. GeoI-BQ gửi một tập tọa độ, nên không có một tọa độ báo cáo duy nhất để thay trực tiếp vào cùng công thức. |

**Nghiên cứu ở trang chiếu 3.** [12] de Montjoye và cộng sự (2013), [Unique in the Crowd: The privacy bounds of human mobility](https://doi.org/10.1038/srep01376). Nhóm tác giả khảo sát 15 tháng dữ liệu di động, ghi thời gian theo giờ và vị trí theo trạm phát sóng. 95% là tỷ lệ dấu vết có thể phân biệt duy nhất trong tập dữ liệu. Để gắn một dấu vết với danh tính thật cần thêm thông tin bên ngoài.

**Nguồn để ôn.** Khung bốn mục tiêu và mười kịch bản ở Chương 1, đầu ra của từng công trình ở Chương 2. Công thức và điều kiện của các cận ở Chương 3, đặc biệt trang in 25–26. Hình bản đồ ở trang chiếu 9 dùng chuyến mô phỏng *cache-046_day7* minh họa trong bài báo, theo sáu mốc của ba phút đầu. Kết quả chính ở Chương 4, trang in 39–40. Thí nghiệm so với cách chọn đoạn hoàn toàn công khai ở trang in 49.

## Điểm mới của GeoI-BQ · Trang chiếu dự phòng 24

### EV Querying đã kết hợp Geo-I với điểm giả và xử lý cục bộ. Luận văn đóng góp thêm điều gì?

Đúng là Atmaca và cộng sự đã kết hợp ba ý đó khi tìm trạm sạc. Trong luận văn, em xét trường hợp thiết bị liên tục chọn nơi hỏi dịch vụ dựa trên những gì nó đã biết về hành trình. Khi đó, ngay cả cách chọn truy vấn cũng có thể tiết lộ thông tin. Vì vậy, em cần giải thích cả cách chọn lẫn mức tiết lộ sau nhiều lần chọn.

**Cách chọn.** Với cùng lịch sử công khai, thiết bị giữ cùng tập đoạn khả thi. Belief chỉ thay đổi xác suất chọn từng đoạn. Thiết bị lấy điểm chuẩn hóa của mỗi đoạn trừ đi điểm trung bình theo phân phối nền công khai. Ngân sách từng lần chọn giới hạn mức điều chỉnh xác suất theo hiệu này.

**Điều chứng minh được.** Một cận đi từ các lần dùng GPS, cận kia đi từ các lần chọn đoạn. Nếu cả hai cùng áp dụng cho một chuỗi quan sát, ta lấy cận chặt hơn. Với dịch vụ, luận văn nêu điều kiện để chuyển từ điểm dùng khi lập kế hoạch sang chất lượng danh sách địa điểm thực nhận. Điểm lập kế hoạch tăng chưa đủ để kết luận Recall tăng.

**Cách đối chiếu.** Các phương pháp có thể gửi số gói và số điểm khác nhau. Em cố định hành trình, thời gian quan sát và mục tiêu suy luận. Sau đó em đo sai số định vị, kiểm tra danh sách POI trả về và tính cả chi phí của các gói chèn thêm.

### Các công trình cần phân biệt khi phản biện

EV Querying (2024) [4] là tiền lệ về truy vấn trạm sạc. CPCROK (2025) [5] xét khả năng liên kết các lần phát tín hiệu của cùng một xe. DP-FETC (2025) [6] phát hành quỹ đạo tổng hợp sau chuyến đi.

PTPPM [7] xét mạng đường, tương quan và ngân sách riêng tư. Bản tiền công bố ra năm 2025, bản tạp chí năm 2026. SoK (2024) [8] phân biệt bảo vệ một điểm, một quỹ đạo và một người dùng. Geo-I của Andrés và cộng sự (2013) [9] là nền tảng cho bất đẳng thức ở trang chiếu 6.

**Đối chiếu luận văn.** Chương 2, mục 2.1 về Geo-I, mục 2.2–2.5 và Bảng 2.1 về các công trình. Trang chiếu 5 mô tả cơ chế gốc [1]–[3]. Trang chiếu 14 dùng các bản điều chỉnh có dấu sao. TransProtect dùng Markov, Semantic Correlation dùng dữ liệu POI công khai và chuyển động học từ tập huấn luyện, còn Fake-query Insertion dùng mạng đường và lịch sử.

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
