# Lời trình bày bảo vệ luận văn của Ngô Minh Hạnh

**Bài nói từ trang 1 đến 15.** Mục tiêu kết thúc ở **19:30**, dành 30 giây cuối cho các lần dừng hoặc chuyển trang lâu hơn dự kiến. Bấm giờ khi bắt đầu chào hội đồng. Giọng đọc thử tiếng Việt đọc riêng phần lời trong **17 phút 34 giây**. Từ đó đến mốc 19:30 còn gần hai phút để chỉ bản đồ, cho hội đồng đọc bảng và ngắt ở các kết quả chính. Các dòng trích dẫn là chỉ dẫn khi tập.

| Khi đồng hồ đến | Nên đang ở |
|---|---|
| 4:05 | Trang 5, sơ đồ thiết bị và máy chủ |
| 7:00 | Trang 7, bắt đầu chứng minh |
| 10:00 | Trang 9, ghép bằng chứng trong cả phiên |
| 12:55 | Trang 11, bắt đầu thực nghiệm |
| 17:10 | Trang 14, chất lượng dịch vụ và chi phí |
| 18:40 | Trang 15, kết luận |

## 1. Mở đầu · 0:00–0:35

Kính thưa quý thầy cô trong hội đồng, em là Ngô Minh Hạnh. Em xin trình bày luận văn về bảo vệ tính riêng tư của quỹ đạo khi người dùng tìm địa điểm trong lúc di chuyển. Câu hỏi em theo đuổi là khi một ứng dụng đã làm mờ từng lần hỏi vị trí, nhà cung cấp còn có thể biết thêm bao nhiêu nếu lưu lại cả chuyến? Em xin bắt đầu bằng một tình huống rất quen thuộc.

## 2. Một lượt tìm nhà thuốc để lộ gì về đường đi? · 0:35–1:45

> Chỉ chỗ hai tuyến còn đi chung rồi lần theo từng nhánh.

Giả sử một người đang di chuyển và mở ứng dụng để tìm nhà thuốc. Ở lượt hỏi đầu, hai đường đi trên hình đều qua cùng khu vực. Nếu nhà cung cấp chỉ thấy một tọa độ đã làm mờ ở đó, họ có lý do để cân nhắc cả hai đường. Nhưng vài chục giây sau lại có một lượt hỏi khác. Bây giờ họ biết thứ tự, biết khoảng thời gian giữa hai lượt, và trên bản đồ chỉ có một số đoạn đường đi được trong khoảng thời gian ấy. Một tuyến có thể trở nên hợp lý hơn tuyến kia.

Điều đáng quan tâm là nhà cung cấp có thể quay lại đánh giá cả vị trí của lượt đầu sau khi thấy lượt thứ hai. Nếu tuyến đi lặp lại và thường kết thúc gần một bệnh viện, những lần tìm kiếm vốn rất bình thường còn có thể gợi ra thói quen riêng. Vì vậy em chọn cả chuỗi trao đổi của một chuyến làm đơn vị phân tích. Em gọi chuỗi mà máy chủ quan sát được là transcript.

## 3. Bốn mục tiêu bảo vệ dẫn đến mười kịch bản · 1:45–2:55

Có bốn loại thông tin người dùng có thể muốn giữ riêng. Đó là vị trí và quỹ đạo, danh tính người hoặc phương tiện, phần đường sắp đi và nội dung thật sự muốn tìm. Để đánh giá một cơ chế, em phải thu hẹp từng mục tiêu thành câu hỏi cụ thể. Người quan sát có những dữ liệu nào, vào thời điểm nào, và đáp án nào cho phép mình kiểm tra suy luận của họ?

Với S1, người quan sát nhận một gói và đoán vị trí lúc gửi. S3 cho họ xem cả chuyến rồi mới tái dựng từng vị trí. S9 và S10 hỏi nơi xuất phát và kết thúc. Riêng S2 hỏi về nơi dừng, và phép thử dùng vị trí trung bình trong phút cuối làm đại diện. Đây là năm tình huống chính vì đều đối chiếu được với tọa độ thật. Cùng một cách đặt câu hỏi đưa đến các tình huống còn lại, chẳng hạn nếu được xem thêm dữ liệu của người đi cùng thì việc định vị có dễ hơn không.

## 4. Cùng một hành trình, máy chủ thấy ba dạng dữ liệu · 2:55–4:05

Ba công trình được dùng làm đối chứng đều bảo vệ truy vấn khi di chuyển, nhưng máy chủ nhận được ba dạng dữ liệu. TransProtect công bố một tọa độ thay thế. Phương pháp dựa trên tương quan ngữ nghĩa gửi vị trí thật cùng các điểm giả. Còn phương pháp thứ ba chèn thêm những lượt gửi mà cả gói đều là giả.

Giả sử ta đánh giá bằng câu hỏi người quan sát có chỉ đúng điểm thật trong gói hay không. Câu hỏi ấy dùng được khi biết chắc trong gói có điểm thật. Đến một gói toàn điểm giả, người quan sát vẫn có thể ước lượng khá đúng người dùng đang ở khu nào, nhưng thước đo vừa rồi lại không ghi nhận được điều đó. Vì thế em giữ cùng một mục tiêu cho cả ba phương pháp. Hãy dùng đúng dữ liệu mình quan sát được để đoán ra một tọa độ, rồi chấm khoảng cách tới GPS. Những thước đo riêng của bài gốc vẫn có chỗ khi đầu ra và dữ liệu đủ điều kiện để tính.

## 5. Từ GPS trên thiết bị đến danh sách địa điểm · 4:05–5:35

> Đi theo nhánh trên của sơ đồ từ trái sang phải. Đến máy chủ, quay về nhánh nhận và xếp hạng trên thiết bị.

Ở đây em tách hai việc dễ nhầm. Việc thứ nhất là kiểm soát việc dùng GPS để tạo dữ liệu gửi ra ngoài. Khi lịch và ngân sách cho phép, thiết bị tạo hoặc cập nhật một mốc trên mạng đường, ký hiệu là Z. Từ lịch sử các mốc ấy và một mô hình di chuyển, thiết bị ước lượng xác suất người dùng có thể ở từng vùng. Em gọi cả phân phối đó là belief.

Việc thứ hai là chọn nơi để hỏi máy chủ. Mỗi phương án là một đoạn gồm ba khung truy vấn. Mỗi khung có năm tọa độ Q. Thiết bị rút thăm một đoạn rồi gửi lần lượt các khung cách nhau hai mươi giây. Tại mỗi tọa độ, máy chủ nhận cùng yêu cầu tìm sáu loại địa điểm, tối đa sáu mươi kết quả mỗi loại. Vì thế dù người dùng đang tìm nhà thuốc hay quan tâm tới một loại khác, trường nội dung gửi đi vẫn giống nhau.

Khi có phản hồi, thiết bị gộp các địa điểm trùng nhau rồi mới dùng GPS hiện tại và nhu cầu thật để lọc, sắp xếp danh sách. Như vậy Z nằm bên trong lớp bảo vệ, còn những tọa độ nhà cung cấp thực sự thấy là Q.

## 6. Ba phút đầu của một chuyến có nhiều lần rẽ · 5:35–7:00

> Chỉ bản đồ toàn khu vực trước, sau đó chỉ hình phóng lớn và các cột 0, 20, 40, 60, 180 giây.

Đây là một chuyến lấy từ mô phỏng trên mạng đường. Hai hình dùng hai tỷ lệ vì các điểm truy vấn trải khá rộng, trong khi quãng xe đi trong ba phút chỉ chiếm một phần nhỏ của bản đồ. Bên trái cho thấy phạm vi các điểm Q được gửi. Bên phải là phần phóng lớn để hội đồng nhìn được đường đi của xe và các mốc Z trên thiết bị. Máy chủ không có phần nhìn bên phải này.

Ở đầu chuyến, thiết bị đọc GPS cho lớp bảo vệ, tạo mốc đầu và chọn cả đoạn. Khung đầu tiên đem về 381 địa điểm khác nhau. Đến giây hai mươi và bốn mươi, xe vẫn đi, khung thứ hai và thứ ba vẫn được gửi, nhưng lớp bảo vệ không đọc lại GPS hay thử đổi mốc tại hai nhịp ấy.

Đến giây sáu mươi mới có lần kiểm tra tiếp theo. Trong chuyến này kết quả dẫn tới một mốc mới và một đoạn truy vấn mới. Bộ nhớ khi đó có 384 địa điểm, đến giây 180 có 415. Qua ví dụ này có thể thấy vì sao em phải tính riêng lần đọc GPS, lần chọn đoạn và lần phát một khung đã chọn.

## 7. Tạo mốc và kiểm tra giữ mốc đều dùng ngân sách · 7:00–8:30

Geo-I đặt một yêu cầu cụ thể. Nếu hai vị trí thật gần nhau, xác suất sinh ra cùng một mốc cũng chỉ được chênh nhau trong một giới hạn. Mệnh đề đầu tiên kiểm tra điều đó khi mốc phải nằm trên mạng đường. REM cho mọi trạng thái trong tập đường công khai một trọng số giảm theo khoảng cách tới GPS rồi lấy mẫu theo trọng số ấy. Bất đẳng thức tam giác chặn được mức thay đổi của từng trọng số. Cũng lập luận đó chặn được mức thay đổi của tổng trọng số dùng để chuẩn hóa. Nhân hai hệ số cho ra đúng cận Geo-I ở trên slide.

Mệnh đề hai xử lý những lần sau. Quyết định giữ hay đổi mốc cũng dùng GPS vì nó kiểm tra xe đã cách mốc cũ bao xa. Thiết bị thêm nhiễu vào khoảng cách trước khi so với ngưỡng. Mỗi lần kiểm tra tốn một đơn vị ngân sách. Nếu tạo mốc mới, lần lấy mẫu ấy tốn thêm một đơn vị. Trong cấu hình được thử, hai mươi ba đơn vị nhân với 0,01 cho ngân sách 0,23 trên mét. Khi hết ngân sách thiết bị vẫn có thể phát truy vấn dựa trên thông tin đã bảo vệ, nhưng khả năng thích nghi với vị trí mới giảm đi.

## 8. Belief điều chỉnh xác suất chọn đoạn Q đến đâu? · 8:30–10:00

Một mốc Z có thể phù hợp với nhiều nơi mà người dùng có thể đang ở. Để xem một đoạn Q có ích đến đâu, thiết bị xét từng vùng, ước lượng đoạn đó sẽ giúp lấy được những địa điểm nào và tính điểm trung bình theo xác suất của các vùng. Một đoạn phủ tốt vùng có xác suất cao thường sẽ được ưu tiên. Nhưng nếu cứ chọn chắc chắn đoạn có điểm cao nhất thì chỉ cần quan sát đoạn được gửi, nhà cung cấp có thể loại ngay nhiều giả thuyết khác.

Thiết kế ở đây giữ một thư viện đoạn khả thi chung khi cố định cùng lịch sử dùng để lập kế hoạch, kể cả các làn đường của đoạn đã chọn trước. Mọi đoạn trong thư viện đều có xác suất nền dương. Belief chỉ làm thay đổi xác suất rút một đoạn trong giới hạn cho phép.

Trong ví dụ trên hình, thiết bị ước lượng 75% khả năng người dùng ở vùng A. Đoạn thứ nhất phủ vùng này tốt hơn. Từ xác suất nền bằng nhau, quy tắc chọn cho đoạn ấy 55% cơ hội được gửi, còn đoạn kia vẫn có 45%. Mệnh đề ba chặn tỷ số xác suất chọn cùng một đoạn dưới hai belief bất kỳ. Đây là đại lượng ta có thể đem sang bước tính cho cả chuyến.

## 9. Cả chuỗi truy vấn giúp phân biệt hai quỹ đạo đến đâu? · 10:00–11:35

> Dừng một nhịp sau “ban đầu ngang nhau”. Đọc ý nghĩa của công thức, không đọc từng ký hiệu.

Đến lần chọn tiếp theo, nhà cung cấp đã biết những khung gửi trước đó. Vì vậy em xét xác suất của từng lần chọn khi đã biết lịch sử tương ứng, rồi nhân các tỷ số lại. Đây là quy tắc nhân xác suất có điều kiện, dùng được cả khi lần chọn sau phụ thuộc lần trước. Ngân sách cho những lần chọn sau nhỏ dần theo một lịch đã định. Các khung phát tiếp trong một đoạn dùng lại lựa chọn đầu đoạn. Cách phân bổ đó giữ được cận chung dù lúc khởi hành chưa biết chuyến đi dài bao lâu.

Có hai cách chặn cùng một quan sát. Cách thứ nhất đi theo lịch sử GPS đã bảo vệ rồi lấy hậu xử lý để sang Q. Cách thứ hai đi thẳng theo xác suất chọn các đoạn Q. Khi các giả thiết cùng thỏa, em dùng cận nhỏ hơn.

Giả sử sau khi đã biết bối cảnh và lịch công khai, người quan sát cân nhắc hai đường đi với xác suất ban đầu ngang nhau. Ở cấu hình ngân sách Q bằng một, cả chuỗi chỉ có thể nhân tỷ lệ cược giữa hai giả thuyết lên tối đa khoảng 2,44 lần. Theo Bayes, ngay cả khi thấy cả chuỗi, mức tin vào một trong hai tuyến vẫn chỉ lên tới khoảng 70,91%. Đây là cận suy luận cho hai giả thuyết đang xét. Nếu người quan sát vốn biết người dùng thường đi đường nào, tỷ lệ cược ban đầu đã khác. Khi đó phải thay xác suất ban đầu tương ứng vào công thức.

## 10. Thiết bị tìm lại được bao nhiêu địa điểm cần thiết? · 11:35–12:55

Về phía người dùng, em cần biết sau tất cả những lần gửi ấy, ứng dụng còn trả về được bao nhiêu đáp án đúng. Có thể hình dung người dùng đang tìm một nhà thuốc trên đường về. Có hai nơi gần như nhau nếu đo thẳng, nhưng để vào nơi bên kia dải phân cách phải đi vòng. Việc tìm ra nhà thuốc phù hợp phụ thuộc cả nơi nào có trong phản hồi và tiêu chí người dùng áp dụng trên thiết bị.

Chứng minh cho thấy việc ưu tiên đoạn có điểm cao làm tăng kỳ vọng của chính điểm lập kế hoạch ở cùng một trạng thái. Còn để đánh giá danh sách trả về, em lập đáp án chuẩn từ toàn bộ danh mục tại GPS thật. Trên hình, trong năm địa điểm đứng đầu, bộ nhớ đã nhận được B, C và E. Dùng cùng bộ lọc và thứ tự xếp hạng, thiết bị tìm lại đúng ba trong năm đáp án, cho Recall bằng 60%. Ứng dụng vẫn trả toàn bộ danh sách phù hợp đã xếp. Năm chỉ là độ sâu dùng để chấm. Vậy trên các chuyến thử, những địa điểm cần tìm thực sự xuất hiện trong phản hồi thường xuyên đến đâu?

## 11. Sáu phương pháp được chấm trên cùng chuyến đi · 12:55–14:10

Để trả lời, em cần biết tại cùng một giây xe thực sự ở đâu, mỗi phương pháp đã gửi gì và người dùng lẽ ra nhận được những địa điểm nào. Vì cần đồng bộ ba thứ ấy, em dựng chuyến bằng SUMO trên mạng đường có hướng ở Bắc Kinh, dùng danh mục cố định gồm 418 địa điểm. Các nhóm tuyến được tách thành hai mươi nhóm huấn luyện, tám nhóm lựa chọn và hai mươi nhóm kiểm tra. Mỗi nhóm kiểm tra có hai chuyến, mỗi chuyến được đánh giá ba lần, cho 120 lượt trên mỗi phương pháp.

Ngoài ba phương pháp điều chỉnh từ bài báo, em dùng GPS thật để kiểm tra cách chấm và REM-Z để xem nếu gửi trực tiếp mốc đã bảo vệ thì kết quả thế nào. Bộ suy luận chỉ thấy dữ liệu mà phương pháp thực sự công bố. Ứng viên được chọn theo từng thước đo trên tập lựa chọn trước khi đánh giá trên tập kiểm tra. Khoảng tin cậy lấy mẫu lại theo nhóm tuyến vì nhiều lượt của cùng chuyến có liên hệ với nhau.

## 12. Nhìn cả chuỗi giúp định vị chính xác hơn tới đâu? · 14:10–15:40

> Đọc ngang hàng chèn truy vấn giả trước, rồi so hàng REM-Z và GeoI-BQ. Đơn vị của MAE là mét.

Em xin đọc hai chỗ trong bảng. Trước hết là phương pháp chèn truy vấn giả. Nếu chỉ nhìn một gói, bên quan sát đoán trúng trong bán kính một trăm mét khoảng 53% số mốc. Khi được dùng cả chuỗi để suy lại từng vị trí, tỷ lệ này gần 99%. Trong phép thử này, bộ suy luận dùng cả chuỗi tận dụng được thông tin mà một gói riêng lẻ không có. Đó chính là rủi ro mà ví dụ hai nhánh đường ở đầu bài đặt ra.

Tiếp theo, nếu gửi thẳng mốc REM-Z, sai số khi suy đường đã đi trung bình khoảng 339 mét. Với GeoI-BQ, bộ suy luận được chọn cho sai số khoảng 2,1 kilômét. Các hàng có dấu sao là bản điều chỉnh của ba phương pháp để cùng chạy được trên dữ liệu này.

Tỷ lệ rất thấp ở hàng cuối cũng cần đọc đúng mẫu số. Ở S1, lấy trọng tâm năm điểm Q đoán trúng 7 trong 3.720 mốc. Nếu dùng trung vị theo từng trục, cũng trên đúng các gói đó, có 18 lần trúng. Do đó mức 0,188% trong bảng mô tả kết quả của cách suy luận đã chọn trước. Chính vì có thể có một bộ suy luận tốt hơn nên phần chứng minh toàn phiên vẫn cần thiết.

## 13. Người quan sát xác định hai đầu chuyến ra sao? · 15:40–17:10

Vị trí đầu và cuối thường đáng quan tâm vì có thể gắn với nhà ở hoặc nơi làm việc. Ở S9 và S10, người quan sát biết mốc bắt đầu hoặc kết thúc và xem được cả chuỗi. Nếu gửi trực tiếp REM-Z thì bộ suy luận ở S10 đoán đúng điểm cuối trong bán kính một trăm mét ở 35% số lượt. Với GeoI-BQ, bộ suy luận đã chọn đoán trượt cả 120 lượt. Sai số trung bình khoảng 2,12 kilômét. Khi đổi tập chuyến hoặc cách suy luận, tỷ lệ có thể khác. S2 cũng thấp trong phép thử, nhưng đáp án ở đây là vị trí trung bình trong phút cuối, còn S10 lấy GPS tại đúng thời điểm kết thúc.

S6 cũng hỏi về đích, nhưng phải đoán trước khi xe đến nơi. Sau dấu hiệu rẽ, khi chọn giữa hai đích, người thấy GPS thật đoán đúng 100%, còn người chỉ thấy Q đúng khoảng 51%. Với S4, dữ liệu cho biết hai chuyến có cùng nhóm tuyến. Muốn kiểm tra nhận diện người hoặc xe thật cần nhãn riêng cho từng đối tượng. Với S7, đổi nhu cầu trên máy giữ nguyên gói gửi đi, nhưng một hành trình ghé bệnh viện vẫn có thể gợi ý người dùng đang tìm gì.

## 14. Chất lượng tìm địa điểm và chi phí truy vấn · 17:10–18:40

Ở phía dịch vụ, em cho người dùng bốn cách tìm địa điểm trên cùng danh mục. Họ có thể chọn nơi gần nhất, đến nhanh nhất, trong một bán kính hoặc ít phải đi vòng nhất. Khi tích lũy kết quả suốt phiên, GeoI-BQ tìm lại trung bình khoảng 99,6% đáp án tham chiếu. Cận dưới của khoảng tin cậy vẫn trên 99,2%. Kết quả thấp hơn các bản điều chỉnh từ ba bài báo khoảng 0,4 điểm phần trăm.

Điều giúp hiểu con số rất cao này là ngay khung đầu, thiết bị đã lấy về khoảng 91% danh mục. Trong mười phút, GeoI-BQ gửi tổng cộng 155 tọa độ, so với 31 nếu mỗi nhịp chỉ gửi một mốc REM-Z. Hệ thống đã trả chi phí truy hồi để đổi lấy vùng phủ rộng, rồi bộ nhớ giúp tái sử dụng những kết quả ấy cho nhu cầu sau.

Trong thử nghiệm nội bộ, ngay cả cách chọn đoạn chỉ dựa trên thông tin công khai cũng đạt khoảng 99,71%. Trên bản đồ này, người dùng vẫn nhận được danh sách tốt. Để đo phần lợi ích riêng của belief, em muốn thử với danh mục lớn hơn hoặc thay đổi thường xuyên hơn.

## 15. Đóng góp và hướng kiểm chứng tiếp theo · 18:40–19:30

Trở lại ví dụ tìm nhà thuốc, điều em muốn nhấn mạnh là ta có thể đặt câu hỏi riêng tư cho cả hành trình. Luận văn hệ thống hóa những gì bên quan sát thấy và muốn suy ra, rồi xây dựng cơ chế Geo-I có cận cho cả chuỗi truy vấn. Trên những chuyến đã thử, bên quan sát khó định vị hơn, còn người dùng vẫn tìm lại được phần lớn địa điểm cần thiết. Bước tiếp theo em muốn thử với bộ suy luận có thêm thông tin phụ và với danh mục thay đổi theo thời gian. Em xin cảm ơn quý thầy cô và xin tiếp nhận câu hỏi của hội đồng.

---

## Khi tập có nguy cơ quá giờ

- **Nếu tới trang 9 sau 10:30**, vẫn giữ cả lập luận Bayes. Sang trang 10, bỏ ví dụ nhà thuốc bên kia dải phân cách và bắt đầu ở câu “Chứng minh cho thấy…”. Tiết kiệm khoảng 20–25 giây.
- **Nếu tới trang 13 sau 16:15**, trình bày đoạn đầu, kết thúc bằng một câu “Các tình huống mở rộng cần dữ liệu riêng, em xin trao đổi khi hội đồng quan tâm”, rồi sang trang 14. Tiết kiệm khoảng 30–40 giây.
- **19:30–20:00** là khoảng đệm. Kết ở lời cảm ơn trên trang 15. Các trang sau để mở khi có câu hỏi.

## Khi hội đồng hỏi · Ngoài 20 phút

| Trang dự phòng | Câu hỏi có thể gặp | Cách trả lời ngắn |
|---|---|---|
| 16 | Tại sao lấy giá trị nhỏ hơn của hai cận? 0,23 có bắt buộc không? | Hai cận đều giới hạn tỷ số xác suất của cùng chuỗi quan sát dưới cùng hai quỹ đạo. Cận chặt hơn vẫn đúng khi cả hai nhóm giả thiết đều thỏa. 0,23 trên mét là kết quả của 23 đơn vị, mỗi đơn vị 0,01 trên mét, trong cấu hình tham chiếu. Bộ đếm phải theo suốt phiên. Nếu giờ kết thúc tự tiết lộ tuyến hoặc hai phiên được liên kết, cần xét lại bối cảnh và phép hợp thành. |
| 17 | Có thể kết luận người quan sát không bao giờ đoán trúng điểm cuối không? | Với cách suy luận chọn trước, ở S10 có 0 lần trúng trong 120 lượt của 20 nhóm tuyến. Con số ấy mô tả mẫu đã chấm. Một bên có thông tin khác hoặc dữ liệu ở địa bàn khác có thể đạt tỷ lệ cao hơn. |
| 18 | S5 và S6 đều đo tương lai, sao kết luận khác nhau? | Ở S5, ngay cả khi thấy GPS thật, độ chính xác chọn nhánh cũng chỉ ở mức 50% trong phép thử hai nhánh. Ở S6 sau rẽ, GPS thật phân biệt được hai đích với 100%, còn GeoI-BQ đạt 50,83%. Với S8, nếu người đi cùng công bố GPS và đang ở sát người dùng thì có thêm một kênh định vị ngoài dữ liệu Q. |
| 19 | Nếu chỉ dùng thông tin công khai đã đạt Recall cao hơn, vì sao cần belief? | Belief cho phép điều chỉnh việc truy hồi theo vùng có khả năng chứa người dùng trong ngân sách cho phép. Định lý cho biết mức cải thiện của điểm dùng để chọn đoạn. Trên danh mục tĩnh này, bản công khai đạt 99,711% so với 99,595% của bản có belief. Thí nghiệm chưa chứng tỏ lợi ích tăng thêm về Recall của việc điều chỉnh đó. |
| 20 | Tại sao vài thước đo của bài gốc ghi N/A? | Mỗi phép đo đòi hỏi đúng đầu ra và đầu vào. Thước đo chênh lệch chi phí đường đi ở công thức 13 cho 47,44 m với TransProtect điều chỉnh và 688,65 m với REM-Z trên các trường hợp đủ điều kiện. GeoI-BQ gửi một tập tọa độ, nên không có một tọa độ báo cáo duy nhất để thay trực tiếp vào cùng công thức. |

**Nguồn để ôn.** Khung bốn mục tiêu và mười kịch bản ở Chương 1, đầu ra của từng công trình ở Chương 2. Công thức và điều kiện của các cận ở Chương 3, đặc biệt trang in 25–26. Hình bản đồ ở trang chiếu 6 dùng chuyến mô phỏng *cache-046_day7* minh họa trong bài báo, theo sáu mốc của ba phút đầu. Kết quả chính ở Chương 4, trang in 39–40. Thí nghiệm so với cách chọn đoạn hoàn toàn công khai ở trang in 49.
