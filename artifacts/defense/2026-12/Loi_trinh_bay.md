# Lời trình bày bảo vệ luận văn

Ngô Minh Hạnh · Tháng 12 năm 2026

Bài nói kết thúc ở trang 12, sau 20 phút. Dùng trang 13–16 khi hội đồng hỏi về giả thiết của định lý, số liệu theo tình huống hoặc chất lượng dịch vụ.

## 1. Bảo vệ tính riêng tư về quỹ đạo

**0:00–0:35**

Kính thưa hội đồng, em xin trình bày luận văn về bảo vệ quỹ đạo khi sử dụng dịch vụ vị trí. Câu hỏi xuyên suốt là nếu nhà cung cấp lưu cả chuyến, các truy vấn có thể giúp họ phân biệt hai đường đi thật đến mức nào? Em sẽ đi từ ví dụ tìm địa điểm đến cơ chế, chứng minh và thực nghiệm.

*Nguồn đối chiếu.* Luận văn, Chương 1, mục tiêu và phạm vi nghiên cứu.

## 2. Từ một lần tìm nhà thuốc đến cả đường đi

**0:35–2:00**

Từng lượt hỏi riêng có thể mơ hồ. Khi ghép lại, bên quan sát có thêm hướng đi, nhịp di chuyển và điểm đầu cuối. Đây là lý do em chọn đơn vị phân tích là một phiên.

Nhìn từ phía người dùng, tọa độ giả gần GPS cũng chưa đủ. Nhà thuốc ở bên kia cầu có thể rất gần theo đường chim bay nhưng khó ghé. Em cần đo cả chất lượng danh sách trả về.

*Nguồn đối chiếu.* Luận văn, Chương 1, mục tiêu và phạm vi nghiên cứu.

## 3. So sánh các cơ chế qua cùng một câu hỏi

**2:00–3:25**

Nếu GPS thật nằm trong gói, có thể chấm xem bên quan sát chọn đúng thành viên hay không. Cách chấm đó mất ý nghĩa khi tất cả các điểm đều là tọa độ đại diện. Khung đề xuất cho phép đoán một vị trí bất kỳ rồi so với GPS thật.

Trong mười kịch bản, trọng tâm là S1 vị trí hiện tại, S2 vị trí đại diện cuối chuyến, S3 đường đã đi, S9 điểm đầu và S10 điểm cuối. S4–S8 có cách kiểm tra riêng.

*Nguồn đối chiếu.* Luận văn, Chương 1, Bảng 1.1–1.2 và Chương 2. Yadav và cộng sự (2024), Liu, Peng và Zhou (2026), Liu, Hu và Zhou (2026).

## 4. GeoI-BQ hoạt động ở đâu trong hệ thống?

**3:25–5:00**

Đọc hình từ trái sang phải. REM lấy mẫu một mốc Z trên mạng đường. Từ các mốc đã bảo vệ, thiết bị ước lượng phân phối vị trí, gọi là belief, rồi dùng phân phối ấy để chọn đoạn Q. Z vẫn nằm trên thiết bị.

Mỗi tọa độ Q dùng cùng một truy vấn cho sáu loại POI với độ sâu 60 mỗi loại. Máy chủ không nhận nhu cầu thật. Điện thoại hợp nhất kết quả và dùng GPS hiện tại để xếp hạng đúng mục đích.

*Nguồn đối chiếu.* Luận văn, Chương 3, đặc tả GeoI-BQ và bảo đảm toàn phiên.

## 5. Ba phút đầu của một chuyến mô phỏng

**5:00–6:45**

Chỉ bên trái: đó là vùng truy vấn nhà cung cấp quan sát được. Bên phải phóng lớn vùng có GPS và Z; đây là dữ liệu nội bộ mở ra để minh họa. Hai hình cùng chuyến nhưng khác tỉ lệ.

Ở giây 20 và 40, xe vẫn di chuyển, thiết bị chỉ phát khung đã chọn trước đó. Đến giây 60, phép kiểm tra dẫn đến tạo Z mới, số POI khác nhau tăng từ 381 lên 384. Ở giây 180 đã có 415. Đây là diễn biến một chuyến, không phải quy luật Recall luôn tăng.

*Nguồn đối chiếu.* Paper HK261, Hình 3, chuyến cache-046_day7. Dữ liệu và hình: artifacts/figures/paper_walkthrough_20261117_v1/sample.json và paper_hk261_vi/figure_walkthrough.pdf.

## 6. Hai bước kiểm soát thông tin lấy từ GPS

**6:45–8:45**

Lấy cùng một điểm ứng viên. Khi GPS dịch chuyển một đoạn nhỏ, bất đẳng thức tam giác giới hạn độ thay đổi trọng số và cả tổng chuẩn hóa. Ghép hai thừa số thu được tỷ số xác suất tối đa exp(u nhân khoảng cách).

Nếu người dùng rời xa mốc cũ thì dễ phải đổi mốc hơn. Chính quyết định đổi cũng chứa dấu hiệu về GPS. Phép kiểm tra khoảng cách có nhiễu Laplace cho quyết định này một cận. Trước khi đọc GPS, thiết bị kiểm tra còn đủ ngân sách cho nhánh đắt nhất. Ví dụ B = 0,24 và H = 12 cho u = B/(2H) = 0,01 m⁻¹ và M = 2H−1 = 23 đơn vị. Nhân lại thu 0,23 m⁻¹. Hết ngân sách vẫn có thể gửi Q từ lịch sử đã bảo vệ.

*Nguồn đối chiếu.* Luận văn, Chương 3, đặc tả GeoI-BQ và bảo đảm toàn phiên. Andrés và cộng sự (2013), Geo-Indistinguishability. Chatzikokolakis và cộng sự (2014), A Predictive Differentially-Private Mechanism for Mobility Traces.

## 7. Từ một đoạn Q đến toàn bộ chuỗi truy vấn

**8:45–10:50**

Điểm mấu chốt là hai giả thuyết phải có chung tập đầu ra khả dĩ. Nếu một đoạn chỉ có thể xuất hiện ở một phía, nhìn thấy đoạn ấy sẽ loại trừ ngay phía kia. Cơ chế vì thế chỉ điều chỉnh xác suất trên cùng thư viện.

Nếu xác suất nền của một đoạn là w, cơ chế chỉ cho belief đẩy xác suất vào khoảng từ w(1−α) đến w(1+α). Chia hai đầu khoảng với α = ε/(2+ε) thu được 1+ε. Một lần rút chọn cả ba khung. Các khung sau và lần gửi lại dùng đoạn đã chọn. Khi so hai chuỗi, ở mỗi bước ta điều kiện trên đúng những lần gửi trước. Quy tắc nhân vì thế vẫn đúng khi các bước phụ thuộc nhau. Cận Geo-I và cận Q cùng áp dụng cho một quan sát, nên được phép lấy giá trị nhỏ hơn.

*Nguồn đối chiếu.* Luận văn, Chương 3, đặc tả GeoI-BQ và bảo đảm toàn phiên.

## 8. Con số 70,91% trả lời câu hỏi nào?

**10:50–12:25**

Nhà cung cấp chỉ quan sát một chuỗi Q. Hai đường đi là hai giả thuyết dùng để giải thích chuỗi đó. Khi ban đầu hai bên ngang nhau, odds là một. Sau quan sát, odds có thể tăng tối đa theo hệ số R. Đổi odds về xác suất cho cận xấp xỉ 70,91%.

Đây là hệ quả của định lý dưới giả thiết cùng lịch công khai, sổ ngân sách được bảo toàn và máy chủ chỉ thấy kênh đã mô tả. Nếu một giả thuyết vốn đã có xác suất 99% nhờ dữ liệu ngoài, kết luận 70,91% không áp dụng. Hit100 ở phần sau đo một câu hỏi thực nghiệm khác.

*Nguồn đối chiếu.* Luận văn, Chương 3, đặc tả GeoI-BQ và bảo đảm toàn phiên. Luận văn, Chương 3, diễn giải Bayes và hệ quả cho S4–S6.

## 9. Các phương pháp được so sánh thế nào?

**12:25–14:05**

Một nhóm tuyến chỉ thuộc một tập. Hai chuyến mỗi nhóm kiểm tra, mỗi chuyến ba lần lấy mẫu, cho 20 × 2 × 3 = 120 lượt trên mỗi phương pháp. Dữ liệu mô phỏng cung cấp vị trí thật, mốc thời gian và đáp án dịch vụ để chấm trên cùng điều kiện.

Các bộ suy luận ứng viên gồm quy tắc hình học và bộ học từ chuyến mô phỏng như kNN hoặc Extra Trees tùy tác vụ. Huấn luyện trên TRAIN, chọn trên SELECTION theo từng hàm mất mát. Các khoảng tin cậy lấy mẫu lại theo nhóm tuyến 10.000 lần.

*Nguồn đối chiếu.* Paper HK261 tiếng Việt, Bảng 2–3 và Mục 4.2. Luận văn, Chương 4.

## 10. Nhìn cả chuyến giúp suy ra đường đi đến đâu?

**14:05–16:10**

Đọc hàng Fake queries trước. Khi ghép nhiều lượt, ràng buộc về đường có thể đi giúp bộ suy luận trong thí nghiệm đạt gần 99% Hit100. Đây chính là động cơ chuyển từ một điểm sang cả transcript.

Ở cùng bài kiểm tra S3, REM-Z có sai số trung bình 338,5 m, GeoI-BQ là 2.104,6 m. Dấu sao chỉ phiên bản điều chỉnh từ bài báo. Các con số phụ thuộc bản đồ và bộ suy luận. Bảng năm tình huống ở slide dự phòng.

*Nguồn đối chiếu.* Paper HK261 tiếng Việt, Bảng 2–3 và Mục 4.2. Luận văn, Chương 4.

## 11. Dịch vụ tìm được bao nhiêu địa điểm phù hợp?

**16:10–18:10**

Recall@5 là thước chấm. Ứng dụng trả danh sách đã lọc và xếp hạng theo nhu cầu thật. Theo thứ tự gần nhất, nhanh nhất, trong bán kính, ít vòng đường nhất, GeoI-BQ đạt 99,638%; 99,641%; 99,388%; 99,712%.

So với TransProtect điều chỉnh, chênh lệch macro là −0,401 điểm phần trăm, khoảng tin cậy ghép từ −0,773 đến −0,093. Dữ liệu trả về tính theo JSON chỉ mục, chưa bao gồm bản ghi đầy đủ, năng lượng và độ trễ.

*Nguồn đối chiếu.* Paper HK261 tiếng Việt, Bảng 2–3 và Mục 4.2. Luận văn, Chương 4.

## 12. Ba đóng góp và phạm vi áp dụng

**18:10–20:00**

Điều em mong hội đồng nhớ là có thể bắt đầu từ câu hỏi bên quan sát biết gì, viết nó thành một tác vụ, rồi kiểm tra cả bảo đảm toán học lẫn hiệu quả dịch vụ.

Định lý trả lời câu hỏi về mức tăng bằng chứng trong một phiên. Benchmark cho biết hệ thống hoạt động thế nào trong một môi trường cụ thể. Bước tiếp theo là đổi bản đồ, mật độ POI và thông tin phụ. Em xin cảm ơn hội đồng và sẵn sàng trả lời câu hỏi.

*Nguồn đối chiếu.* Luận văn, Chương 1, mục tiêu và phạm vi nghiên cứu. Luận văn, Chương 3, đặc tả GeoI-BQ và bảo đảm toàn phiên. Paper HK261 tiếng Việt, Bảng 2–3 và Mục 4.2. Luận văn, Chương 4.

## 13. Hai cận áp dụng cho cùng một transcript

**Dự phòng**

Mẫu số của REM là tổng trọng số trên toàn tập công khai. Chặn riêng từng tỷ số bằng exp(u d/2), nhân lại được exp(u d). Mỗi kiểm tra và mỗi lần làm mới được ghi sổ.

Cận thứ hai đến từ cơ chế chọn đoạn, sau khi cố định lịch sử công khai và lấy trung bình trên trạng thái ẩn. Cả hai cận áp dụng cho cùng hai đường đi và cùng transcript nên lấy min. Sai số số học và kênh phụ của triển khai thực tế cần được đánh giá riêng.

*Nguồn đối chiếu.* Luận văn, Chương 3, đặc tả GeoI-BQ và bảo đảm toàn phiên.

## 14. Kết quả định vị ở năm tình huống chính

**Dự phòng**

Hit100 bằng 0 nghĩa là chưa có lần đoán đúng trong 100 m trên các lượt chấm của tác vụ đó. Vẫn có thể có đoán đúng ngoài mẫu.

Raw khôi phục đúng các tọa độ quan sát được và giúp kiểm tra việc căn chỉnh thời gian. Dấu sao chỉ ba bản đối chứng điều chỉnh.

*Nguồn đối chiếu.* Paper HK261 tiếng Việt, Bảng 2–3 và Mục 4.2. Luận văn, Chương 4.

## 15. S4–S8 cho biết thêm điều gì?

**Dự phòng**

Với S4, liên kết hai chuyến theo nhóm tuyến là phép đo đại diện, khác với định danh cá nhân hoặc biển số. Với S5, kết quả Raw ở mức ngẫu nhiên khiến benchmark chưa phân biệt được cơ chế tốt xấu. Với S6, khoảng tin cậy 95% ở GeoI-BQ là [44,17%; 57,50%].

S7 là bất biến theo nội dung truy vấn khi giữ nguyên bối cảnh. Một tuyến đi đến bệnh viện vẫn có thể gợi ý ý định. S8 cho thấy giới hạn khi bên quan sát biết vị trí từ nguồn bên ngoài.

*Nguồn đối chiếu.* Luận văn, Chương 4, các tác vụ bổ sung S4–S8.

## 16. Điểm chọn đoạn có bảo đảm Recall ngoài thực tế?

**Dự phòng**

Z bảo vệ lối vào từ GPS. Q cho phép chọn vị trí truy hồi có ích và giới hạn tác động của belief lên quan sát công khai. Chỉ gửi Z vẫn có Geo-I nếu dùng đúng cơ chế, nhưng mất lớp chọn truy hồi và cận riêng của Q.

Bảo đảm cho điểm lập kế hoạch cần có cùng phân phối cơ sở công khai. Chuyển sang Recall ở GPS cần thêm điều kiện về sai số. Recall gần trần cũng phản ánh danh mục nhỏ và cache.

*Nguồn đối chiếu.* Luận văn, Chương 3, đặc tả GeoI-BQ và bảo đảm toàn phiên. Paper HK261 tiếng Việt, Bảng 2–3 và Mục 4.2. Luận văn, Chương 4.
