# Kịch bản bảo vệ luận văn · 20 phút

**Ngô Minh Hạnh · Tháng 12 năm 2026**

Phần chính có 19 trang. Các trang 20–23 dành cho câu hỏi của hội đồng. Với trang ghi **Lướt**, chỉ nói một nhận định và chỉ đúng hàng hoặc hình minh họa. Các mốc dưới đây là thời lượng tập dự kiến.

| Mốc chuyển phần | Ý dẫn sang phần tiếp |
|---|---|
| 2:40 · Kiến trúc | Cùng một câu hỏi định vị, nhưng mỗi phương pháp để lộ dữ liệu khác nhau. Vậy nhà cung cấp nhìn thấy gì trong thiết kế của em? |
| 4:55 · Riêng tư | Z và Q đều ngẫu nhiên. Điều cần chứng minh là khi thấy cả chuỗi Q thì bằng chứng tích lũy tối đa bao nhiêu. |
| 11:25 · Utility | Cận vừa rồi trả lời từ phía nhà cung cấp. Từ phía người dùng, liệu còn tìm được địa điểm phù hợp? |
| 12:35 · Ví dụ | Theo dõi cùng một chuyến ở hai phía: thiết bị đọc gì và máy chủ thấy gì. |
| 13:55 · Thực nghiệm | Một chuyến giải thích thuật toán. Để đối chiếu phương pháp, ta cần nhiều nhóm tuyến và cùng một cách chấm. |
| 19:05 · Kết luận | Quay lại ba đóng góp: khung bài toán, cận xác suất toàn phiên và đánh đổi dịch vụ đo được. |

## 1. Bảo vệ tính riêng tư về quỹ đạo

**0:00–0:25 · Mở bài**

Kính thưa hội đồng, em xin trình bày luận văn về bảo vệ quỹ đạo khi sử dụng dịch vụ vị trí. Câu hỏi xuyên suốt là nếu nhà cung cấp lưu cả chuyến, các truy vấn có thể giúp họ phân biệt hai đường đi thật đến mức nào? Em sẽ đi từ ví dụ tìm địa điểm đến cơ chế, chứng minh và thực nghiệm.

*Nguồn đối chiếu.* Luận văn, Chương 1, mục tiêu và phạm vi nghiên cứu.

## 2. Từ một lần tìm nhà thuốc đến cả đường đi

**0:25–1:20 · Nói kỹ**

Từng lượt hỏi riêng có thể mơ hồ. Khi ghép lại, bên quan sát có thêm hướng đi, nhịp di chuyển và điểm đầu cuối. Đây là lý do em chọn đơn vị phân tích là một phiên.

Nhìn từ phía người dùng, tọa độ giả gần GPS cũng chưa đủ. Nhà thuốc ở bên kia cầu có thể rất gần theo đường chim bay nhưng khó ghé. Em cần đo cả chất lượng danh sách trả về.

*Nguồn đối chiếu.* Luận văn, Chương 1, mục tiêu và phạm vi nghiên cứu.

## 3. Từ bốn mục tiêu bảo vệ đến mười tình huống suy luận

**1:20–2:00 · Lướt**

Cùng là thông tin vị trí, nhưng thời điểm suy luận làm thay đổi bài toán. Với S1 họ phải đoán ngay từ một gói. Với S3 họ có thể quay lại gói đó sau khi đã xem cả chuyến. S6 đoán nơi xe sẽ đến khi xe còn trên đường, còn S10 hỏi chuyến đã kết thúc ở đâu.

**Nói nhanh:** Em tập trung năm trường hợp có tọa độ thật để chấm. Với danh tính, ý định hay người đi cùng, em xác định riêng bằng chứng nào có thể kiểm tra.

*Nguồn đối chiếu.* Luận văn, Chương 1, bốn mục tiêu bảo vệ và Bảng S1–S10.

## 4. So sánh các cơ chế qua cùng một câu hỏi

**2:00–2:40 · Lướt**

Nếu GPS thật nằm trong gói, có thể chấm xem bên quan sát chọn đúng thành viên hay không. Cách chấm đó mất ý nghĩa khi tất cả các điểm đều là tọa độ đại diện. Khung đề xuất cho phép đoán một vị trí bất kỳ rồi so với GPS thật.

Lấy một ví dụ: nhà cung cấp nhìn thấy một tập có GPS thật thì có thể thử chỉ ra thành viên thật. Với một phương pháp chỉ gửi tọa độ thay thế, câu hỏi ấy mất đáp án. Ta vẫn có thể yêu cầu cả hai bộ suy luận trả về một tọa độ và đo sai số so với cùng GPS.

*Nguồn đối chiếu.* Luận văn, Chương 2, ba phương pháp bảo vệ truy vấn liên tục.

## 5. GeoI-BQ hoạt động ở đâu trong hệ thống?

**2:40–3:45 · Nói kỹ**

Đọc hình từ trái sang phải. REM lấy mẫu một mốc Z trên mạng đường. Từ các mốc đã bảo vệ, thiết bị ước lượng phân phối vị trí, gọi là belief, rồi dùng phân phối ấy để chọn đoạn Q. Z vẫn nằm trên thiết bị.

Mỗi tọa độ Q dùng cùng một truy vấn cho sáu loại POI với độ sâu 60 mỗi loại. Máy chủ không nhận nhu cầu thật. Điện thoại hợp nhất kết quả và dùng GPS hiện tại để xếp hạng đúng mục đích.

*Nguồn đối chiếu.* Luận văn, Chương 3, đặc tả GeoI-BQ và bảo đảm toàn phiên.

## 6. Từ mốc Z đến xác suất chọn đoạn truy vấn

**3:45–4:55 · Nói kỹ**

Ở đây cần tách ba đối tượng. Z là một mốc đã lấy mẫu. Belief là phân phối trên nhiều vùng đường. Q là các tọa độ thực sự sẽ được gửi. Nếu hai vùng ban đầu ngang nhau, nhưng quan sát Z có khả năng xuất hiện ở vùng thứ nhất gấp ba lần, sau chuẩn hóa máy gán 75% cho vùng ấy. Con số này là ví dụ tính tay.

Máy dùng các trọng số đó để chấm từng đoạn theo khả năng lấy về POI hữu ích. Nó vẫn rút thăm từ thư viện chung. Sai số ước lượng belief có thể ảnh hưởng chất lượng dịch vụ.

*Nguồn đối chiếu.* Luận văn, Chương 3, dự đoán belief và tính điểm trên thư viện đoạn.

## 7. Mệnh đề 1. Tạo mốc trên đường vẫn thỏa Geo-I

**4:55–6:10 · Nói kỹ**

Em chọn một ứng viên đường v và giữ nguyên nó khi thay GPS. Trọng số của v giảm theo khoảng cách đến GPS. Bất đẳng thức tam giác cho biết khi dịch GPS một đoạn d, tỷ số giữa hai trọng số tại v nhiều nhất là exp(ud/2). Cộng trên cùng tập ứng viên cho một hệ số như vậy ở phần chuẩn hóa. Nhân hai phần lại được exp(ud).

**Câu chốt:** Hai GPS gần nhau phải cho xác suất sinh cùng mốc đủ gần nhau. Đây là thuộc tính của cả phân phối.

*Nguồn đối chiếu.* Luận văn, Chương 3, Mệnh đề REM trên miền chung.

## 8. Mệnh đề 2. Quyết định giữ mốc cũng tiết lộ thông tin

**6:10–7:20 · Nói kỹ**

Nếu xe càng xa mốc cũ càng dễ đổi mốc, chỉ quan sát ảnh hưởng của quyết định ấy qua Q cũng có thể thu thêm thông tin. Em cộng nhiễu Laplace vào khoảng cách. Hàm khoảng cách có độ thay đổi tối đa bằng độ dịch của GPS, nên phép thử có chi phí u. Lấy thêm mốc REM độc lập sau phép thử tốn thêm u.

Trong cấu hình tham chiếu, B = 0,24 và H = 12 cho u = B/(2H) = 0,01 và M = 2H−1 = 23. Sau khi hết ngân sách, máy tiếp tục gửi bằng trạng thái cũ, đổi lại khả năng thích nghi với GPS mới giảm.

*Nguồn đối chiếu.* Luận văn, Chương 3, phép kiểm tra tái sử dụng và sổ ngân sách.

## 9. Mệnh đề 3. Belief có thể ưu tiên một đoạn đến đâu?

**7:20–8:40 · Nói kỹ**

Điều quan trọng là hai quỹ đạo có cùng thư viện khi lịch sử công khai giống nhau. Nếu một đoạn chỉ có thể xuất hiện dưới một giả thuyết thì chỉ cần nhìn thấy nó là loại được giả thuyết kia.

Chỉ hình: hai đoạn có xác suất nền 50/50. Với α = 0,2 và hai điểm 1, 0, điểm trung bình là 0,5. Đoạn tốt có xác suất 0,5 × [1 + 0,2 × (1 − 0,5)] = 0,55. Còn đoạn kia vẫn có 0,45. Lập luận tổng quát lấy cận trên chia cho cận dưới để giới hạn mức thay đổi khi đổi belief.

*Nguồn đối chiếu.* Luận văn, Chương 3, kernel chọn đoạn và Mệnh đề 3.

## 10. Mệnh đề 4. Ghép các lần chọn thành cận toàn phiên

**8:40–10:05 · Nói kỹ**

Hãy hình dung mỗi lần chọn Q thêm một thừa số bằng chứng. Vì ta so hai giả thuyết tại cùng những gì đã công bố, ta được nhân các tỷ số có điều kiện dù các lần gửi phụ thuộc nhau. Lịch ε cho lần đầu 1/2, lần hai 1/6 và lần ba 1/12 khi Γ bằng 1; tổng luôn dưới 1. Ba khung phát từ cùng một đoạn chỉ dùng một lần rút.

Định lý cho hai cận trên cùng một sự kiện, vì thế ta lấy cận nhỏ hơn. Điều kiện là cùng bối cảnh công khai, cache/retry theo giao thức, nguồn ngẫu nhiên như đặc tả và không đặt lại bộ đếm trong phiên.

*Nguồn đối chiếu.* Luận văn, Chương 3, hợp thành thích nghi và định lý toàn transcript.

## 11. Con số 70,91% trả lời câu hỏi nào?

**10:05–11:25 · Nói kỹ**

Nhà cung cấp chỉ quan sát một chuỗi Q. Hai đường đi là hai giả thuyết dùng để giải thích chuỗi đó. Khi ban đầu hai bên ngang nhau, odds là một. Sau quan sát, odds có thể tăng tối đa theo hệ số R. Đổi odds về xác suất cho cận xấp xỉ 70,91%.

Đây là hệ quả của định lý dưới giả thiết cùng lịch công khai, sổ ngân sách được bảo toàn và máy chủ chỉ thấy kênh đã mô tả. Nếu một giả thuyết vốn đã có xác suất 99% nhờ dữ liệu ngoài, kết luận 70,91% không áp dụng. Hit100 ở phần sau đo một câu hỏi thực nghiệm khác.

*Nguồn đối chiếu.* Luận văn, Chương 3, đặc tả GeoI-BQ và bảo đảm toàn phiên. Luận văn, Chương 3, diễn giải Bayes và hệ quả cho S4–S6.

## 12. Đoạn có điểm cao giúp ích gì cho người dùng?

**11:25–12:35 · Nói kỹ**

Công thức bên trái nói về điểm mà bộ lập kế hoạch có trong tay. Ở cùng trạng thái, ưu tiên những đoạn có điểm cao làm điểm kỳ vọng tăng. Còn người dùng muốn nhà thuốc thật sự phù hợp. Nếu nhà thuốc đứng đầu đáp án chuẩn nhưng không xuất hiện trong bộ nhớ, bước xếp hạng không thể đưa nó trở lại.

Khi metadata, bộ lọc, cách phá hòa và thứ tự xếp hạng trùng với tham chiếu, Recall bằng tỷ lệ các POI chuẩn có trong cache. Đây là cầu nối từ kết quả truy hồi tới utility tại GPS. Cần thực nghiệm để biết trên bản đồ này tỷ lệ ấy là bao nhiêu.

*Nguồn đối chiếu.* Luận văn, Chương 3, gain của kernel và định lý cache/xếp hạng.

## 13. Ba phút đầu của một chuyến mô phỏng

**12:35–13:55 · Chỉ bản đồ**

Chỉ bên trái: đó là vùng truy vấn nhà cung cấp quan sát được. Bên phải phóng lớn vùng có GPS và Z; đây là dữ liệu nội bộ mở ra để minh họa. Hai hình cùng chuyến nhưng khác tỉ lệ.

Ở giây 20 và 40, xe vẫn di chuyển, thiết bị chỉ phát khung đã chọn trước đó. Đến giây 60, phép kiểm tra dẫn đến tạo Z mới, số POI khác nhau tăng từ 381 lên 384. Ở giây 180 đã có 415. Đây là diễn biến một chuyến, không phải quy luật Recall luôn tăng.

*Nguồn đối chiếu.* Paper HK261, Hình 3, chuyến cache-046_day7. Dữ liệu và hình: artifacts/figures/paper_walkthrough_20261117_v1/sample.json và paper_hk261_vi/figure_walkthrough.pdf.

## 14. Vì sao cần mô phỏng chuyến đi và đáp án dịch vụ?

**13:55–14:50 · Lướt**

Muốn kiểm tra kết quả ứng dụng, em cần đồng thời biết xe thực sự ở đâu và người dùng lẽ ra nhận được danh sách địa điểm nào. Workload mô phỏng trên mạng đường ở Bắc Kinh giúp giữ đồng bộ cả hai loại đáp án và các thời điểm rẽ, bắt đầu, kết thúc.

Chỉ thanh chia tập: cùng một nhóm tuyến ở cùng một tập. 20 nhóm kiểm tra, hai chuyến mỗi nhóm, ba lần lấy mẫu cho 120 lượt trên mỗi phương pháp. Các lượt lấy mẫu trên cùng chuyến có liên hệ; đơn vị bootstrap là nhóm tuyến.

*Nguồn đối chiếu.* Luận văn, Chương 4, thiết kế dữ liệu và thí nghiệm.

## 15. Giao thức so sánh và quyền quan sát của đối thủ

**14:50–15:35 · Lướt**

Sáu phương pháp cùng được chấm trên một cửa sổ thời gian. Việc giữ nguyên số lượt gửi thêm là cần thiết với phương pháp dùng fake queries. Bộ suy luận chỉ thấy transcript hợp lệ của từng phương pháp. Với REM-Z trực tiếp, mốc ấy chính là dữ liệu gửi; với GeoI-BQ mốc nằm trong thiết bị.

**Nói nhanh:** Em huấn luyện trên TRAIN, chọn ứng viên theo loss trên SELECTION, rồi chấm trên TEST. Hit100 càng thấp và MAE càng cao nghĩa là khó định vị hơn trong phép thử. Khoảng tin cậy lấy mẫu lại 10.000 lần theo nhóm tuyến.

*Nguồn đối chiếu.* Luận văn, Chương 4, giao thức đối chứng và chọn bộ suy luận.

## 16. Nhìn cả chuyến giúp suy ra đường đi đến đâu?

**15:35–17:05 · Nói kỹ**

Đọc hàng Fake queries trước. Khi ghép nhiều lượt, ràng buộc về đường có thể đi giúp bộ suy luận trong thí nghiệm đạt gần 99% Hit100. Đây chính là động cơ chuyển từ một điểm sang cả transcript.

Ở cùng bài kiểm tra S3, REM-Z có sai số trung bình 338,5 m, GeoI-BQ là 2.104,6 m. Dấu sao chỉ phiên bản điều chỉnh từ bài báo. Các con số phụ thuộc bản đồ và bộ suy luận. Bảng năm tình huống ở slide dự phòng.

*Nguồn đối chiếu.* Paper HK261 tiếng Việt, Bảng 2–3 và Mục 4.2. Luận văn, Chương 4.

## 17. Định vị hai đầu chuyến và vùng dừng cuối

**17:05–17:55 · Lướt**

Em đọc một hàng đối chứng và một hàng đề xuất. Với REM-Z, ở điểm cuối bộ suy luận đoán đúng trong 100 m ở 35% lượt. Với GeoI-BQ mẫu này không ghi nhận lượt nào và sai số trung bình là 2.124,2 m. Kết quả này nhất quán với việc bên quan sát chỉ thấy các khung Q; phép so sánh nhiều thành phần chưa tách riêng tác động của từng cơ chế.

**Nói nhanh:** S2 là đại diện cho phút cuối, S10 là tọa độ tại mốc kết thúc. Hit100 bằng 0 ở hai tác vụ này là quan sát trong phép thử.

*Nguồn đối chiếu.* Luận văn, Chương 4, kết quả S2, S9 và S10.

## 18. Dịch vụ tìm được bao nhiêu địa điểm phù hợp?

**17:55–19:05 · Nói kỹ**

Recall@5 là thước chấm. Ứng dụng trả danh sách đã lọc và xếp hạng theo nhu cầu thật. Theo thứ tự gần nhất, nhanh nhất, trong bán kính, ít vòng đường nhất, GeoI-BQ đạt 99,638%; 99,641%; 99,388%; 99,712%.

So với TransProtect điều chỉnh, chênh lệch macro là −0,401 điểm phần trăm, khoảng tin cậy ghép từ −0,773 đến −0,093. Dữ liệu trả về tính theo JSON chỉ mục, chưa bao gồm bản ghi đầy đủ, năng lượng và độ trễ.

*Nguồn đối chiếu.* Paper HK261 tiếng Việt, Bảng 2–3 và Mục 4.2. Luận văn, Chương 4.

## 19. Ba đóng góp và phạm vi áp dụng

**19:05–20:00 · Kết bài**

Điều em mong hội đồng nhớ là có thể bắt đầu từ câu hỏi bên quan sát biết gì, viết nó thành một tác vụ, rồi kiểm tra cả bảo đảm toán học lẫn hiệu quả dịch vụ.

Định lý trả lời câu hỏi về mức tăng bằng chứng trong một phiên. Benchmark cho biết hệ thống hoạt động thế nào trong một môi trường cụ thể. Bước tiếp theo là đổi bản đồ, mật độ POI và thông tin phụ. Em xin cảm ơn hội đồng và sẵn sàng trả lời câu hỏi.

*Nguồn đối chiếu.* Luận văn, Chương 1, mục tiêu và phạm vi nghiên cứu. Luận văn, Chương 3, đặc tả GeoI-BQ và bảo đảm toàn phiên. Paper HK261 tiếng Việt, Bảng 2–3 và Mục 4.2. Luận văn, Chương 4.

## 20. Hai cận áp dụng cho cùng một transcript

**Dự phòng**

Mẫu số của REM là tổng trọng số trên toàn tập công khai. Chặn riêng từng tỷ số bằng exp(u d/2), nhân lại được exp(u d). Mỗi kiểm tra và mỗi lần làm mới được ghi sổ.

Cận thứ hai đến từ cơ chế chọn đoạn, sau khi cố định lịch sử công khai và lấy trung bình trên trạng thái ẩn. Cả hai cận áp dụng cho cùng hai đường đi và cùng transcript nên lấy min. Sai số số học và kênh phụ của triển khai thực tế cần được đánh giá riêng.

*Nguồn đối chiếu.* Luận văn, Chương 3, đặc tả GeoI-BQ và bảo đảm toàn phiên.

## 21. Kết quả định vị ở năm tình huống chính

**Dự phòng**

Hit100 bằng 0 nghĩa là chưa có lần đoán đúng trong 100 m trên các lượt chấm của tác vụ đó. Vẫn có thể có đoán đúng ngoài mẫu.

Raw khôi phục đúng các tọa độ quan sát được và giúp kiểm tra việc căn chỉnh thời gian. Dấu sao chỉ ba bản đối chứng điều chỉnh.

*Nguồn đối chiếu.* Paper HK261 tiếng Việt, Bảng 2–3 và Mục 4.2. Luận văn, Chương 4.

## 22. S4–S8 cho biết thêm điều gì?

**Dự phòng**

Với S4, liên kết hai chuyến theo nhóm tuyến là phép đo đại diện, khác với định danh cá nhân hoặc biển số. Với S5, kết quả Raw ở mức ngẫu nhiên khiến benchmark chưa phân biệt được cơ chế tốt xấu. Với S6, khoảng tin cậy 95% ở GeoI-BQ là [44,17%; 57,50%].

S7 là bất biến theo nội dung truy vấn khi giữ nguyên bối cảnh. Một tuyến đi đến bệnh viện vẫn có thể gợi ý ý định. S8 cho thấy giới hạn khi bên quan sát biết vị trí từ nguồn bên ngoài.

*Nguồn đối chiếu.* Luận văn, Chương 4, các tác vụ bổ sung S4–S8.

## 23. Điểm chọn đoạn có bảo đảm Recall ngoài thực tế?

**Dự phòng**

Z bảo vệ lối vào từ GPS. Q cho phép chọn vị trí truy hồi có ích và giới hạn tác động của belief lên quan sát công khai. Chỉ gửi Z vẫn có Geo-I nếu dùng đúng cơ chế, nhưng mất lớp chọn truy hồi và cận riêng của Q.

Bảo đảm cho điểm lập kế hoạch cần có cùng phân phối cơ sở công khai. Chuyển sang Recall ở GPS cần thêm điều kiện về sai số. Recall gần trần cũng phản ánh danh mục nhỏ và cache.

*Nguồn đối chiếu.* Luận văn, Chương 3, đặc tả GeoI-BQ và bảo đảm toàn phiên. Paper HK261 tiếng Việt, Bảng 2–3 và Mục 4.2. Luận văn, Chương 4.
