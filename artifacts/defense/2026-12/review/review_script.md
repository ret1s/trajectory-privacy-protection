# GeoI-BQ · Kịch bản phản biện

## Bài toán và hướng tiếp cận · Slide 1–4

Mục tiêu 12 phút, chưa tính lời chào và trao đổi. Mỗi slide sau trang bìa mở bằng tiêu đề. Mỗi lần bấm hiện một ý theo thứ tự dòng màu xanh. Từ trang 5 là lời trình bày đầy đủ.

Dạ, em chào thầy ạ. Do nội dung luận văn của em tương đối dài, nên hôm nay em xin phép trình bày tổng quan trong khoảng 10 đến 12 phút, tập trung vào ý tưởng của phương pháp đề xuất, cơ sở toán học và những kết quả thực nghiệm chính. Một số nội dung chi tiết về công thức và quá trình chứng minh em xin phép lược qua. Trong quá trình trình bày, nếu có phần nào cần làm rõ thì thầy cứ ngắt lời em để mình trao đổi thêm ạ.

### 1. Bối cảnh (0:00 – 0:15)

*Giới thiệu đề tài và dẫn ngay vào ví dụ trạm sạc.*

Em nghiên cứu việc bảo vệ quỹ đạo khi người dùng liên tục tìm địa điểm trên đường. Chẳng hạn, một tài xế muốn biết trạm sạc nào còn trống khi xe đang di chuyển.

15 giây  ·  Presenter trang 1

### 2. Hai vấn đề, hai đóng góp (0:15 – 0:40)

*Khung đánh giá chung → bảo đảm cho cả phiên.*

Mỗi công trình chọn mục tiêu và thước đo khác nhau nên em xây dựng một khung để so sánh trên cùng tình huống. Vấn đề thứ hai là cả chuỗi truy vấn có thể để lộ đường đi dù từng vị trí đã có nhiễu. Vì vậy em đề xuất GeoI-BQ để kiểm soát mức tiết lộ của cả phiên.

25 giây  ·  Presenter trang 2–4

### 3. Từ các đối chứng đến Geo-I (0:40 – 1:25)

*Ba đối chứng → hai GPS, một mốc Z → ý nghĩa khi A và B ở gần nhau.*

Ba đối chứng lần lượt thay vị trí thật, trộn thêm vị trí giả hoặc chèn thêm gói giả. Nền tảng em chọn là Geo-I của Andrés và cộng sự, vì nó cho mình một câu hỏi có thể trả lời bằng toán học. Nếu xe ở A hoặc B, khả năng sinh ra cùng mốc Z khác nhau bao nhiêu? Trong ví dụ hai vị trí cách nhau 30 mét, hai xác suất là khoảng 33% và 39%, và Geo-I yêu cầu giới hạn chênh lệch càng chặt khi hai điểm càng gần nhau.

45 giây  ·  Presenter trang 5–8

### 4. Khung đánh giá (1:25 – 1:50)

*Bốn nhóm mục tiêu → ba khía cạnh đánh giá.*

Với mỗi tình huống, em xác định người quan sát thấy gì và muốn đoán điều gì. Từ bốn mục tiêu, em xây dựng mười tình huống, trong đó năm tình huống trực tiếp xét vị trí và quỹ đạo. Trên cùng hành trình và cửa sổ quan sát, em so sánh riêng tư, chất lượng và chi phí.

25 giây  ·  Presenter trang 9–11

## Ba bước của GeoI-BQ · Slide 5–9

### 5. Vì sao phải tách ba bước? (1:50 – 2:15)

*Mốc tích lũy → trạm A và B → ba bước thiết kế.*

Nếu cứ tạo mốc mới rồi gửi đi, thông tin có thể tích lũy qua nhiều lần hỏi. Mặt khác, nhìn hình bên phải, trạm B gần mốc nhưng xe lại gần trạm A. Vì vậy em tách việc bảo vệ GPS, chọn nơi truy vấn và xếp hạng lại kết quả trên thiết bị.

25 giây  ·  Presenter trang 12–15

### 6. Chọn và giữ mốc (2:15 – 2:55)

*Chỉ vào mốc 500 m → giữ hay đổi Z → ngân sách GPS.*

REM bốc thăm một mốc trên mạng đường, ưu tiên các điểm gần GPS thật. Ở đầu chuyến ví dụ, khoảng hai phần ba xác suất nằm trong bán kính 500 mét. Mỗi 60 giây, nếu còn đủ ngân sách, thiết bị cộng nhiễu vào khoảng cách đến mốc cũ rồi mới quyết định có đổi mốc hay không. Chính quyết định giữ hay đổi cũng dùng GPS, nên em tính cả phép kiểm tra vào ngân sách chung của phiên.

40 giây  ·  Presenter trang 16–19

### 7. Từ mốc đến belief (2:55 – 3:30)

*Định nghĩa belief → đọc bản đồ từ trái sang phải → chỉ vào ô 505.*

REM trả lời câu hỏi biết xe ở đâu thì mốc nào dễ xuất hiện. Bây giờ em hỏi ngược lại, đã thấy mốc này thì xe có thể ở đâu? Thiết bị dùng mô hình chuyển động để dự đoán, rồi cập nhật bằng mốc đã bảo vệ. Ở ô 505, xác suất tăng từ khoảng 5% lên 28% mà bộ lọc không cần đọc thêm GPS.

35 giây  ·  Presenter trang 20–23

### 8. Từ belief đến đoạn truy vấn (3:30 – 4:10)

*Ba lần gửi → so sánh A và B → rủi ro khi luôn chọn A → 55/45.*

Mỗi đoạn có ba khung cách nhau 20 giây, mỗi khung gồm năm tọa độ. Thiết bị dùng belief để so sánh những đoạn đi tiếp được trên mạng đường và có thể tìm được nhiều địa điểm phù hợp. Nếu luôn chọn đoạn tốt nhất, nhìn lựa chọn cũng có thể đoán được thay đổi của belief. Trong ví dụ này, A tốt hơn nên xác suất chọn A tăng từ 50% lên 55%, nhưng B vẫn có 45% cơ hội được chọn.

40 giây  ·  Presenter trang 24–28

### 9. Xử lý trên thiết bị (4:10 – 4:40)

*Hỏi sáu loại → loại trùng trạm 2 và 5 → xếp hạng theo GPS thật.*

Thiết bị hỏi cùng sáu loại địa điểm ở mỗi tọa độ, rồi gộp kết quả, loại trùng và lưu lại. Khi đã có kết quả, thiết bị dùng GPS thật và nhu cầu riêng để xếp hạng tại chỗ. Nhìn lại từ đầu, có hai quyết định ngẫu nhiên cần phân tích, đó là tạo hoặc giữ mốc Z và chọn đoạn Q.

30 giây  ·  Presenter trang 29–32

## Bảo đảm và thiết kế thực nghiệm · Slide 10–13

Tập slide 10 và 11 trong 3 phút theo lời ngắn bên dưới. Khi cần giải thích sâu hơn, xem trang 10–11 và sáu câu hỏi ở trang 12.

### 10. Chiến lược chứng minh tính riêng tư (4:40 – 6:20)

*Cùng lịch sử O → GPS màu cam, hợp thành và hậu xử lý → Q màu xanh lá, ngân sách hữu hạn.*

Geo-I so sánh hai vị trí có thể tạo ra cùng một đầu ra. Ở đây, em mở rộng câu hỏi đó cho hai quỹ đạo X và X′. Xác suất máy chủ thấy cùng một lịch sử O có thể chênh nhau bao nhiêu lần? Tỷ số này gọi là likelihood ratio. Nếu nó bằng 1, riêng lịch sử này không làm máy chủ nghiêng thêm về bên nào.

Ở đầu vào, hai bước dùng trực tiếp GPS để tạo truy vấn là REM và Noisy Reuse. Em chứng minh từng bước thỏa Geo-I, rồi dùng tính hợp thành để cộng chi phí qua các lần đọc GPS và giới hạn tổng bằng ngân sách phiên. Belief và Q chỉ dùng thông tin đã bảo vệ và dữ liệu công khai nên kế thừa bảo đảm qua hậu xử lý.

Nhưng hai quỹ đạo càng xa nhau thì cận GPS càng lỏng. Vì vậy, ở đầu ra, em xét cùng lịch sử công khai và cùng tập đoạn khả thi. Dù hai belief khác nhau, Query Kernel vẫn giới hạn mức chênh xác suất chọn cùng một đoạn. Em phân bổ ngân sách theo một dãy giảm dần có tổng hữu hạn, từ đó thu được cận cho cả phiên, độc lập với khoảng cách.

100 giây  ·  Presenter trang 33–36

### 11. Kết hợp hai cận và diễn giải theo Bayes (6:20 – 7:40)

*Hai trục và đường cam → đường xanh lá → đường xanh dương → ví dụ Bayes 50/50.*

Trục ngang đo khoảng cách lớn nhất giữa hai vị trí cùng thời điểm trên hai quỹ đạo. Trục đứng là cận trên của log likelihood ratio. Đường cam cho thấy cận GPS chặt khi hai tuyến gần nhau và tăng theo khoảng cách. Đường xanh lá là cận Q, giữ nguyên cả khi hai tuyến cách xa nhau.

Cả hai cùng giới hạn một tỷ số nên ở mỗi khoảng cách em chọn cận nhỏ hơn, tức đường xanh dương. Điểm đổi cận trên hình nằm ở khoảng 3,874 mét. Với cấu hình và giả thiết của mô hình, likelihood ratio của cả phiên nhỏ hơn 2,437372.

Giả sử ban đầu máy chủ chỉ cân nhắc hai quỹ đạo A và B với xác suất 50/50. Theo Bayes, sau khi xem cả phiên, mức tin tưởng vào một bên tối đa khoảng 70,91%, bên kia còn ít nhất khoảng 29,09%. Đây là giới hạn cho sự thay đổi nhận định ban đầu. Tỷ lệ định vị trúng em sẽ đo riêng trong thực nghiệm.

80 giây  ·  Presenter trang 37–41

### 12. Giới hạn của bảo đảm chất lượng (7:40 – 8:15)

*Điểm lập kế hoạch → bộ nhớ → so với cách chọn theo phân phối nền.*

Với cùng lịch sử, dùng belief không làm giảm điểm lập kế hoạch kỳ vọng, nhưng điểm này dựa trên vị trí ước lượng. Khi giữ nguyên vị trí, nhu cầu và quy tắc xếp hạng, bổ sung địa điểm hợp lệ không làm giảm Recall. Trong cấu hình này, chênh lệch chất lượng kỳ vọng cả phiên so với cách chọn theo phân phối nền tương ứng dưới 5,53 điểm phần trăm. Vậy tại GPS thật, kết quả ra sao?

35 giây  ·  Presenter trang 42–45

### 13. Thiết kế đối chiếu (8:15 – 8:50)

*Mô phỏng → sáu phương pháp → chia nhóm → 120 lượt, 20 nhóm kiểm tra.*

Em mô phỏng 384 chuyến trên mạng đường Bắc Kinh với 418 địa điểm và so GeoI-BQ với GPS thật, REM-Z cùng ba bản điều chỉnh từ nghiên cứu trước. Em tách nhóm tuyến để huấn luyện, chọn bộ suy luận và kiểm tra. Mỗi phương pháp có 120 lượt kiểm tra nhưng chỉ có 20 nhóm tuyến, nên em lấy mẫu lại theo nhóm 10.000 lần để tính khoảng tin cậy.

35 giây  ·  Presenter trang 46–50

## Kết quả và kết luận · Slide 14–18

### 14. Một gói và cả phiên (8:50 – 9:45)

*Giữ nguyên thời điểm → Fake-query → REM-Z và GeoI-BQ → phút cuối và hai đầu.*

Ở S1 và S3 em giữ nguyên thời điểm cần định vị, chỉ thay đổi lượng thông tin quan sát được. Với Fake-query, xem cả phiên làm tỷ lệ trúng trong 100 mét tăng từ khoảng 53% lên gần 99%, còn sai số giảm từ hơn 1,2 kilômét xuống 13 mét. Với GeoI-BQ, tỷ lệ trúng ở cả hai tình huống là 0,188%, trong khi gửi trực tiếp mốc REM-Z là khoảng 18,5%. Khi suy luận vị trí trung bình phút cuối, điểm đầu và điểm cuối, REM-Z lần lượt cho tỷ lệ trúng 37,5%, gần 6% và 35%, còn các bộ suy luận đã thử trên GeoI-BQ không trúng lượt nào.

55 giây  ·  Presenter trang 51–55

### 15. Khi nào dự đoán sai mới có ý nghĩa? (9:45 – 10:20)

*Lướt S4 → trước khi rẽ → sau khi có tín hiệu → S7 và giới hạn ở S8.*

Trước khi rẽ, ngay cả GPS thật cũng chỉ giúp đoán đúng một nửa, nên riêng S5 chưa cho thấy tác dụng bảo vệ. Sau khi có tín hiệu rẽ ở S6, GPS thật phân biệt đúng hai đích trong mọi lượt, còn GeoI-BQ cho kết quả gần 51%. Nếu người đi cùng ở đúng vị trí và chia sẻ GPS thật thì kênh đó vẫn có thể làm lộ vị trí.

35 giây  ·  Presenter trang 56–60

### 16. Chất lượng và chi phí (10:20 – 10:50)

*Recall → so độ dài các thanh → cùng số gói nhưng khác số tọa độ.*

GeoI-BQ đạt Recall trung bình khoảng 99,6% trên bốn nhu cầu, thấp hơn ba bản điều chỉnh khoảng 0,4 điểm phần trăm. Chi phí dễ thấy nhất là số tọa độ gửi đi. Trong 600 giây, GeoI-BQ và REM-Z cùng gửi 31 gói nhưng GeoI-BQ gửi tổng cộng 155 tọa độ, gấp năm lần REM-Z.

30 giây  ·  Presenter trang 61–64

### 17. Vì sao Recall cao? (10:50 – 11:30)

*Bộ nhớ → độ sâu phản hồi → belief → độ phủ của danh mục.*

Dùng bộ nhớ cả phiên giúp Recall tăng khoảng 2,8 điểm phần trăm, còn tăng số địa điểm trả về từ 30 lên 60 mỗi loại tại mỗi tọa độ giúp tăng hơn 5 điểm. Điều đáng chú ý là khi bỏ ảnh hưởng của belief, Recall lại cao hơn 0,116 điểm phần trăm. Điều này phù hợp với phân tích trước vì điểm lập kế hoạch chỉ dựa trên vị trí ước lượng. Ngay gói đầu, thiết bị đã nhận gần 91% danh mục, nên có thể không còn nhiều dư địa cho việc chọn truy vấn thích nghi.

40 giây  ·  Presenter trang 65–69

### 18. Kết luận (11:30 – 12:00)

*Giới hạn → hai đóng góp → cảm ơn thầy.*

Em muốn kiểm tra thêm trên dữ liệu thực, danh mục thay đổi và chuyến đi dài sau khi hết ngân sách GPS. Hai đóng góp chính là khung đánh giá chung và cách giới hạn mức tiết lộ cho cả phiên. Trong mô phỏng, GeoI-BQ giữ Recall cao với chi phí truy vấn tăng so với REM-Z. Em xin cảm ơn thầy và mong nhận được góp ý.

30 giây  ·  Presenter trang 70–73

## Bản đầy đủ để diễn giải thêm

### Lời chào

Dạ, em chào thầy ạ.

Do nội dung luận văn của em tương đối dài, nên hôm nay em xin phép trình bày tổng quan trong khoảng 10 đến 12 phút, tập trung vào ý tưởng của phương pháp đề xuất, cơ sở toán học và những kết quả thực nghiệm chính.

Một số nội dung chi tiết về công thức và quá trình chứng minh em xin phép lược qua. Trong quá trình trình bày, nếu có phần nào cần làm rõ thì thầy cứ ngắt lời em để mình trao đổi thêm ạ.

### 1. Bối cảnh

Đề tài luận văn của em là *Bảo vệ tính riêng tư về quỹ đạo cho người dùng dịch vụ dựa trên vị trí*.

Cụ thể, em tập trung vào trường hợp người dùng liên tục truy vấn các địa điểm quan tâm trong quá trình di chuyển, chẳng hạn như tìm kiếm các trạm sạc còn khả dụng trên hành trình.

### 2. Hai vấn đề, hai đóng góp

Trong quá trình khảo sát, em nhận thấy hai vấn đề chính.

Thứ nhất, sự khác biệt về mục tiêu bảo vệ, mô hình bài toán và các thước đo giữa các công trình khiến việc đánh giá và so sánh gặp nhiều khó khăn. Do đó, đóng góp đầu tiên của em là đề xuất một khung đánh giá chung.

Thứ hai, ngay cả khi từng vị trí riêng lẻ đã được bảo vệ, bên quan sát vẫn có thể khai thác toàn bộ lịch sử truy vấn để suy luận lại quỹ đạo.

Để giải quyết vấn đề này, em đề xuất phương pháp GeoI-BQ với bảo đảm toán học về tính riêng tư cho toàn bộ phiên tương tác.

### 3. Từ các đối chứng đến Geo-I

Một số công trình tiêu biểu mà em khảo sát và sử dụng làm đối chứng trong thực nghiệm bao gồm TransProtect, Semantic Correlation và Fake-query Insertion, với những cách tiếp cận khác nhau trong việc tạo vị trí giả và truy vấn giả.

Tuy nhiên, công trình mà em muốn giới thiệu kỹ hơn là Geo-Indistinguishability, được Andrés và cộng sự đề xuất năm 2013, sau đây em xin gọi tắt là Geo-I.

Đây cũng là nền tảng cho phương pháp mà em đề xuất.

Ý tưởng cốt lõi của Geo-I là bảo vệ vị trí thông qua quá trình ngẫu nhiên hóa có kiểm soát.

Cụ thể, giả sử người dùng có thể đang đứng ở vị trí A hoặc vị trí B.

Thay vì công bố vị trí thật, thiết bị sẽ tạo ra một vị trí giả Z thông qua một phân phối xác suất.

Điểm đặc biệt là xác suất sinh ra cùng một vị trí giả Z từ A và B phải đủ tương đồng theo một giới hạn toán học xác định.

Hai vị trí thật càng gần nhau thì yêu cầu về sự tương đồng giữa hai phân phối càng cao, khiến bên quan sát càng khó phân biệt người dùng thực sự đang ở A hay B.

Đây chính là nguyên lý mà em kế thừa trong phương pháp GeoI-BQ.

### 4. Khung đánh giá

Đối với đóng góp đầu tiên, em hệ thống hóa bài toán dựa trên những thông tin mà bên quan sát có thể tiếp cận và những mục tiêu mà họ muốn suy luận.

Từ đó, em xây dựng bốn nhóm mục tiêu bảo vệ với mười kịch bản suy luận.

Các phương pháp được đối chiếu trên cùng hành trình và cửa sổ quan sát tương ứng, thông qua ba khía cạnh chính là tính riêng tư, chất lượng dịch vụ và chi phí truy vấn.

### 5. Vì sao phải tách ba bước?

Đối với đóng góp thứ hai, em đề xuất phương pháp GeoI-BQ.

Điểm mạnh của Geo-I là cung cấp một bảo đảm riêng tư chặt chẽ về mặt toán học. Tuy nhiên, khi áp dụng trực tiếp cơ chế này vào bài toán truy vấn liên tục, chúng ta gặp phải hai vấn đề.

Thứ nhất, mặc dù từng vị trí riêng lẻ đã được bảo vệ, mức độ tiết lộ thông tin vẫn có thể tích lũy theo số lần truy vấn.

Thứ hai, vị trí giả được tạo ra thông qua quá trình ngẫu nhiên hóa có thể nằm khá xa vị trí thật của người dùng, từ đó ảnh hưởng đến chất lượng dịch vụ.

Do đó, em muốn kế thừa nguyên lý ngẫu nhiên hóa có kiểm soát của Geo-I, đồng thời giải quyết hai vấn đề này thông qua ba bước thiết kế chính, bao gồm bảo vệ thông tin vị trí, lập kế hoạch truy vấn và cuối cùng là truy hồi và xử lý kết quả tại thiết bị.

### 6. Chọn và giữ mốc

Ở bước đầu tiên, em sử dụng một cơ chế lấy mẫu gọi là REM để tạo ra một mốc vị trí giả Z theo nguyên lý của Geo-I.

Cụ thể, em xây dựng một phân phối xác suất trên các trạng thái đường, trong đó những trạng thái càng gần GPS thật sẽ có trọng số càng cao. Sau đó, thiết bị lấy mẫu ngẫu nhiên một mốc Z từ phân phối này.

Trong quá trình người dùng di chuyển, nếu GPS thật vẫn ở gần mốc Z cũ, chúng ta có thể ưu tiên giữ lại mốc này. Ngược lại, khi người dùng di chuyển ra xa, xác suất tạo mốc mới sẽ tăng lên.

Tuy nhiên, do bản thân bước kiểm tra này cũng sử dụng GPS thật và có khả năng tiết lộ thông tin vị trí, em cộng thêm nhiễu được lấy mẫu từ phân phối Laplace vào khoảng cách trước khi thực hiện phép so sánh với một ngưỡng xác định.

Cơ chế này được gọi là Noisy Reuse.

Cả hai quá trình trên đều được thiết kế để thỏa mãn Geo-I và được kiểm soát trong một ngân sách riêng tư chung cho toàn bộ phiên.

### 7. Từ mốc đến belief

Như em đã đề cập ban đầu, do Z là một mốc được tạo ra thông qua quá trình ngẫu nhiên hóa, việc sử dụng trực tiếp mốc này để truy vấn có thể ảnh hưởng đến chất lượng dịch vụ.

Chính vì vậy, em xây dựng một phân phối xác suất gọi là belief, biểu diễn khả năng vị trí thật của người dùng nằm tại từng khu vực trên mạng đường.

Về mặt trực giác, nếu REM cho phép em tính xác suất sinh ra một mốc Z khi biết GPS thật, thì em có thể đặt ra bài toán ngược lại. Đó là khi đã quan sát được mốc Z, GPS thật có khả năng nằm ở đâu?

Do đã biết quy luật xác suất sinh ra Z, kết hợp với lịch sử các mốc đã được bảo vệ và mô hình chuyển động, em có thể sử dụng Bayesian Filtering để ước lượng phân phối này mà không cần truy cập trực tiếp GPS thật một lần nữa.

### 8. Từ belief đến đoạn truy vấn

Sau khi có belief, em sử dụng phân phối này để đánh giá các đoạn truy vấn Q khả thi đã được xây dựng dựa trên thông tin công khai.

Mỗi đoạn Q bao gồm ba khung truy vấn liên tiếp, mỗi khung có năm tọa độ. Những đoạn có khả năng thu hồi được nhiều POI phù hợp với vị trí ước lượng của người dùng sẽ được ưu tiên hơn.

Tuy nhiên, một vấn đề khác lại phát sinh.

Nếu chúng ta luôn lựa chọn đoạn Q có điểm đánh giá cao nhất, một phần thông tin về belief có thể bị tiết lộ thông qua chính quyết định lựa chọn này.

Do đó, em tiếp tục áp dụng nguyên lý ngẫu nhiên hóa có kiểm soát.

Cụ thể, em xây dựng một phân phối xác suất nền trên tập các đoạn Q khả thi, sau đó cho phép belief điều chỉnh phân phối này trong một giới hạn xác định.

Chẳng hạn, nếu ban đầu hai phương án A và B đều có xác suất được lựa chọn là 50%, sau khi xét đến belief, mặc dù A được đánh giá tốt hơn, em chỉ tăng xác suất lựa chọn A lên 55%, trong khi B vẫn có 45% cơ hội được lựa chọn.

Cuối cùng, thiết bị lấy mẫu một phương án theo phân phối vừa được điều chỉnh.

Cơ chế này được gọi là Query Kernel.

### 9. Xử lý trên thiết bị

Cuối cùng là bước thứ ba, tương đối đơn giản.

Thiết bị gửi các truy vấn Q đến máy chủ, đồng thời truy vấn nhiều loại địa điểm để tránh tiết lộ trực tiếp nhu cầu tìm kiếm thực sự của người dùng.

Các kết quả trả về được tổng hợp, loại trùng và lưu vào bộ nhớ đệm.

Do GPS thật và nhu cầu riêng vẫn được giữ trên thiết bị, em có thể sử dụng những thông tin này để lọc và xếp hạng lại kết quả ngay tại local.

**[Chuyển sang phần chứng minh]**

Như vậy, chúng ta có thể thấy GeoI-BQ thực hiện ngẫu nhiên hóa có kiểm soát tại hai giai đoạn chính, bao gồm quá trình tạo và cập nhật mốc Z, và quá trình lựa chọn đoạn truy vấn Q.

Đây cũng chính là hai thành phần mà em tập trung xây dựng bảo đảm toán học về tính riêng tư.

*Lời tham khảo khi thầy hỏi sâu. Khi tập trong 1 phút 40 giây, dùng bản ngắn ở trang 3.*

### 10. Chiến lược chứng minh tính riêng tư

Sau khi đã trình bày kiến trúc và cách thức hoạt động của GeoI-BQ, em xin đi vào phần phân tích toán học về tính riêng tư của phương pháp.

Như em đã giới thiệu ban đầu, nguyên lý của Geo-I là giới hạn khả năng phân biệt hai vị trí thật khác nhau thông qua cùng một đầu ra quan sát được.

Ở đây, em mở rộng nguyên lý này lên cấp độ quỹ đạo.

Cụ thể, giả sử người dùng có thể di chuyển theo hai quỹ đạo X và X′. Em muốn xác định xem xác suất để máy chủ quan sát được cùng một chuỗi tương tác O từ hai quỹ đạo này có thể chênh lệch nhau tối đa bao nhiêu lần.

Tỷ số này được gọi là likelihood ratio. Tỷ số càng gần 1 thì việc quan sát chuỗi tương tác càng ít giúp máy chủ phân biệt hai quỹ đạo.

Để giới hạn tỷ số này, em tiếp cận theo hai hướng.

**[Nhánh thứ nhất — GPS, màu cam]**

Ở hướng thứ nhất, nếu nhìn lại kiến trúc, chúng ta có thể thấy trong quá trình tạo truy vấn có hai thành phần trực tiếp sử dụng GPS thật, đó là REM và Noisy Reuse.

Do đó, em lần lượt chứng minh hai cơ chế này đều thỏa mãn Geo-I.

Tiếp theo, do mức độ tiết lộ thông tin có thể tích lũy qua nhiều lần sử dụng GPS, em áp dụng tính chất hợp thành của Geo-I, kết hợp với cơ chế kiểm soát ngân sách riêng tư để giới hạn mức tiết lộ của toàn bộ phiên.

Các bước tiếp theo, bao gồm tính toán belief và lựa chọn truy vấn, chỉ sử dụng thông tin đã được bảo vệ cùng với dữ liệu công khai, nên có thể kế thừa bảo đảm này thông qua tính chất hậu xử lý.

**[Nhánh thứ hai — Query, màu xanh lá]**

Tuy nhiên, cận Geo-I có một đặc điểm là khi khoảng cách giữa hai quỹ đạo càng lớn, cận bảo đảm càng trở nên lỏng.

Do đó, em tiếp tục xây dựng một cận thứ hai từ phía đầu ra.

Như em đã trình bày ở bước Query Kernel, belief chỉ được phép điều chỉnh xác suất lựa chọn các đoạn Q trong một phạm vi giới hạn.

Điều này có nghĩa là với cùng lịch sử công khai và cùng tập ứng viên, ngay cả khi hai quỹ đạo tạo ra hai phân phối belief rất khác nhau, xác suất lựa chọn cùng một đoạn Q vẫn không thể chênh lệch tùy ý.

Em tiếp tục phân bổ ngân sách cho các lần lựa chọn Q theo một dãy giảm dần có tổng hữu hạn, từ đó xây dựng được một cận cho toàn bộ phiên, độc lập với khoảng cách giữa hai quỹ đạo.

*Lời tham khảo để giải thích biểu đồ. Khi tập trong 1 phút 20 giây, dùng bản ngắn ở trang 3.*

### 11. Kết hợp hai cận và diễn giải theo Bayes

Như vậy, sau hai hướng chứng minh vừa rồi, em thu được hai cận bảo đảm riêng tư cho cùng một likelihood ratio.

Nếu quan sát biểu đồ bên trái, trục hoành thể hiện khoảng cách lớn nhất giữa hai vị trí tại cùng một thời điểm trên hai quỹ đạo. Trục tung thể hiện cận trên của log likelihood ratio.

**[Đường màu cam — Cận GPS]**

Đường màu cam thể hiện cận thu được từ Geo-I.

Có thể thấy, khi hai quỹ đạo ở gần nhau, cận này rất chặt. Tuy nhiên, khi khoảng cách tăng lên, mức chênh lệch xác suất được cho phép cũng tăng theo.

**[Đường màu xanh lá — Cận Query]**

Trong khi đó, đường màu xanh lá thể hiện cận thu được từ Query Kernel.

Do cận này độc lập với khoảng cách giữa hai quỹ đạo nên nó duy trì một giới hạn cố định, kể cả khi hai quỹ đạo cách nhau rất xa.

**[Đường màu xanh dương — Kết hợp hai cận]**

Vì cả hai cận đều đồng thời đúng cho cùng một likelihood ratio, em có thể chọn cận chặt hơn tại mỗi khoảng cách. Đường màu xanh dương đi theo cận GPS đến giao điểm khoảng 3,874 mét, rồi theo cận Q.

Với cấu hình hiện tại và dưới các giả thiết của mô hình, em chứng minh được likelihood ratio của toàn bộ phiên luôn nhỏ hơn 2,437372.

**[Ý nghĩa thực tế — 70,91%]**

Vậy con số này có ý nghĩa gì?

Giả sử ban đầu máy chủ đang cân nhắc hai khả năng, người dùng di chuyển theo quỹ đạo A hoặc quỹ đạo B, với xác suất mỗi bên đều bằng 50%.

Sau khi quan sát toàn bộ lịch sử tương tác, máy chủ có thể cập nhật lại nhận định của mình.

Tuy nhiên, theo định lý Bayes và cận likelihood ratio vừa chứng minh, mức độ tin tưởng của máy chủ vào một trong hai quỹ đạo vẫn không thể vượt quá khoảng 70,91%. Khi đó, xác suất của quỹ đạo còn lại vẫn ít nhất khoảng 29,09%.

Đây là một bảo đảm toán học về mức độ mà thông tin quan sát được có thể làm thay đổi nhận định ban đầu của máy chủ.

Còn khả năng suy luận chính xác vị trí của người dùng trong thực tế sẽ được em đánh giá riêng ở phần thực nghiệm.

### Sáu câu hỏi để nhớ mạch chứng minh ở slide 10–11

**1. Ta cần chứng minh điều gì?**

Giới hạn tỷ số xác suất sinh cùng một lịch sử từ hai quỹ đạo trong cùng bối cảnh công khai. Khi LR bằng 1, quan sát ấy không làm thay đổi tỷ lệ cược giữa hai giả thuyết.

**2. Vì sao phải chứng minh cả REM và Noisy Reuse?**

Cả hai đều đọc GPS thật khi tạo truy vấn. Quyết định giữ hay đổi mốc cũng có thể tiết lộ xe đã đi xa đến đâu.

**3. Vì sao cần ngân sách GPS?**

Từng lần sử dụng GPS đều có thể tiết lộ thêm thông tin. Phép hợp thành cho biết cách cộng chi phí, còn ngân sách đặt giới hạn cho tổng đó.

**4. Vì sao cần thêm cận từ Query Kernel?**

Cận GPS lỏng dần khi hai tuyến xa nhau. Với cùng lịch sử công khai và tập ứng viên, ta giới hạn ảnh hưởng của belief lên từng lựa chọn rồi cộng dồn với ngân sách hữu hạn.

**5. Vì sao chọn cận nhỏ hơn?**

Cả hai cận cùng đúng cho một tỷ số xác suất. Trên hình, đường xanh dương theo cận GPS tới 3,874 m rồi chuyển sang cận Q chung cho mọi độ dài phiên.

**6. 70,91% có ý nghĩa gì?**

Với đúng hai giả thuyết ban đầu 50/50, tỷ lệ cược hậu nghiệm tối đa xấp xỉ 2,437372 trên 1, tương ứng khoảng 70,91% và 29,09%. Nếu xác suất ban đầu khác, cận hậu nghiệm cũng thay đổi.

### 12. Giới hạn của bảo đảm chất lượng

Bên cạnh tính riêng tư, em cũng phân tích chất lượng dịch vụ về mặt toán học và thu được ba kết quả chính.

Thứ nhất, việc sử dụng belief để điều chỉnh xác suất truy vấn luôn duy trì hoặc cải thiện kỳ vọng của điểm lập kế hoạch. Tuy nhiên, do điểm này được tính dựa trên vị trí ước lượng, nó chưa chắc đã phản ánh chính xác chất lượng dịch vụ tại GPS thật.

Đây là một kết quả khá quan trọng khi em phân tích thực nghiệm ở phần sau.

Thứ hai, tại cùng vị trí và nhu cầu tìm kiếm, việc mở rộng bộ nhớ địa điểm sẽ duy trì hoặc cải thiện Recall nếu dữ liệu còn hiệu lực và được xếp hạng nhất quán.

Thứ ba, mức chênh lệch tuyệt đối về chất lượng kỳ vọng giữa phương pháp sử dụng belief và phương án chỉ sử dụng phân phối nền công khai được giới hạn dưới **5,53 điểm phần trăm** với cấu hình hiện tại.

Để đánh giá chất lượng thực tế và những chi phí phải đánh đổi, em tiếp tục thực hiện các thí nghiệm đối chiếu.

### 13. Thiết kế đối chiếu

Em sử dụng SUMO mô phỏng 384 chuyến đi trên mạng đường Bắc Kinh, với hơn 66 nghìn trạng thái đường và 418 địa điểm thuộc sáu loại khác nhau.

Em đối chiếu GeoI-BQ với năm phương pháp khác, bao gồm GPS thật, REM-Z và ba phương pháp được điều chỉnh từ các công trình liên quan.

Dữ liệu được phân chia theo nhóm tuyến để phục vụ huấn luyện, lựa chọn mô hình suy luận và kiểm thử.

Mỗi phương pháp được đánh giá trên 120 lượt chạy, đồng thời sử dụng Cluster Bootstrap với 10 nghìn lần lấy mẫu lại theo nhóm tuyến để ước lượng khoảng tin cậy 95%.

### 14. Một gói và cả phiên

Trong phần thực nghiệm, em tập trung vào năm kịch bản liên quan trực tiếp đến khả năng suy luận vị trí và quỹ đạo của người dùng.

Đầu tiên, em đối chiếu S1 và S3. Cả hai đều hướng đến việc xác định vị trí người dùng tại cùng một thời điểm, nhưng S1 chỉ sử dụng một gói truy vấn, trong khi S3 sử dụng toàn bộ lịch sử.

Một kết quả đáng chú ý là phương pháp Fake-query Insertion.

Khi chỉ quan sát một gói truy vấn, tỷ lệ định vị thành công trong bán kính 100 mét là khoảng 53%, với sai số trung bình hơn 1,2 kilômét.

Tuy nhiên, khi được quan sát toàn bộ phiên, tỷ lệ này tăng lên gần 99%, đồng thời sai số trung bình giảm xuống chỉ còn khoảng 13 mét.

Kết quả này minh họa rất rõ cho motivation ban đầu của luận văn về sự khác biệt giữa bảo vệ từng vị trí và bảo vệ toàn bộ quỹ đạo.

Đối với GeoI-BQ, tỷ lệ định vị thành công trong cả hai kịch bản đều ở mức khoảng 0,188%, với sai số trung bình khoảng 2,1 kilômét.

Nếu so với phương án chỉ công bố trực tiếp mốc REM-Z, tỷ lệ định vị thành công giảm từ khoảng 18,5% xuống còn 0,188%.

Tiếp theo, đối với ba kịch bản S2, S9 và S10, tương ứng với việc suy luận vị trí trung bình trong phút cuối, điểm xuất phát và điểm kết thúc của hành trình, REM-Z vẫn có tỷ lệ định vị thành công lần lượt là 37,5%, 5,83% và 35%.

Trong khi đó, với GeoI-BQ, các bộ suy luận được đánh giá không ghi nhận lần định vị thành công nào trên tập kiểm thử ở cả ba kịch bản này.

### 15. Khi nào dự đoán sai mới có ý nghĩa?

Ngoài năm kịch bản chính, em cũng thực hiện một số thí nghiệm mở rộng về khả năng liên kết hành trình, dự đoán chuyển động và khai thác thông tin tương quan.

Một điểm em muốn nhấn mạnh là việc bên quan sát dự đoán sai chưa chắc đã phản ánh hiệu quả của phương pháp bảo vệ.

Chẳng hạn, ở S5, trước thời điểm rẽ, ngay cả GPS thật cũng chỉ cho độ chính xác 50%.

Tuy nhiên, ở S6, sau khi đã xuất hiện tín hiệu rẽ, GPS thật cho phép xác định đúng đích đến trong 100% các lượt thử, trong khi GeoI-BQ chỉ đạt khoảng 51%.

Ngoài ra, kết quả S8 cũng cho thấy thông tin GPS thật từ người đi cùng có thể làm lộ vị trí người dùng, qua đó thể hiện giới hạn của mô hình bảo vệ hiện tại.

**Các insight phụ để hiển thị trên slide, không cần đọc toàn bộ:**

- **S4:** Liên kết nhóm tuyến đạt Balanced Accuracy 47,5%. Chưa đủ nhãn để kết luận về danh tính.

- **S5:** Raw GPS 50%, GeoI-BQ 52,5%. Chưa tách được tác dụng của defense.

- **S6:** Raw GPS 100%, GeoI-BQ 50,83%.

- **S7:** Thay đổi nhu cầu tìm kiếm không làm thay đổi nội dung gửi đi trong giao diện chung đã kiểm tra.

- **S8:** GPS thật của người đồng hành có thể làm Hit100 đạt 100% khi hai người trùng vị trí.

### 16. Chất lượng và chi phí

Sau khi đánh giá tính riêng tư, câu hỏi tiếp theo là người dùng phải đánh đổi điều gì để đạt được mức độ bảo vệ như vậy.

Về chất lượng dịch vụ, GeoI-BQ đạt Recall@5 trung bình khoảng **99,6%** trên bốn nhu cầu tìm kiếm khác nhau, thấp hơn ba phương pháp được điều chỉnh từ các công trình liên quan khoảng 0,4 điểm phần trăm.

Tuy nhiên, trong một phiên 600 giây, phương pháp sử dụng 155 lượt truy vấn theo tọa độ, gấp năm lần REM-Z, tương đương Semantic Correlation và thấp hơn Fake-query Insertion.

Như vậy, trong điều kiện thực nghiệm hiện tại, sự đánh đổi đáng chú ý nhất so với REM-Z nằm ở chi phí truy vấn, trong khi chất lượng dịch vụ vẫn được duy trì ở mức cao.

### 17. Vì sao Recall cao?

Một câu hỏi mà em đặc biệt quan tâm là tại sao GeoI-BQ có thể đạt Recall cao như vậy và từng thành phần trong kiến trúc thực sự đóng góp bao nhiêu.

Qua quá trình thực hiện ablation study, em nhận thấy ba kết quả chính.

Thứ nhất, việc sử dụng bộ nhớ tích lũy trong toàn bộ phiên giúp Recall tăng khoảng 2,8 điểm phần trăm.

Thứ hai, việc tăng số lượng địa điểm được trả về từ 30 lên 60 cho mỗi loại tại mỗi tọa độ giúp Recall tăng hơn 5 điểm phần trăm.

Thứ ba, một kết quả khá thú vị là khi loại bỏ hoàn toàn ảnh hưởng của belief lên quyết định lựa chọn Q, phương án Public-base lại đạt Recall cao hơn GeoI-BQ khoảng 0,116 điểm phần trăm.

Kết quả này có vẻ trái với kỳ vọng ban đầu, nhưng phù hợp với phân tích toán học mà em vừa trình bày. Việc cải thiện điểm lập kế hoạch chưa chắc đã dẫn đến sự cải thiện về chất lượng dịch vụ thực tế.

Khi kiểm tra sâu hơn, em nhận thấy ngay từ gói truy vấn đầu tiên, thiết bị đã thu hồi được gần 91% toàn bộ danh mục địa điểm. Đến cuối phiên, tỷ lệ này đạt gần 99,5%.

Do đó, dư địa để cải thiện chất lượng dịch vụ thông qua việc thích nghi theo vị trí có thể đã trở nên khá nhỏ.

Đây cũng là lý do em muốn tiếp tục kiểm chứng phương pháp trên những danh mục địa điểm lớn hơn và có tính động cao hơn trong tương lai.

### 18. Kết luận

Từ những kết quả trên, em nhận thấy phương pháp vẫn cần được kiểm chứng thêm trên dữ liệu thực tế, những danh mục địa điểm có tính động và những hành trình dài hơn, đặc biệt là sau thời điểm ngân sách GPS đã cạn.

Tóm lại, luận văn có hai đóng góp chính, bao gồm khung đánh giá chung cho bài toán bảo vệ quỹ đạo và phương pháp GeoI-BQ với bảo đảm toán học cho toàn bộ phiên tương tác.

Kết quả thực nghiệm cho thấy phương pháp có khả năng hạn chế đáng kể việc suy luận vị trí trong các kịch bản đã đánh giá, đồng thời duy trì chất lượng truy hồi cao với chi phí truy vấn bổ sung.

Dạ, trên đây là những nội dung chính trong luận văn của em.

Em xin cảm ơn thầy và rất mong nhận được những nhận xét, góp ý của thầy để em có thể tiếp tục hoàn thiện luận văn của mình ạ.
