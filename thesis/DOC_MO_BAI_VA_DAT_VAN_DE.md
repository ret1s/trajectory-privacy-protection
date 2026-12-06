# Từ một lần tìm nhà thuốc đến bài toán bảo vệ quỹ đạo

*Tài liệu đọc để viết phần Giới thiệu của luận văn GeoI-BQ.*

Ví dụ tìm nhà thuốc trong bản thảo hiện tại đủ sức dẫn cả chương. Một người cần biết có thể ghé đâu trước khi qua cầu. Điện thoại cần vị trí khá chính xác để trả lời, nhưng liệu máy chủ có cần biết chính xác như vậy không? Nếu người đó hỏi lại sau khi qua cầu, điều gì vừa thay đổi đối với người có thể xem cả hai lần hỏi? Cùng một tình huống đã gợi ra ba vấn đề của luận văn: chất lượng câu trả lời, thông tin phải gửi đi và khả năng suy luận theo thời gian.

Tài liệu này đọc 16 công trình theo những câu hỏi ấy. Nếu chỉ đọc bốn bài trước, hãy đọc **Casper** để hình dung dịch vụ cần trả lời gì, **Chow và Mokbel (2007)** để thấy điều thay đổi khi truy vấn lặp lại, **Andrés và cộng sự (2013)** để hiểu vì sao cần một ràng buộc xác suất và **Shokri và cộng sự (2011)** để hiểu vì sao so sánh phương pháp cần bắt đầu từ tác vụ suy luận. Các đoạn về từng bài là diễn giải bằng tiếng Việt. Ví dụ về nhà thuốc, cây cầu và những đoạn viết thử ở cuối là gợi ý riêng cho luận văn.

## 1. Người ta bắt đầu từ tình huống nào?

### Gruteser và Grunwald (2003) · Hỏi giờ xe buýt có thể tiết lộ địa chỉ nhà như thế nào?

Một ứng dụng cần biết người dùng đang ở khu nào để báo những chuyến xe buýt sắp đến. Tác giả đặt thêm một chi tiết nhỏ: người dùng mở ứng dụng khi xe vẫn đỗ trước nhà. Chỉ từ tọa độ dùng để tìm xe buýt, bên cung cấp dịch vụ đã có thể tra ra địa chỉ rồi đối chiếu với thông tin về chủ nhà. Nếu truy vấn tiếp tục dọc đường, họ còn có thể theo dõi chuyển động. Từ sự chênh lệch giữa độ chính xác mà GPS cung cấp và độ chính xác mà dịch vụ cần, tác giả đề xuất điều chỉnh độ phân giải không gian hoặc thời gian để một quan sát có thể tương ứng với nhiều người. [Đọc phần Introduction của Gruteser và Grunwald](https://www.usenix.org/legacy/event/mobisys03/tech/full_papers/gruteser/gruteser_html/node1.html)

**Điều đáng học khi viết:** tác giả chỉ cần nói *người dùng mở ứng dụng ở đâu*. Chi tiết đó giải thích được cả nguồn thông tin lẫn cách người quan sát có thể nối tọa độ với đời sống thực. Trong luận văn, một lần hỏi ngay khi rời nhà có thể làm nhiệm vụ tương tự và chuẩn bị tự nhiên cho kịch bản suy luận điểm đầu.

### Mokbel, Chow và Aref (2006) · Casper bắt đầu từ hai phía của cùng một truy vấn

Phần mở đầu đặt cạnh nhau những nhu cầu quen thuộc như tìm nhà hàng gần nhất và nhận tin kẹt xe trên tuyến sắp đi. Dịch vụ trả lời được vì biết vị trí của người hỏi. Nhưng nếu người dùng đã lấy bí danh mà vẫn đứng ở nhà khi hỏi quán ăn gần nhất, chính tọa độ ấy có thể gợi ra họ là ai. Casper thay tọa độ bằng một vùng. Quyết định này lập tức tạo việc cho phía xử lý truy vấn: nhà hàng gần nhất với người ở mép đông có thể khác nhà hàng gần nhất với người ở mép tây. Máy chủ vì vậy cần tìm tập kết quả ứng viên để phía tin cậy chọn đáp án. [Đọc phần 1 và sơ đồ hệ thống của Casper](https://www.vldb.org/conf/2006/p763-mokbel.pdf)

Đây là cách dẫn hợp với GeoI-BQ nhất. Sau câu “thiết bị giữ GPS thật”, người đọc có quyền hỏi ngay “vậy máy chủ trả về những gì để điện thoại còn chọn được nhà thuốc?”. Trả lời câu ấy sẽ giúp họ hiểu vì sao mô hình có bước truy hồi địa điểm riêng. Casper dùng vùng che và một thành phần ẩn danh tin cậy; luận văn đặt cơ chế chọn điểm truy vấn trên thiết bị.

### Chờ đến lần hỏi thứ hai · Chow và Mokbel (2007)

Hai tác giả đảo một giả thiết quen thuộc. Trong một số dịch vụ, vị trí của những người tham gia đã được biết, nhưng *ai đã đặt một truy vấn cụ thể* vẫn là điều cần giữ kín. Với truy vấn liên tục, những người có thể là chủ của truy vấn ở thời điểm đầu chưa chắc còn phù hợp ở thời điểm sau. Đối chiếu các lần cập nhật có thể thu hẹp tập ứng viên. Bài báo từ đó xây dựng cách lập nhóm và duy trì vùng che khi người dùng di chuyển. [Đọc phần 1 và ví dụ về theo dõi truy vấn của Chow và Mokbel](https://dmlab.cs.umn.edu/new/papers/SSTD07.pdf)

Luận văn hỏi một câu khác: máy chủ đã biết các lượt hỏi thuộc cùng phiên thì có thể suy ra đường đi đến đâu? Có thể mượn cách kể của bài năm 2007 bằng cách cho người đọc thấy lần hỏi thứ hai. Trước khi qua cầu, hai tuyến còn hợp lý. Một lần hỏi phía bên kia sông khiến tuyến qua cầu có vẻ hợp lý hơn. Người đọc lúc này đã hiểu vì sao cần xét lịch sử quan sát trước khi gặp thuật ngữ *transcript*.

### de Montjoye và cộng sự (2013) · Khi nào nên đưa một con số vào mở bài?

Nhóm tác giả xét khả năng phân biệt các dấu vết di chuyển khi người quan sát biết một ít thông tin về nơi chốn và thời gian. Trên tập dữ liệu di động gồm khoảng 1,5 triệu cá nhân, với độ phân giải mà nghiên cứu xét, bốn điểm không gian–thời gian chọn ngẫu nhiên đủ để xác định duy nhất khoảng 95% dấu vết. Giá trị của kết quả này là cho thấy một vài mẩu thông tin có thể thu hẹp đáng kể tập hành trình phù hợp. Để gắn dấu vết duy nhất đó với tên của một người vẫn cần thông tin đối chiếu. [Đọc phần mở đầu và kết quả về tính duy nhất](https://www.nature.com/articles/srep01376)

Nếu dùng trong Chương 1, nên đặt con số sau ví dụ nhà thuốc, đúng lúc người đọc đang tự hỏi liệu việc ghép nhiều quan sát có hệ quả thực tế hay không. Kết quả của bài thuộc về dấu vết di động trong tập nghiên cứu đó. Muốn biết điều gì còn suy ra được khi máy chủ chỉ thấy các truy vấn đã bảo vệ, luận văn phải đặt một phép thử riêng.

## 2. Từ rủi ro đến một câu hỏi có thể chứng minh hoặc kiểm tra

### Andrés và cộng sự (2013) · Người dùng sẵn lòng cho biết đến mức nào?

Một dịch vụ tìm địa điểm có lý do chính đáng để biết khu vực người dùng quan tâm. Điều khó là diễn đạt chính xác ý “biết khoảng đó thôi”. Geo-indistinguishability (Geo-I) chuyển ý này thành một phép so sánh. Hãy xét hai vị trí thật ở gần nhau và cùng một kết quả mà máy chủ có thể nhận. Nếu kết quả ấy thường xuyên xuất hiện từ vị trí thứ nhất nhưng gần như chẳng bao giờ xuất hiện từ vị trí thứ hai, nhìn thấy nó sẽ là bằng chứng mạnh để chọn vị trí thứ nhất. Geo-I giới hạn độ chênh này theo khoảng cách. Bài còn xét chi phí lấy kết quả trên vùng rộng hơn, với ví dụ truy vấn nhà hàng ở Paris và Buenos Aires trong phần đánh giá. [Đọc phần 1 của bài Geo-I, sau đó xem ví dụ truy hồi ở Bảng 1](https://arxiv.org/pdf/1212.1984)

Điểm chuyển sang luận văn nằm ở chữ *kết quả*. Với một lần cập nhật, đó có thể là một tọa độ được công bố. Với cả chuyến, điều nhà cung cấp cầm trong tay là toàn bộ chuỗi truy vấn. Chương 1 chỉ cần giải thích vì sao muốn so xác suất của cùng một chuỗi dưới hai giả thuyết về đường đi. Công thức và các điều kiện để ghép nhiều bước thuộc Chương 3.

### Chatzikokolakis, Palamidessi và Stronati (2014) · Một phút sau có cần tiết lộ thêm vị trí?

Xe đi trên một đoạn đường nên hai lần cập nhật liên tiếp thường có liên hệ. Tương quan này vừa giúp người quan sát suy đoán chuyển động, vừa cho phép thiết bị tận dụng thông tin đã công bố. Nhóm tác giả dùng lịch sử đã bảo vệ để dự đoán vị trí, rồi thực hiện một phép kiểm tra riêng tư để quyết định dùng dự đoán hay tạo kết quả mới. Chính quyết định ấy cũng đáng quan tâm vì nó phụ thuộc vào việc dự đoán gần GPS thật đến đâu. [Đọc phần mở đầu của bài về cơ chế dự đoán](https://petsymposium.org/2014/papers/Chatzikokolakis.pdf)

Đây là tiền đề để giới thiệu ngân sách theo phiên. Trong câu chuyện nhà thuốc, chỉ cần hỏi “nếu xe vẫn đi trên đoạn đường cũ, lần cập nhật kế tiếp phải cung cấp thêm bao nhiêu thông tin?”. Câu hỏi đó dễ tiếp nhận hơn việc đưa một giá trị ngân sách vào trước khi người đọc biết ngân sách dùng để kiểm soát chuyện gì.

### Shokri và cộng sự (2011) · Làm sao nhận ra một biện pháp bảo vệ thực sự có ích?

Các tác giả xuất phát từ khó khăn khi đánh giá những cơ chế đã có. Một kết quả trông mơ hồ đến đâu và một người quan sát có thể đoán đúng đến đâu là hai đại lượng khác nhau. Muốn đo điều thứ hai, cần biết người quan sát có kiến thức ban đầu gì, thấy đầu ra nào, phải đoán bí mật nào và sai bao nhiêu nếu đoán nhầm. Nhóm tác giả xây dựng khung đánh giá theo sai số ước lượng kỳ vọng của đối phương. [Đọc phần 1 của Quantifying Location Privacy, IEEE S&P 2011](https://www.cs.columbia.edu/~lierranli/coms6998-7Spring2014/papers/locpriv_sp2011.pdf)

Đây là chỗ nối sang đóng góp hệ thống hóa. Hãy so hai gói đều có năm tọa độ. Ở cơ chế có trộn GPS thật vào gói, hỏi “đâu là điểm thật trong năm điểm này?” có nghĩa rõ ràng. Ở cơ chế tạo cả năm điểm để truy hồi địa điểm, GPS thật có thể nằm ngoài cả năm. Câu hỏi dùng chung hợp lý hơn là “sau khi xem gói này, người quan sát ước lượng người dùng ở đâu?”. Đến đây mới xuất hiện nhu cầu có hành trình tham chiếu để chấm câu trả lời. Lập luận đó giải thích cả bộ đo lẫn việc xây dựng dữ liệu mà không cần tuyên bố lĩnh vực thiếu dữ liệu.

## 3. Các nghiên cứu gần đây đã thay đổi chi tiết nào của tình huống?

Ba bài đầu dưới đây gần nhất với các phương pháp được điều chỉnh để đối chiếu trong luận văn. Khi đọc, hãy hình dung cùng một người lái xe nhưng phía máy chủ lần lượt nhận **một tọa độ thay thế**, **một tập điểm chứa GPS thật**, hoặc **cả những lượt hỏi hoàn toàn giả**. Mỗi thay đổi đặt ra một câu hỏi suy luận khác.

| Công trình | Tình huống và hướng giải quyết trong bài | Ý có thể dùng để dẫn chuyện |
|---|---|---|
| Yadav và cộng sự (2024), TransProtect | Chuyển động của xe chịu ràng buộc bởi đường sá và lịch sử di chuyển. Bên quan sát biết bối cảnh có thể loại bớt các vị trí khó xảy ra. TransProtect dùng bối cảnh để tạo tọa độ thay thế hợp lý hơn. | Hai tọa độ có thể rất gần trên bản đồ nhưng thuộc hai lối đi tách biệt. Một ví dụ như vậy giải thích được vì sao cần xét mạng đường. [Bài TransProtect](https://arxiv.org/pdf/2409.09495) |
| Liu, Peng và Zhou (2026), tương quan ngữ nghĩa | Một điểm giả có thể thuyết phục ở một lượt hỏi, rồi trở nên khó tin khi xét thứ tự và ý nghĩa của những nơi đã qua. Bài dùng các quan hệ này để chọn điểm giả cho chuỗi truy vấn. | Cho người đọc theo cùng một điểm qua hai thời điểm. Họ sẽ thấy vì sao đếm số điểm giả riêng từng lượt chưa nói hết mức bảo vệ. [Bài về tương quan ngữ nghĩa](https://link.springer.com/article/10.1007/s44443-026-00899-w) |
| Liu, Hu và Zhou (2026), chèn truy vấn giả | Nếu mỗi lượt đều có một điểm thật, người quan sát có thể tìm cách nối một điểm ở lượt trước với một điểm ở lượt sau. Tác giả chèn thêm các lượt toàn điểm giả để làm cho việc ghép đường đi khó hơn. | Cụm “những gì máy chủ thấy” bao gồm cả việc một lượt hỏi đã xảy ra lúc nào. Đây cũng là lý do nên so các phương pháp trong cùng khoảng thời gian. [Bài về chèn truy vấn](https://link.springer.com/article/10.1007/s44443-025-00438-z) |
| Atmaca và cộng sự (2024), tìm trạm sạc xe điện | Người lái cần chọn được trạm sạc dù vị trí gửi ra đã được bảo vệ. Bài kết hợp Geo-I xấp xỉ, các điểm giả và lựa chọn ở phía người dùng. | Đổi câu “dịch vụ còn đủ chính xác không?” thành “người lái còn chọn được trạm phù hợp không?”. Luận văn có thể hỏi tương tự đối với nhà thuốc thuận đường. [Bài về tìm trạm sạc](https://wrap.warwick.ac.uk/id/eprint/183198/) |
| Min và cộng sự (bản tiền công bố 2025), PTPPM | Địa điểm có mức nhạy cảm khác nhau đối với từng người, còn các vị trí liên tiếp chịu ràng buộc của mạng đường. Bài đưa các yếu tố này vào bảo vệ quỹ đạo và phân bổ ngân sách. | Một lần ghé bệnh viện có nhiều cách giải thích. Nên phân biệt dấu hiệu làm phát sinh suy đoán với kết luận về tình trạng sức khỏe. [Bản tiền công bố PTPPM](https://arxiv.org/pdf/2511.21020) |

Bốn công trình sau giúp xác định *biên* của câu chuyện. Chúng đặc biệt hữu ích khi quyết định ý nào nên dành cho Chương 2.

| Công trình | Họ đặt và xử lý bài toán nào? | Hàm ý cho phần Giới thiệu |
|---|---|---|
| Chow và Mokbel (2011), tổng quan về LBS và phát hành dữ liệu | Bài tổng quan phân biệt việc dùng dịch vụ theo vị trí với việc công bố quỹ đạo cho bên khác khai thác. | Chốt ngay bối cảnh của luận văn là **người đang di chuyển và còn cần nhận câu trả lời**. [Bài tổng quan](https://www.kdd.org/exploration_files/v13-01-5-mokbel.pdf) |
| Buchholz và cộng sự (2024), khảo sát có hệ thống về sinh quỹ đạo | Khi sinh dữ liệu để chia sẻ, việc đánh giá phụ thuộc vào đơn vị cần bảo vệ và những đặc điểm cần giữ lại trong dữ liệu. Bài hệ thống hóa các lựa chọn này. | Nói rõ bảo đảm của luận văn áp dụng cho một phiên. Việc ghép nhiều chuyến của cùng người đặt thêm giả thiết. [Bài SoK](https://petsymposium.org/popets/2024/popets-2024-0068.pdf) |
| Wang và cộng sự (2025), CPCROK | Trên đường vắng, một xe đổi bí danh vẫn có thể bị nối với các bản tin trước đó. Bài kết hợp đổi bí danh và bản tin giả trong cơ chế dành cho mạng xe. | Suy ra vị trí và nối các bản tin với cùng phương tiện là hai tác vụ. Muốn đánh giá danh tính người lái còn cần thông tin riêng về người lái. [Bài CPCROK](https://www.mdpi.com/1999-5903/17/4/165) |
| Yue và cộng sự (2025), DP-FETC | Để chia sẻ dữ liệu hành trình, nhóm tác giả sinh các quỹ đạo tổng hợp từ những đặc trưng và tương quan đã được bảo vệ. Chất lượng gắn với những thuộc tính phân tích còn giữ được. | Hai bài cùng nói “utility” có thể đang hỏi hai chuyện khác nhau: tập dữ liệu còn giữ được phân bố hành trình đến đâu, hoặc người đang đi còn tìm được nhà thuốc nào. [Bài DP-FETC](https://www.aimspress.com/article/doi/10.3934/era.2025293) |

## 4. Ba lối vào cho cùng một luận văn

**Mở từ người đi đường.** “Trước khi qua cầu, một người mở bản đồ để tìm nhà thuốc. Có hai nơi ở gần, nhưng chỉ một nơi nằm ngay trên đường về. Để giúp chọn đúng nơi có thể ghé, điện thoại cần biết người đó đang ở phía nào của cây cầu. Câu hỏi là bao nhiêu phần của thông tin ấy thực sự cần chuyển cho bên cung cấp bản đồ?” Mạch này đưa chất lượng dịch vụ vào ngay từ đầu. Sang đoạn hai, chỉ cần cho người dùng tiếp tục di chuyển.

**Mở từ phía máy chủ.** “Một yêu cầu tìm địa điểm kết thúc trên điện thoại khi người dùng chọn được nơi muốn ghé. Ở máy chủ, tọa độ và thời điểm của lượt hỏi vẫn có thể được lưu lại. Một tọa độ gần bệnh viện có nhiều cách giải thích. Nếu những lượt hỏi tiếp theo dần vẽ ra tuyến đi quen thuộc, điều nhà cung cấp có thể suy đoán đã khác.” Mạch này đưa quyền riêng tư lên trước. Đoạn sau cần quay về nhu cầu thực sự của người dùng để giải thích vì sao dịch vụ vẫn cần thông tin vị trí.

**Mở từ một bất đồng trong đánh giá.** “Hai ứng dụng cùng gửi năm tọa độ để bảo vệ một người đang di chuyển. Ứng dụng thứ nhất giấu vị trí thật giữa bốn điểm giả. Ứng dụng thứ hai dùng cả năm điểm để hỏi địa điểm trong khu vực. Nếu yêu cầu người quan sát chọn đúng vị trí thật trong năm điểm, kết quả sẽ nói được gì về ứng dụng thứ hai?” Mạch này hợp với phần mở đầu một bài báo nhấn mạnh đóng góp đánh giá. Trong luận văn, đặt nó sau ví dụ nhà thuốc sẽ giúp người đọc hiểu trước vì sao phép so sánh ấy đáng làm.

## 5. Một mạch viết liền từ tình huống đến bố cục luận văn

*Đoạn viết thử để đọc thành tiếng. Mỗi đoạn trả lời một thắc mắc do đoạn trước để lại.*

Trên đường về nhà, một người muốn tìm nhà thuốc trước khi qua cầu. Một nhà thuốc ở bờ bên kia có thể rất gần nếu đo theo đường thẳng, nhưng muốn ghé lại phải vòng thêm một đoạn. Điều người đi đường mong đợi ở ứng dụng bản đồ là nhận được vài lựa chọn thực sự thuận tiện trong khu vực mình đang đi. Điện thoại có sẵn tọa độ GPS để thực hiện việc đó. Còn phía cung cấp dịch vụ cần biết vị trí chính xác đến mức nào để trả về những lựa chọn hữu ích?

Câu hỏi trở nên đáng quan tâm hơn nếu người dùng tiếp tục tìm kiếm trong chuyến đi. Nhìn riêng lượt hỏi đầu tiên, nhà cung cấp chỉ biết có một yêu cầu từ khu vực quanh cầu. Khi có thêm các lượt hỏi phía bên kia sông, thứ tự và thời điểm của chúng có thể giúp thu hẹp những tuyến đường mà người đó đã đi qua. Ngay cả một điểm đã được làm mờ cũng mang ý nghĩa khác khi đặt cạnh điểm trước và điểm sau nó. Vì vậy, đối tượng cần xem xét là toàn bộ những gì nhà cung cấp quan sát được trong một phiên sử dụng dịch vụ.

Từ đây xuất hiện hai câu hỏi cần trả lời cùng nhau. Sau khi nhìn chuỗi truy vấn, người quan sát còn ước lượng được gì về hành trình thật? Và sau khi vị trí gửi đi đã được bảo vệ, người dùng còn nhận được những địa điểm nào? Các nghiên cứu đã khảo sát trả lời những câu hỏi này trong các điều kiện khác nhau. Có phương pháp gửi một tọa độ thay thế, có phương pháp giấu GPS thật trong tập điểm giả, cũng có phương pháp chèn thêm cả lượt truy vấn. Để đối chiếu chúng, luận văn xác định bí mật cần suy luận và thông tin người quan sát được xem trong từng kịch bản. Các chuyến mô phỏng cung cấp cả đường đi thật lẫn danh sách địa điểm tham chiếu, nhờ đó có thể đánh giá hai phía trên cùng một hành trình.

Tuy vậy, nếu một bộ suy luận đoán sai đường đi trong thí nghiệm, vẫn còn câu hỏi liệu một bộ suy luận tốt hơn có thể khai thác thêm thông tin hay không. Geo-I cho phép tiếp cận câu hỏi ấy bằng xác suất: khi hai vị trí thật ở gần nhau, việc quan sát cùng một đầu ra chỉ được phép làm bằng chứng nghiêng về một vị trí đến một mức giới hạn. Trên nền tảng đó, GeoI-BQ tạo điểm tham chiếu đã bảo vệ trên mạng đường và dùng thông tin đã bảo vệ để chọn các điểm gửi truy vấn. Từ các địa điểm ứng viên do máy chủ trả về, điện thoại chọn và sắp xếp những nơi phù hợp với nhu cầu thật. Bài toán lý thuyết là chỉ ra dưới những điều kiện nào giới hạn suy luận còn giữ được sau nhiều lần gửi. Bài toán thực nghiệm là xem với cách gửi ấy, người dùng tìm được những địa điểm nào và phải trả thêm bao nhiêu chi phí.

Để trả lời, Chương 2 trước hết đối chiếu các công trình theo thông tin mà nhà cung cấp có thể quan sát và tác vụ mà mỗi công trình đánh giá. Những khác biệt đó xác định các yêu cầu thiết kế của GeoI-BQ ở Chương 3, nơi luận văn trình bày cơ chế và phân tích bảo đảm cho cả phiên. Chương 4 kiểm tra hệ quả trên các hành trình mô phỏng, từ khả năng định vị đến chất lượng danh sách địa điểm trả về. Dựa trên hai loại bằng chứng này, Chương 5 kết luận phạm vi mà phương pháp đã giải quyết và những câu hỏi còn mở khi chuyển sang dữ liệu người dùng thực.

## 6. Khi quay lại bản thảo hiện tại

- **Mục 1.1 đã có một ví dụ tốt.** Nên giữ nhà thuốc trước cầu và cho người đọc gặp lại chính người đi đường ấy khi giải thích truy vấn liên tục. Nếu chọn dẫn chứng de Montjoye, dùng nó để trả lời đúng một câu hỏi về sức phân biệt của lịch sử. Các vụ việc thực tế chỉ cần thêm khi muốn giải thích một hệ quả khác, chẳng hạn việc xếp người vào nhóm dù chưa biết tên.
- **Mục 1.2 hợp nhất khi bắt đầu từ hai gói năm điểm.** Từ ví dụ ấy, người đọc sẽ tự thấy cần biết đâu là GPS thật để chấm định vị và đâu là danh sách địa điểm đúng để chấm dịch vụ. Đó là lúc hợp lý để giới thiệu lý do xây bộ dữ liệu kiểm soát được. Quy trình sinh chuyến, nhãn đại diện và công thức đo có chỗ riêng ở Chương 4.
- **Từ mục 1.3 sang 1.4**, thử kết bằng câu “Khi đã xác định mỗi kịch bản cần giữ kín điều gì, bước tiếp theo là xây dựng một cách đánh giá thích hợp và một cơ chế có thể giải thích được mức bảo vệ của nó.” Sau đó nêu đúng hai mục tiêu của luận văn. Kết quả và các giá trị tham số sẽ có ý nghĩa hơn sau khi người đọc hiểu thiết kế.
- **Ở mục 1.5**, có thể đọc thử đoạn cuối của mục 5 trong tài liệu này bên cạnh bảng bố cục hiện tại. Bảng tiện tra cứu; đoạn văn cho người đọc biết vì sao kết quả khảo sát dẫn tới yêu cầu thiết kế, và vì sao sau chứng minh vẫn cần thực nghiệm.

Khi tự viết lại, câu đáng giữ bằng giọng của tác giả nhất là câu trả lời cho câu hỏi này: **Sau khi đọc xong một chương, người đọc còn muốn biết điều gì mà chương kế tiếp có thể trả lời?** Với luận văn này, đó lần lượt là *người quan sát thấy gì*, *điều gì giới hạn khả năng suy luận của họ* và *người dùng còn nhận được dịch vụ tốt đến đâu*.
