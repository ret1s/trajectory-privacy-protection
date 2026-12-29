# GeoI-BQ · Review

Bản phản biện riêng tháng 12/2026. Bộ bảo vệ chính thức ở thư mục `../beamer/` giữ nguyên.

- [Trình chiếu](review_presenter.pdf) gồm 18 slide trên 73 trang PDF. Sau trang bìa, mỗi slide bắt đầu bằng tiêu đề. Dùng phím sang phải để mở từng ý.
- [Bản đọc](review.pdf) có 18 trang, mỗi trang hiện toàn bộ một slide.
- [Lời nói](review_script.pdf) có 4 trang đầu để tập trong 11 phút 40 giây, chưa tính lời chào và trao đổi. Từ trang 5 là bản đầy đủ có hình. [Bản Markdown](review_script.md) dùng để đọc và ghi chú.
- [Phụ lục](review_appendix.pdf) trích nguyên văn chương 3, chương 4, tài liệu tham khảo và phụ lục A–D của luận văn. Mở dấu trang PDF để tra từng mục.

## Mốc tập nói

| Thời gian | Slide | Trang trình chiếu | Nội dung |
|---|---|---|---|
| 0:00–0:40 | 1–2 | 1–4 | Bài toán và hai đóng góp |
| 0:40–1:40 | 3 | 5–8 | Các nghiên cứu đối chứng và Geo-I |
| 1:40–2:05 | 4 | 9–11 | Khung đánh giá |
| 2:05–5:05 | 5–9 | 12–32 | Từ GPS đến danh sách địa điểm |
| 5:05–7:35 | 10–12 | 33–45 | Hai cận riêng tư và ý nghĩa của bảo đảm chất lượng |
| 7:35–8:10 | 13 | 46–50 | Thiết kế đối chiếu |
| 8:10–11:10 | 14–17 | 51–69 | Kết quả và vai trò của từng thành phần |
| 11:10–11:40 | 18 | 70–73 | Giới hạn và kết luận |

## Tra cứu khi trao đổi

Số trang dưới đây đếm từ trang đầu của tệp phụ lục PDF, khác với số in ở chân trang luận văn.

| Trang PDF | Nội dung |
|---|---|
| 1–10 | Giả thiết, thiết kế, tham số, ví dụ chạy nhiều bước |
| 11–18 | Chứng minh cho cả phiên và diễn giải theo Bayes |
| 19–23 | Kỳ vọng chất lượng và điều kiện áp dụng |
| 24–28 | Dữ liệu mô phỏng, cách đo và đối chứng |
| 29–31 | Bảng kết quả chính, chi phí và thước đo của các nghiên cứu trước |
| 32–37 | S4–S8 |
| 38–41 | Vai trò từng thành phần và giới hạn |
| 42–43 | Tài liệu tham khảo |
| 44–51 | Khoảng tin cậy, bộ suy luận và các bảng bổ sung |

## Biên dịch

Chạy trong thư mục này. Hai bản slide dùng lại logo, bản đồ và sơ đồ ở `../beamer/`, cùng hai hình REM và belief ở `../architecture_review/figures/`. Biên dịch bản đọc trước kịch bản vì kịch bản trích hình từ bản đọc.

```sh
tectonic review.tex
tectonic review_presenter.tex
tectonic review_script.tex
python3 build_appendix.py
```

Bước cuối cần thư viện Python `pypdf` và tệp `artifacts/reports/graduation_thesis.pdf`. Khi sửa lời nói, cập nhật cả `review_script.tex` và `review_script.md`.
