# GeoI-BQ · Tài liệu đọc trước khi tích hợp vào slide

[Mở bản PDF 15 trang](../../../../output/pdf/geoi_bq_walkthrough.pdf). Trang 1 dành cho phần nói kiến trúc. Trang 2 là ví dụ giả định độc lập. Trang 3–11 lần theo đúng chuyến ở Bảng 3.1. Trang 12–15 nối bằng chứng với điều kiện của các định lý. Các hình trong `figures/` là PDF riêng. Bản presenter, handout và script hiện hành không được tạo lại bởi các lệnh dưới đây.

## Đọc dữ liệu

- [timeline.csv](timeline.csv) chứa 10 nhịp liên tục từ giây 0 tới 180. Đọc hàng 60 trước để thấy sự thay đổi của belief. Hàng 180 là trường hợp giữ mốc. Các trường Q có cả mã làn và tọa độ. Cột likelihood để trống nếu không quan sát, Recall để trống nếu không có đáp án. Chi phí GPS ghi theo đơn vị 0,01 trên mét. Chỉ số khung bắt đầu từ 1, chỉ số ô, POI và ứng viên bắt đầu từ 0.
- [actions.csv](actions.csv) gồm bốn tập ứng viên theo thời gian, mỗi hàng là một đoạn ba khung. Tìm theo cặp `t, index`. Cột `selected` đánh dấu đoạn có chuỗi mã đã lưu. Ở giây 0, nền đều và `new` đếm POI của bộ ban đầu. Từ giây 60, `new` và `potential` là hai thành phần của khối lượng nền. Đọc các cột số nguyên lớn dưới dạng văn bản để tránh mất chữ số trong bảng tính.
- [trace.json.gz](trace.json.gz) chứa các vector đầy đủ theo ô, bảng 36 điểm, điểm g của mọi đoạn, 5 phản hồi theo 6 loại, cache và các danh sách đã xếp hạng. `steps[i].answers[purpose][category].target` dùng tối đa năm ID chuẩn. `local` là toàn bộ ID trả cho người dùng. Đối chiếu mỗi ID với chỉ số trong `pois`. Với chuyến này dữ liệu dịch vụ là tĩnh.
- Các trường `noise`, `noisy_distance`, `gumbels` và `draw` trong các bước liên quan là null vì mẫu ngẫu nhiên gốc không được lưu. Có thể suy ra khoảng chứa số rút, không thể phục hồi số chính xác. Hai khung 200, 220 s chỉ được đối chiếu để nhận diện đoạn bắt đầu ở 180 s. Việc lập thư viện và tính xác suất không dùng các khung tương lai.
- Đây là dữ liệu chẩn đoán trên mô phỏng, có GPS và trạng thái nội bộ. Không dùng tệp này làm đầu vào cho bộ suy luận hay xem là nội dung máy chủ nhận.

## Tái lập từ thư mục gốc

Dùng môi trường benchmark với Python 3.11.17, NumPy 2.4.6, SciPy 1.17.1, sumolib 1.27.1, pyproj 3.7.2, NetworkX 3.6.1, Shapely 2.1.2, scikit-learn 1.7.1, Matplotlib 3.11.2 và các phụ thuộc dự án. Các kiểm tra đối chiếu phiên bản nguồn và dữ liệu trong protocol của `main_depth_20261014_v1`. Nếu phiên bản thuật toán thay đổi, chạy tại commit chứa tài liệu này để kiểm tra đúng bằng chứng.

```sh
python -m experiments.review_geoi_bq_trace
python -m experiments.plot_geoi_bq_trace
mkdir -p output/pdf
tectonic --outdir output/pdf artifacts/defense/2026-12/architecture_review/geoi_bq_walkthrough.tex
```

Bước một kiểm tra hai tệp gia đình tuyến theo biên nhận riêng, dựng các bảng công khai trong `build/pipeline/`, dùng mốc đã lưu để phát lại bộ lọc và kiểm tra 141 đoạn. Bước hai vẽ hình. Bước ba chỉ cần nguồn LaTeX và các hình đã có trong kho. Phần diễn giải và các số làm tròn trong LaTeX được biên soạn cho đúng chuyến này, không tự đổi khi chọn chuyến khác.

## Phạm vi kiểm tra

Đã đối chiếu điểm binary64 với sai số tuyệt đối tối đa cho phép 2e-14, điểm lượng tử nguyên, độ dài các khoảng số nguyên, ngân sách Q, định danh đoạn, tính khả thi của các bước di chuyển, mặt nạ kết quả và chỉ số utility. Không chạy lại bộ sinh GPS hay chọn lại kết quả. Phép phát lại chỉ kiểm tra các trường có bằng chứng trên chuyến này. Nó không chứng nhận cơ chế REM số học hữu hạn, phân phối ngẫu nhiên hay giá trị bảo đảm cho thành phố khác.
