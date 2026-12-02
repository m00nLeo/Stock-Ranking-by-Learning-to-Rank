# Giải thích DSR, PBO và cơ sở hiển thị bảng xếp hạng trên hệ thống

Tài liệu này giải thích trực quan hai chỉ số cảnh báo quá khớp chọn mô hình là Deflated Sharpe Ratio (DSR) và Probability of Backtest Overfitting (PBO), kết quả tính trên dữ liệu thực tế thị trường Việt Nam và cơ sở khoa học của bảng xếp hạng hiển thị trên giao diện hệ thống.

## 1. Mục đích của DSR và PBO so với bốn giả thuyết H1 đến H4

DSR và PBO không kiểm định một cặp mô hình cố định như H1 đến H4, mà trả lời câu hỏi ở bước trước đó: trong số nhiều cấu hình ứng viên đã thử trên tập validation, cấu hình được chọn làm tốt nhất có thực sự sở hữu lợi thế ổn định hay chỉ là kết quả của may mắn khi thử nhiều lần.

Có thể hình dung qua ví dụ 20 người cùng tung một đồng xu công bằng 10 lần. Sẽ luôn có một người đạt số lần ngửa cao nhất (ví dụ 8 trên 10) dù không ai có kỹ năng vượt trội. Tương tự, khi thử nghiệm 21 cấu hình mô hình xếp hạng trên tập validation rồi chọn cấu hình có điểm cao nhất, cần đánh giá rủi ro rằng lựa chọn đó chỉ do may mắn chọn mẫu. Bốn giả thuyết H1 đến H4 chỉ so sánh hai đối tượng đã chọn sẵn, còn DSR và PBO đánh giá trực tiếp độ tin cậy của chính quá trình lựa chọn cấu hình.

## 2. Ý nghĩa của chỉ số DSR (Deflated Sharpe Ratio)

Khi không có tín hiệu thật, giá trị Sharpe cao nhất trong số N thử nghiệm ngẫu nhiên vẫn thường dương chỉ nhờ biến động ngẫu nhiên. DSR (Bailey và López de Prado, 2014) đo xác suất từ 0 đến 1 rằng tỷ số Sharpe quan sát được của cấu hình đã chọn thực sự vượt ngưỡng may mắn kỳ vọng sau khi hiệu chỉnh số lần thử nghiệm hiệu dụng, độ dài mẫu, độ lệch và độ nhọn của chuỗi lợi suất.

- DSR gần 1: kết quả vượt xa mức may mắn kỳ vọng, đáng tin cậy hơn.
- DSR gần 0: chưa có bằng chứng tỷ số Sharpe vượt được mức may mắn của việc thử nhiều cấu hình.

Số thử nghiệm hiệu dụng N được điều chỉnh theo tương quan trung bình giữa các cấu hình: nếu nhiều cấu hình tương quan rất cao (cùng đặt cược vào cùng một hướng tín hiệu), số thử nghiệm hiệu dụng sẽ nhỏ hơn nhiều so với số cấu hình thô M.

## 3. Ý nghĩa của chỉ số PBO (Probability of Backtest Overfitting)

Một cấu hình có lợi thế thực sự cần giữ được thứ hạng tốt một cách ổn định giữa các đoạn thời gian khác nhau. PBO (Bailey và cộng sự, 2017) sử dụng phương pháp kiểm chứng chéo đối xứng tổ hợp (CSCV): chia chuỗi lợi suất của tất cả cấu hình trên tập validation thành S khối (S = 8 do tập validation dài 188 phiên), xét mọi cách ghép một nửa số khối làm tập trong mẫu và nửa còn lại làm tập ngoài mẫu, rồi tính tỷ lệ số lần cấu hình đứng đầu trong mẫu lại rơi xuống nửa dưới (hạng tương đối nhỏ hơn hoặc bằng 0,5) ở phần ngoài mẫu.

- PBO gần 0: cấu hình tốt trong mẫu giữ thứ hạng ổn định ngoài mẫu.
- PBO gần 0,5: tương đương xác suất tung đồng xu, thứ hạng trên validation gần như không mang thông tin về hiệu quả ngoài mẫu.
- PBO gần 1: dấu hiệu quá khớp ngược nghiêm trọng.

## 4. Kết quả thực tế DSR và PBO trên hai nhóm tìm kiếm độc lập

DSR và PBO được tính riêng ở kỳ hạn h = 5 phiên cho hai nhóm tìm kiếm tương ứng hai quyết định chọn mô hình độc lập (danh mục top K = 10, chi phí khứ hồi cơ sở 0,60%):

- Nhóm chọn cỗ máy xếp hạng chính (l1_pool, đại diện L1, gắn với RQ1 và H1): gồm M = 21 cấu hình (các tín hiệu đơn giản B2 đến B4, mô hình hồi quy R1 đến R3 và mô hình xếp hạng L1). Tương quan trung bình giữa các cấu hình bằng 0,863, số thử nghiệm hiệu dụng bằng 3,74, Sharpe test không năm hóa bằng -0,0393, ngưỡng may mắn SR_0 bằng 0,0766, cho kết quả DSR = 0,156 và PBO = 0,486.
- Nhóm ablation tích hợp xu hướng (a1_pool, đại diện A1, gắn với RQ4 và H4): gồm M = 4 cấu hình (A0 đến A3). Tương quan trung bình bằng 0,933, số thử nghiệm hiệu dụng bằng 1,20, Sharpe test không năm hóa bằng -0,1275, ngưỡng SR_0 bằng -0,0034, cho kết quả DSR = 0,128 và PBO = 0,429.

RQ2 không tính DSR/PBO riêng vì mô hình F1 vốn nằm trong nhóm l1_pool; RQ3 là phân tích độ nhạy, không phải bước chọn cấu hình. Các giá trị DSR thấp (0,128 và 0,156) cùng PBO gần 0,5 (0,429 và 0,486, vượt xa mức cảnh báo quy ước 0,05) nhất quán với kết quả âm của H1 đến H4. Hai chỉ số này là kết luận hoàn chỉnh về rủi ro chọn mẫu, không kéo theo bước quay lại tối ưu thêm mô hình vì tập test đã đóng băng và chỉ đánh giá một lần.

## 5. Cơ sở hiển thị bảng xếp hạng khi bốn giả thuyết H1 đến H4 không được ủng hộ

Giao diện hệ thống không hiển thị một mô hình đã chứng minh sinh lời, mà hiển thị chính xác đầu ra của cấu hình chính đã đăng ký trước khi mở tập test (mô hình xếp hạng L1 kết hợp tầng xu hướng A1), bất kể kết quả kiểm định sau đó dương hay âm.

Câu hỏi gốc mà giao diện trả lời là: nếu áp dụng đúng quy trình point-in-time đã đóng băng đến một ngày tham chiếu cụ thể, mô hình sẽ xếp thứ tự các mã cổ phiếu và ước lượng điểm xu hướng như thế nào. Để bảo đảm tính minh bạch học thuật, trang Hiệu suất của hệ thống hiển thị song song bảng kết quả lỗ sau chi phí trên toàn giai đoạn test ngay cạnh bảng xếp hạng, kèm câu cảnh báo cố định khẳng định đây là dữ liệu nghiên cứu lịch sử, không phải khuyến nghị đầu tư.
