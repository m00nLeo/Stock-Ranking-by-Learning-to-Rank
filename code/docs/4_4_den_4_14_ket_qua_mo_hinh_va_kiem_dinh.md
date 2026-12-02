# Kết quả mô hình xếp hạng, dự báo xu hướng, kiểm định H1 đến H4, độ nhạy RQ3 và SHAP

Tài liệu này tóm tắt toàn bộ kết quả thực nghiệm đã đóng băng trên tập kiểm tra (test) gồm 375 ngày quyết định từ 04/2025 đến 02/10/2026 trên thị trường chứng khoán Việt Nam (HOSE và HNX, 150 mã thanh khoản cao nhất mỗi ngày, 11 đặc trưng giá và khối lượng). Cấu hình của từng mô hình chỉ được chọn một lần trên tập validation, đóng băng, sau đó đánh giá trên tập test đúng một lần duy nhất.

## 1. Tổng hợp bốn giả thuyết chính H1 đến H4 và hiệu chỉnh Holm

Bốn giả thuyết chính được kiểm định trên tập test ở mức ý nghĩa tổng thể alpha = 0,05 với hiệu chỉnh đa giả thuyết Holm (một phía):

- H4 (tích hợp xu hướng A1 so với thuần xếp hạng A0 về precision@K ở h = 5, biên không kém 0,02): ước lượng hiệu số trung bình là -0,0037, p-giá trị là 0,0986, ngưỡng Holm thứ nhất là 0,0125. Không bác bỏ H0.
- H2 (gộp đa khung thời gian F0 so với mô hình tốt nhất theo khung thời gian F1 về Rank IC ở h = 5, biên không kém 0,0038): ước lượng hiệu số trung bình là -0,0213, p-giá trị là 0,9605, ngưỡng Holm là 0,0167. Không bác bỏ H0.
- H1 (học xếp hạng trực tiếp L1 LightGBM LambdaRank so với hồi quy R2 LightGBM về Rank IC ở h = 5): ước lượng hiệu số trung bình là -0,0299, p-giá trị là 0,9957, ngưỡng Holm là 0,0250. Không bác bỏ H0.
- H3 (bộ phân loại xu hướng ba lớp T2 so với dự báo lớp đa số D0 về macro-F1 trên cả ba khung thời gian h = 5, 10, 21 theo kiểm định giao-hợp): p-giá trị lớn nhất là 1,0000, ngưỡng Holm là 0,0500. Không bác bỏ H0.

Kết luận chung: không có giả thuyết chính nào trong H1 đến H4 được dữ liệu thực tế ủng hộ. Kết luận không đổi kể cả khi không áp dụng hiệu chỉnh Holm vì p-giá trị nhỏ nhất (0,0986) vẫn lớn hơn 0,05. Đây là bằng chứng thiếu vắng trên tập dữ liệu ngắn (375 ngày test) và bộ 11 đặc trưng giá, khối lượng, không phải bằng chứng tuyệt đối rằng tín hiệu không tồn tại.

## 2. Kết quả H1: Học xếp hạng L1 LambdaRank so với hồi quy R2 LightGBM

Ở kỳ hạn h = 5 phiên, Rank IC trung bình trên tập test của L1 là -0,0405 (sai số chuẩn Newey-West 0,0156) và của R2 là -0,0106. Hiệu số trung bình theo ngày giữa L1 và R2 là -0,0299 (sai số chuẩn Newey-West 0,0114, thống kê t = -2,6291, p một phía = 0,9957).

Điểm đáng chú ý là dấu của Rank IC đảo chiều hoàn toàn từ tập validation sang tập test ở cả ba khung thời gian và cả hai mô hình. Trên validation, Rank IC của L1 đạt +0,0113 (h = 5), +0,0359 (h = 10), +0,0454 (h = 21) và của R2 đạt +0,0190 (h = 5), +0,0269 (h = 10), +0,0198 (h = 21). Trên test, tất cả đều chuyển âm: L1 lần lượt là -0,0405, -0,0326, -0,0355; R2 lần lượt là -0,0106, -0,0130, -0,0442. Vì phép kiểm đặt một phía theo chiều L1 cao hơn R2, nghiên cứu không kết luận R2 thắng L1 một cách chính thức mà chỉ ghi nhận chưa có bằng chứng học xếp hạng vượt hồi quy.

## 3. Kết quả H2: Gộp tín hiệu đa khung thời gian F0 so với F1 và F2

Mô hình F0 gộp cố định bằng trung bình thứ hạng chuẩn hóa của L1 ở ba khung thời gian 5, 10 và 21 phiên. Mô hình đối chứng F1 là mô hình có Rank IC validation cao nhất ở h = 5, chính là R2 LightGBM (Rank IC validation = 0,0190), cho biên không kém bằng 20% mức đó tức delta_IC = 0,0038.

Trên tập test ở nhãn 5 phiên, Rank IC của F0 là -0,0320 (ICIR = -0,2082), thấp hơn mức -0,0106 (ICIR = -0,0710) của F1. Hiệu số trung bình là -0,0213 (sai số chuẩn Newey-West 0,0100, t = -1,7561, p một phía = 0,9605), không bác bỏ H0. Phân tích mô tả F2 khi đọc điểm L1 huấn luyện ở h = 5, 10, 21 trên nhãn 5 phiên đều cho Rank IC âm (-0,0405, -0,0232, -0,0161).

## 4. Kết quả H3 và H4d: Phân loại xu hướng ba lớp triple-barrier T2

Bộ phân loại xu hướng T2 (LightGBM đa lớp trên nhãn ba rào triple-barrier gồm tăng, đi ngang, giảm) hội tụ về dự báo gần như hằng số ở cả ba khung thời gian. Mô hình dừng sớm sau 2 đến 14 cây và hầu như luôn chọn lớp đa số là đi ngang.

Trên 54.204 quan sát mã-ngày của tập test, macro-F1 của T2 trùng với đối chứng lớp đa số D0 đến sáu chữ số thập phân ở h = 5 (0,256562) và h = 10 (0,246246), và chỉ chênh 0,00014 ở h = 21 (0,234946 so với 0,234805). Balanced accuracy của T2 ở quanh 0,3333 (tương đương đoán một lớp cố định trong bài toán ba lớp). P-giá trị bootstrap khối lần lượt là 1,0000 (h = 5), 1,0000 (h = 10) và 0,2111 (h = 21), dẫn tới p_H3 = 1,0000. Về mô tả, đối chứng ngẫu nhiên theo tỷ lệ lớp D2 đạt macro-F1 khoảng 0,33, cao hơn cả T2 lẫn D0. Với giả thuyết phụ H4d, chỉ số Brier Skill Score (BSS) của T2 so với tần suất lớp D1 dương rất nhỏ (0,0040 đến 0,0066) và ECE ở mức 0,0074 đến 0,0197, phản ánh việc dự báo sát tần suất lớp tổng thể chứ không phải năng lực phân tách tín hiệu thực chất.

## 5. Kết quả H4 và H4c: Tích hợp thông tin xu hướng vào danh sách top-K

Ở h = 5, với M = 20 mã đứng đầu theo L1 và kích thước danh mục K = 10:
- A0 (thuần xếp hạng L1, không dùng xu hướng): precision@K = 0,4512.
- A1 (cấu hình chính tích hợp xu hướng, chọn 10 mã có hiệu xác suất tăng trừ giảm của T2 cao nhất trong 20 mã đầu của L1): precision@K = 0,4475.
- A2 (giả thuyết phụ H4c, thay nhãn triple-barrier bằng nhãn dấu lợi suất hai lớp): precision@K = 0,4357.
- A3 (đối chứng chọn ngẫu nhiên 10 trong 20 mã đầu, lặp 10.000 lần bằng phân phối siêu bội): precision@K trung bình = 0,4445 (độ lệch chuẩn 0,0056).

Kiểm định không kém hơn H4 (A1 so với A0, biên 0,02, sai số chuẩn Newey-West 0,0126) cho hiệu số -0,0037, t = 1,2895, p một phía = 0,0986. Dù là p-giá trị thấp nhất trong bốn giả thuyết, H4 vẫn không được ủng hộ và cần hiểu đúng đây là kiểm định không kém chứ không phải dấu hiệu A1 tốt hơn A0. So với chọn ngẫu nhiên A3, A1 chỉ nhỉnh hơn 0,0030 (chưa tới một độ lệch chuẩn). Giả thuyết phụ H4c so sánh nhãn ba rào A1 với nhãn dấu lợi suất A2 có hiệu số +0,0117 nhưng p hai phía = 0,3289, chưa có khác biệt có ý nghĩa thống kê.

## 6. Phân tích độ nhạy RQ3 theo chi phí, số mã K, thanh khoản và trạng thái thị trường

Phân tích độ nhạy thay đổi từng yếu tố một trên mô hình đóng băng L1 và T2 ở h = 5 (cấu hình cơ sở có chi phí khứ hồi 0,60%, K = 10, Sharpe ròng năm hóa của L1 bằng -0,2782):

- Theo mức chi phí giao dịch: Sharpe ròng năm hóa của L1 là -0,0092 ở mức thấp, -0,2782 ở mức cơ sở và -0,8177 ở mức cao. Kể cả ở mức chi phí thấp nhất, Sharpe ròng vẫn âm.
- Theo kích thước danh mục K: Sharpe ròng là -0,0597 khi K = 5, -0,2782 khi K = 10 và -0,9473 khi K = 20. Hiệu quả ròng càng âm khi mở rộng số mã nắm giữ.
- Theo ngưỡng thanh khoản chặt hơn (813.730 nghìn đồng, trung vị trên train và validation): toàn bộ chỉ số giữ nguyên không đổi (chênh lệch bằng 0), do tập 150 mã thanh khoản cao nhất trên test vốn đã có thanh khoản tối thiểu 4,23 tỷ đồng mỗi phiên, cao hơn ngưỡng thử hơn năm lần.
- Theo giai đoạn thị trường trên VN-Index: phân bố mẫu rất không đều. Giai đoạn thị trường tăng chiếm áp đảo (309 ngày, 63 kỳ tái cân bằng) và giữ nguyên kết quả âm (Rank IC = -0,0413, Sharpe = -0,7369). Giai đoạn đi ngang (58 ngày, 10 kỳ) có Sharpe +3,7443 nhưng Rank IC vẫn âm (-0,0453); giai đoạn giảm chỉ có 8 ngày (2 kỳ tái cân bằng, Rank IC +0,0223, Sharpe -1,9502). Hai ô cỡ mẫu nhỏ chỉ mang tính minh họa, không đủ căn cứ kết luận kết quả đổi chiều.

## 7. Giải thích đặc trưng quan trọng bằng SHAP trên mô hình L1

Mức độ đóng góp của 11 đặc trưng được tính chính xác bằng thuật toán Tree SHAP tích hợp sẵn trong LightGBM cho mô hình L1 ở h = 5 trên toàn bộ 375 ngày test theo lịch walk-forward:

1. beta_63 (rủi ro hệ thống 63 phiên so với VN-Index): 20,19% tổng độ lớn SHAP (quan trọng nhất).
2. ret_63 (lợi suất 63 phiên): 14,47%.
3. sma_ratio_126 (tỷ lệ giá trên trung bình động 126 phiên): 12,72%.
4. sma_ratio_21: 10,27%.
5. ret_21: 9,71%.
6. ret_126: 9,21%.
7. avg_value_l (giá trị giao dịch bình quân): 6,39%.
8. sma_ratio_63: 5,96%.
9. rsi_14: 5,04%.
10. macd_hist: 3,86%.
11. volume_ratio_21 (tỷ lệ khối lượng): 2,18% (thấp nhất).

Đặc trưng mô hình xếp hạng dựa vào nhiều nhất là yếu tố rủi ro hệ thống beta_63 thay vì các chỉ báo kỹ thuật hay động lượng ngắn hạn, nhưng ngay cả đặc trưng có trọng số lớn nhất này cũng không mang lại Rank IC dương ngoài mẫu trên tập test.
