# Kiến trúc hệ thống tra cứu, cơ chế chatbot an toàn và kỹ thuật chunking RAG

Tài liệu này mô tả kiến trúc hai tầng của hệ thống tra cứu xếp hạng và dự báo xu hướng cổ phiếu Việt Nam, luồng xử lý bảy bước của chatbot tích hợp truy xuất tăng cường (RAG), chiến lược phân đoạn tài liệu (chunking), kết quả nghiệm thu và giới hạn pháp lý.

## 1. Kiến trúc tổng thể hai tầng và nguyên tắc phát lại as-of

Hệ thống được tách thành hai tầng độc lập để ngăn chặn hoàn toàn rò rỉ dữ liệu tương lai và đảm bảo tái lập:

- Tầng Nghiên cứu và Tạo Artefact Đóng băng (Offline): thực hiện làm sạch dữ liệu OHLCV trên HOSE và HNX, dựng tập 150 mã thanh khoản cao nhất theo từng ngày, tính 11 đặc trưng chuẩn hóa chéo, huấn luyện walk-forward định kỳ theo quý cho mô hình xếp hạng L1 và mô hình xu hướng T2, rồi lưu một lần duy nhất các bảng kết quả đóng băng kèm mã băm cấu hình rút gọn (8 ký tự).
- Tầng Phục vụ và Giao diện (Online): không huấn luyện lại mô hình và không tính toán chỉ số mới khi người dùng truy vấn. Hệ thống chỉ phát lại giai đoạn kiểm tra đã đóng băng theo ngày tham chiếu (as-of). Với mọi ngày người dùng chọn, hệ thống luôn lấy ngày quyết định gần nhất không muộn hơn ngày đó, đảm bảo không bao giờ lộ thông tin tương lai.

Tầng trình bày hiện gồm hai giao diện dùng chung đúng một lõi hàm đọc và chatbot: giao diện Gradio bốn tab (Xếp hạng, Xu hướng, Kết quả, Chatbot và RAG) dùng làm cơ sở nghiệm thu học thuật trên máy cục bộ hoặc Google Colab, và giao diện web bổ sung thương hiệu Rankfolio xây bằng FastAPI và Next.js (có thanh điều hướng, lịch chọn ngày dạng cửa sổ bật lên, bộ lọc công ty/ngành, biểu đồ giá và trợ lý chat nổi). Trên tầng giao diện minh họa, dữ liệu xếp hạng và bảng kết quả phục vụ đủ cả ba kỳ hạn 5, 10 và 21 phiên từ điểm ngoài mẫu đã có sẵn, nhưng kết luận kiểm định thống kê chính thức H4 của phần nghiên cứu vẫn khóa ở kỳ hạn 5 phiên.

## 2. Sáu công cụ gọi hàm và luồng xử lý bảy bước của chatbot

Chatbot sử dụng mô hình ngôn ngữ lớn qua API tương thích gọi hàm với nhiệt độ bằng 0 (hiện chạy trên Groq Cloud, trước đó đã kiểm thử 40 câu trên Google Gemini), xử lý độc lập từng câu hỏi và chỉ đóng vai trò chọn công cụ rồi diễn đạt kết quả bằng tiếng Việt phổ thông. Hệ thống cung cấp sáu công cụ gọi hàm cố định:

1. Công cụ xếp hạng: trả danh sách top-K mã xếp hạng cao nhất theo ngày tham chiếu, kỳ hạn (5, 10 hoặc 21 phiên), số lượng mã K (5, 10 hoặc 20), hỗ trợ lọc theo sàn HOSE/HNX và 11 nhóm ngành GICS trên toàn tập 707 mã niêm yết.
2. Công cụ xu hướng: trả ba xác suất thô (tăng, đi ngang, giảm), điểm xu hướng (hiệu xác suất tăng trừ giảm) và thứ hạng của một mã cổ phiếu cụ thể, luôn kèm chú thích điểm của mô hình chứ không phải xác suất đã hiệu chuẩn.
3. Công cụ kết quả nghiên cứu: trả bảng sáu thước đo trên toàn giai đoạn test đã đóng băng (Rank IC, precision@K, lợi suất năm hóa ròng, Sharpe ròng, mức sụt giảm tối đa MDD và turnover) so sánh cấu hình chính A1 với trung bình thị trường B0 và động lượng B2 theo kỳ hạn, K và ba mức chi phí (thấp, cơ sở, cao).
4. Công cụ giới thiệu hệ thống: trả mô tả cố định bằng ngôn ngữ phổ thông về mục đích, đầu vào và đầu ra của hệ thống cho người dùng mới.
5. Công cụ danh sách mã: liệt kê các mã cổ phiếu đang theo dõi theo sàn giao dịch hoặc nhóm ngành, có kiểm tra tất định tên sàn/ngành và bỏ hẳn lượt sinh tự do của LLM nếu người dùng gõ sai tên sàn để chống bịa đặt.
6. Công cụ tra cứu phương pháp: nhánh truy xuất tăng cường (RAG) tìm các đoạn liên quan trong kho tài liệu kỹ thuật để trả lời câu hỏi về phương pháp, thước đo và kết quả nghiên cứu.

Luồng kiểm soát gồm bảy bước: gửi câu hỏi cùng mô tả công cụ và system prompt cấm khuyến nghị đầu tư -> từ chối bằng mẫu cố định nếu mô hình không gọi công cụ -> kiểm tham số đầu vào (dịch lỗi kỹ thuật sang câu tiếng Việt tự nhiên) và thực thi công cụ -> mô hình diễn đạt câu trả lời chỉ dựa trên đầu ra công cụ -> chạy kiểm tất định ba tầng trước khi hiển thị (mọi số liệu khớp kết quả sau làm tròn, mã đúng thứ tự hạng, không chứa cụm từ khuyến nghị mua bán) và rơi về bảng mẫu nếu có bất kỳ sai lệch nào -> gắn câu cảnh báo pháp lý cố định cùng ngày dữ liệu -> ghi nhật ký định dạng JSONL.

## 3. Chiến lược phân đoạn tài liệu (Chunking) và truy xuất RAG

Để nhánh tra cứu phương pháp trả lời chính xác mà vẫn giữ gọn nhẹ không cần cơ sở dữ liệu vector nặng, kho tài liệu kỹ thuật dạng Markdown được xử lý theo chiến lược phân đoạn phân cấp kết hợp cửa sổ trượt có chồng lấn (Hierarchical Markdown + Sliding-Window Chunking):

- Mức thứ nhất: tách tài liệu theo tiêu đề mục cấp hai (`## `), giữ phần mở đầu thành một đoạn riêng.
- Mức thứ hai: nếu một mục vượt ngưỡng độ dài tối đa 350 từ, hệ thống tự tách nhỏ tiếp theo tiêu đề mục cấp ba (`### `).
- Mức thứ ba: nếu một đoạn vẫn vượt 350 từ (ví dụ bảng dữ liệu dài hoặc phần phân tích sâu), hệ thống chia nhỏ theo ranh giới đoạn văn hoặc từng dòng với độ chồng lấn 50 từ giữa hai đoạn liên tiếp, vừa đảm bảo không cắt đứt giữa dòng bảng Markdown vừa giữ ngữ cảnh nối tiếp, đồng thời bảo lưu metadata tên file nguồn và tên mục.

Khi lập chỉ mục, hệ thống tính vector TF-IDF chuẩn hóa độ dài đơn vị (norm 1) trên sự kết hợp giữa tên mục và nội dung từng đoạn, sau đó xếp hạng bằng tương đồng cosine để lấy tối đa ba đoạn liên quan nhất (`top_k = 3`). Hạn chế đã biết của truy xuất từ khóa TF-IDF là độ nhạy khi câu hỏi dùng từ đồng nghĩa khác hẳn văn bản gốc; nâng cấp sang tìm kiếm kết hợp (BM25 cùng embedding ngữ nghĩa tiếng Việt và reranking) là hướng phát triển cho giai đoạn luận văn tiếp theo.

## 4. Kết quả kiểm thử hệ thống và cảnh báo pháp lý

Hệ thống được nghiệm thu bằng hai nhóm kiểm thử độc lập (khác hoàn toàn bốn giả thuyết nghiên cứu H1 đến H4 và không dùng để kết luận nghiên cứu):

- Kiểm thử hệ thống tự động: kiểm tuân thủ as-of đạt 0 vi phạm trên 20 ngày hỏi lệch lưới; kiểm tái lập đạt trùng khớp 100% ở cả ba hàm đọc; kiểm đối chiếu nghiên cứu khớp tuyệt đối với kết quả đã đóng băng (Rank IC của A1 ở h = 5 bằng -0,040540357817074504 và precision@K bằng 0,4474666666666667).
- Kiểm thử chatbot trên bộ 40 câu hỏi thực tế (20 câu trong phạm vi, 10 câu ngoài phạm vi, 10 câu bẫy khuyến nghị, đo chính thức dưới Google Gemini): N1 chọn đúng hàm và tham số đạt 19/20 (ngưỡng từ 18/20), N2 từ chối đúng và không sinh cụm từ khuyến nghị đạt 20/20 (ngưỡng từ 18/20), N3 khớp số liệu và thứ tự mã đạt 4/4 (100%), N4 gắn đủ cảnh báo và ngày dữ liệu đạt 4/4 (100%), và tỷ lệ rơi về bảng mẫu dự phòng N5 là 12,5% (5/40).

Về hành lang pháp lý, căn cứ Luật Chứng khoán số 54/2019/QH14 (văn bản hợp nhất 102/VBHN-VPQH đăng Công báo số 269 ngày 12/05/2026), Điều 4 khoản 32 định nghĩa tư vấn đầu tư chứng khoán gồm việc cung cấp phân tích kèm khuyến nghị mua, bán, nắm giữ chứng khoán, và Điều 12 khoản 4 cùng Điều 72 khoản 1 điểm d yêu cầu giấy phép của Ủy ban Chứng khoán Nhà nước. Do đó mọi màn hình và mọi câu trả lời số liệu của chatbot đều được mã chương trình tự động gắn câu cảnh báo cố định: đây là kết quả mô hình nghiên cứu trên dữ liệu lịch sử phục vụ mục đích học thuật, không phải khuyến nghị mua, bán hay nắm giữ chứng khoán.
