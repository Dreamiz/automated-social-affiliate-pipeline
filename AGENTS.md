Đối với yêu cầu trước đó của tôi: "Phần code nào không tham gia hoặc không đóng góp trực tiếp hay gián tiếp vào đồ án thì xóa đi cho gọn", hãy tuân thủ các nguyên tắc sau:

1. Chỉ xóa file hoặc đoạn code sau khi đã kiểm tra đầy đủ dependencies, imports, cấu hình, scripts, tests, database schema, pipeline xử lý dữ liệu và khả năng tái lập kết quả nghiên cứu.
2. Bảo toàn các thành phần phục vụ trực tiếp hoặc gián tiếp cho hệ thống, đặc biệt là YouTube Data API, PostgreSQL, ELT Pipeline, PhoBERT, Qwen3-4B QLoRA, Context Rules, Purchase Intent, Affiliate Recommendation, Dashboard và CI/CD.
3. Không tự ý xóa các script huấn luyện, đánh giá mô hình, migrations, dữ liệu mẫu cần thiết hoặc tài liệu phục vụ việc bảo vệ đồ án.
4. Nếu chưa xác định chắc chắn một file không còn cần thiết thì giữ lại.
5. Trước khi xóa, kiểm tra các tham chiếu và phụ thuộc liên quan. Sau khi dọn dẹp, chạy lại các bài kiểm thử khả dụng để bảo đảm hệ thống vẫn hoạt động.
6. Trong báo cáo cuối cùng, liệt kê những file đã xóa, lý do xóa và kết quả kiểm thử sau khi dọn dẹp.

Ưu tiên bảo toàn tính toàn vẹn, khả năng triển khai và khả năng tái lập kết quả của đồ án hơn việc giảm số lượng file hoặc dòng code.