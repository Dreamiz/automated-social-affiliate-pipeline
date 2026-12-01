# Ghi chú cho purchase intent

## Tách sentiment khỏi ý định và mục đích

- `NEG` không đồng nghĩa với bình luận xấu, độc hại hoặc không có giá trị.
- Một bình luận có thể mang `NEG` vì buồn, thất vọng hoặc bức xúc nhưng vẫn có thiện ý; ví dụ phê phán việc tự dìm sản phẩm Việt để bảo vệ sản phẩm trong nước.
- Không suy ra `purchase_intent` trực tiếp từ `POS`/`NEG`. Purchase intent là nhãn độc lập.
- Lời bài hát/lời thơ chỉ nên gán `NEU` nếu người bình luận không thể hiện rõ thái độ của chính họ; không suy ra cảm xúc của người bình luận từ nội dung ca từ.
- Khi xây dựng purchase intent, cần phân biệt: cảm xúc đối với nội dung, thái độ đối với đối tượng, và ý định hành động mua/tìm hiểu.
