# Kiến trúc và luồng xử lý hệ thống

> Cập nhật: 29/11/2026 (Asia/Ho_Chi_Minh)
> Tài liệu này mô tả kiến trúc **đang có trong source**. Để biết hạng mục nào
> đã vận hành thực tế và hạng mục nào còn chờ cấu hình, xem
> [PROGRESS.md](PROGRESS.md).

## 1. Mục tiêu và nguyên tắc thiết kế

Hệ thống thu thập dữ liệu công khai từ YouTube Data API, phân tích bình luận
tiếng Việt, xác định purchase intent và gợi ý sản phẩm affiliate dựa trên nội
dung. Thiết kế ưu tiên năm nguyên tắc:

1. **Quota-aware:** tìm kênh là luồng riêng; product pipeline không tự mở rộng
   danh sách kênh và không âm thầm tiêu quota discovery.
2. **Dữ liệu có nguồn gốc:** raw data, crawl state, quota usage, run NLP, kết
   quả rule và recommendation đều có nơi lưu/audit riêng.
3. **Cascade tiết kiệm tài nguyên:** PhoBERT xử lý tầng đầu; Qwen chỉ xử lý câu
   khó để đổi tốc độ lấy chất lượng ngữ cảnh.
4. **Không nhầm rule với ground truth:** sarcasm/mixed là tín hiệu giải thích
   và audit. Mô hình sentiment hiện xuất ba nhãn `POS`, `NEG`, `NEU`.
5. **Tách web khỏi GPU:** Render phục vụ web/database; worker GPU chạy ở môi
   trường phù hợp rồi ghi vào cùng PostgreSQL qua External Database URL.

## 2. Luồng vận hành sản phẩm

```mermaid
flowchart LR
    API[YouTube Data API v3]
    Ledger[(youtube_channels<br/>country = VN)]
    Meta[video_short_ingestion.py]
    Content[(videos + youtube_shorts<br/>title + description)]
    Comments[run_comments_by_channel.py]
    Raw[(youtube_comments<br/>crawl state + quota ledger)]

    API --> Ledger
    Ledger --> Meta --> Content
    Content --> Comments --> Raw

    subgraph GPU[GPU NLP cascade]
        Lang[Lọc ứng viên tiếng Việt]
        Pho[PhoBERT fine-tune]
        Hard{Câu khó / mâu thuẫn?}
        Direct[Kết quả PhoBERT]
        Q17[Qwen3-1.7B + LoRA]
        Q4[Qwen3-4B QLoRA review]
        Rules[Context rules<br/>sarcasm / mixed / NEU info]
        Final[Final POS / NEG / NEU<br/>flags + provenance]

        Lang --> Pho --> Hard
        Hard -- Không --> Direct --> Rules
        Hard -- Có --> Q17 --> Q4 --> Rules
        Rules --> Final
    end

    Raw --> Lang
    Final --> Runs[(sentiment_analysis_runs<br/>sentiment_comment_results)]
    Runs --> Intent[Purchase intent]
    Content --> Profile[Content Profile<br/>title / description / category<br/>transcript if available]
    AT[AccessTrade Publisher API<br/>optional catalog sync] --> Catalog[(AffiliateProduct catalog<br/>source + synced payload)]
    Catalog --> Retrieve[RAG catalog retrieval]
    Profile --> Retrieve
    Retrieve --> RAG[(ContentRagProfile<br/>ContentRagRecommendation)]
    Intent --> Rank[Affiliate decision]
    RAG --> Rank
    Rank --> Recs[(PurchaseIntentAssessment<br/>AffiliateRecommendation)]
    Runs --> Web[Django dashboard / API]
    Recs --> Web
```

### 2.1 Điều cần hiểu đúng về cascade NLP

| Bước | Nhiệm vụ | Đầu ra chính |
| --- | --- | --- |
| Lọc ngôn ngữ | Loại bình luận không phù hợp trước inference | Tập ứng viên tiếng Việt |
| PhoBERT fine-tune | Phân loại nhanh trên toàn bộ ứng viên | POS / NEG / NEU, score |
| Router câu khó | Chọn câu có confidence thấp, dấu hiệu mâu thuẫn/ngữ cảnh hoặc pattern cần kiểm tra | Qwen candidate |
| Qwen3-1.7B + LoRA | Phân tích ngữ cảnh tầng trung gian | Kết quả review trung gian |
| Qwen3-4B QLoRA | Review bắt buộc câu đã vào Qwen1.7B khi `QWEN_REVIEW=1` | Review mạnh hơn, độc lập với nhãn tầng trước |
| Context rules | Gắn bằng chứng sarcasm/mixed, override NEU dạng yêu cầu thông tin khi phù hợp, quyết định audit flag | `sarcasm`, `mixed_sentiment`, `manual_review_required`, provenance |
| Persistence | Ghi một run versioned và từng kết quả comment | Bản ghi có thể truy vết và tái dùng |

Qwen3-4B không nhận nhãn PhoBERT/Qwen1.7B trong prompt review để tránh bị dẫn
dắt bởi đáp án tầng trước. Hai Qwen hiện được fine-tune cho tập nhãn UIT-VSFC
`POS/NEG/NEU`; sarcasm, mixed sentiment và aspect không phải nhãn model độc
lập trong cấu hình production hiện tại.

### 2.2 Phần đang cân nhắc, chưa được mô tả như production

Sơ đồ mục tiêu có thêm **Context Detector**, transcript và một lớp
**Affiliate Opportunity Ranking** theo relevance + intent + sentiment +
engagement. Các phần này đúng hướng kiến trúc, nhưng source hiện tại chỉ bật
Context Rules và RAG lexical có provenance. Context Detector có artefact riêng
nhưng chưa vào `run_test_pipeline.py`; transcript chỉ là field tùy chọn; và
engagement quality chưa được tính thành một score xếp hạng độc lập. Ba phần đó
phải có holdout/test và provenance trước khi được nối vào pipeline mặc định.

## 3. Luồng discovery kênh tách biệt

```mermaid
flowchart LR
    DAPI[YouTube Data API] --> Discover[channel_discovery.py]
    Discover --> DLedger[(youtube_channels)]
    DLedger -. chỉ khi chủ động cấp quota .-> Product[Product pipeline]
```

`channel_discovery.py` và DAG `channel_discovery_manual` được giữ để mở rộng
channel ledger khi cần. Chúng không là upstream task của
`run_product_pipeline.py` hoặc `social_affiliate_product_pipeline`, vì discovery
thường tốn quota hơn các lượt crawl nội dung của kênh đã biết.

## 4. Dữ liệu, lưu trữ và khả năng tái lập

| Nhóm | Thành phần chính | Vai trò |
| --- | --- | --- |
| Raw YouTube | `youtube_channels`, `videos`, `youtube_shorts`, `youtube_comments` | Dữ liệu nguồn kênh/nội dung/bình luận; Video/Short giữ title, description, category và số liệu tương tác mới nhất. |
| Vận hành crawl | `youtube_comment_crawl_state`, quota usage/ledger | Resume crawl, tránh trùng lặp và kiểm soát quota. |
| NLP | `sentiment_analysis_runs`, `sentiment_comment_results` | Lưu version pipeline, thời gian, label, confidence, flags, payload và nguồn quyết định. |
| Business | `AffiliateProduct`, `ContentRagProfile`, `ContentRagRecommendation`, `PurchaseIntentAssessment`, `AffiliateRecommendation` | Catalog quản trị/AccessTrade có provenance, RAG retrieval có bằng chứng, intent có giải thích và gợi ý sản phẩm theo từng assessment. |
| Artefact file | `outputs/` | CSV/JSON report, prediction, confusion matrix, model adapter và log audit để xuất/trình bày. |

Nguyên tắc versioning:

- Mỗi thay đổi prompt/rule ảnh hưởng output cần tăng `NLP_PIPELINE_VERSION`.
- Pseudo-label và weak-label luôn lưu provenance; không dùng làm metric độc lập
  và không trộn vào test set.
- Dataset YouTube có nhãn người cần tách train/validation/test để tránh data
  leakage khi báo cáo metric end-to-end.
- `manual_review_required` là tín hiệu vận hành để audit/thu thập mẫu tốt hơn,
  không có nghĩa một con người đã duyệt câu đó.

## 5. Purchase intent và affiliate recommendation

```mermaid
flowchart LR
    Content[Title + description + category<br/>transcript if available] --> Profile[Content Profile]
    Catalog[Active product catalog<br/>Admin / AccessTrade sync] --> Retrieve[RAG catalog retrieval]
    Profile --> Retrieve
    NLP[Final sentiment + rule evidence + text] --> Intent{Purchase intent rules}
    Intent --> RTB[READY_TO_BUY]
    Intent --> CON[CONSIDERING]
    Intent --> RES[RESEARCHING]
    Intent --> NO[NO_INTENT]
    RTB --> Eligible{Đủ tin cậy,<br/>không cần review?}
    Retrieve --> Rank[RAG grounded product ranking]
    Eligible -- Có --> Rank
    Eligible -- Không --> Audit[Không gợi ý tự động / audit]
    Rank --> Affiliate[Affiliate recommendation]
```

Các pattern rule hiện hỗ trợ quyết định dễ giải thích. Sarcasm/mixed làm giảm
độ tin cậy hoặc yêu cầu audit, tránh đưa gợi ý mua hàng khi ngữ cảnh còn mơ hồ.

### 5.1 RAG ở đúng vị trí trong đồ án

RAG không thay thế PhoBERT/Qwen để phân loại cảm xúc từng bình luận. Tầng này
trả lời câu hỏi khác: **nội dung Video/Short đang nói về sản phẩm nào và sản
phẩm nào trong catalog có cơ sở để được gợi ý**. `process_purchase_intent` tạo
`ContentRagProfile` theo từng Video/Short từ title, description và category;
transcript được giữ là nguồn tùy chọn, chỉ dùng khi thực sự được nạp.

Catalog retrieval chỉ trả về product có term khớp và lưu `matched_terms`, field
nguồn (title/description/category/transcript) cùng score. Purchase intent vẫn
là điều kiện độc lập: một product phù hợp với video chưa tự động đồng nghĩa với
người xem sẵn sàng mua. Link affiliate chỉ lấy từ `AffiliateProduct` đã được
quản trị viên nạp vào catalog hoặc đồng bộ từ AccessTrade Publisher API; model
không sinh link. `sync_accesstrade_catalog` mặc định đọc endpoint `datafeeds`
có phân trang (tối đa 200 product/trang), hoặc `top_products` khi cần danh sách
nổi bật ngắn. Nó lưu merchant/giá/ảnh/link/payload nguồn và chỉ cập nhật record
mang namespace AccessTrade. Sync không xóa hay vô hiệu hóa item vắng mặt trong
một response/page, vì snapshot đó không phải bằng chứng sản phẩm đã ngừng bán.
AccessTrade không thay đổi NLP cascade hoặc provenance RAG.

## 6. Huấn luyện và đánh giá: tách khỏi production inference

```mermaid
flowchart TD
    UIT[UIT-VSFC: nhãn người] --> PTrain[Fine-tune PhoBERT]
    UIT --> Q17Train[Fine-tune Qwen3-1.7B LoRA]
    UIT --> Q4Train[Fine-tune Qwen3-4B QLoRA]
    PTrain --> Runtime[Production cascade]
    Q17Train --> Runtime
    Q4Train --> Runtime

    YT[YouTube comments] --> Weak[Weak labels / review candidates]
    Weak --> Verify[Human-verified dataset<br/>nếu có xác nhận]
    Verify --> Adapt[Adaptation training<br/>tách test holdout]
    Adapt --> Runtime
```

Điểm cần bảo vệ trong báo cáo:

- Benchmark UIT-VSFC đo trên nhãn do người gán là metric chính thức cho từng
  model khi đã chạy đủ test split.
- Kết quả `sentiment_results.csv` hoặc weak-label YouTube không tự thành ground
  truth chỉ vì confidence cao.
- Khi bổ sung dữ liệu YouTube vào training, cần giữ một holdout không bị dùng
  trong chọn rule, threshold hoặc fine-tune để đo khả năng khái quát hóa.

## 7. Deployment và orchestration

```mermaid
flowchart TB
    Dev[GitHub repository] --> CI[GitHub Actions CI]
    Dev --> Render[Render Web: Django dashboard]
    Render <--> DB[(Render PostgreSQL)]

    subgraph Local[Local / máy có Docker]
        Compose[Docker Compose]
        Airflow[Airflow scheduler + API]
        Airflow --> MetaTask[Metadata task]
        MetaTask --> CommentTask[Comment task]
        CommentTask --> GPUHook[GPU worker command/webhook]
        GPUHook --> CatalogSync[AccessTrade catalog sync<br/>optional / secret-gated]
        CatalogSync --> IntentTask[Intent + RAG + affiliate task]
        Compose --> Airflow
    end

    GPUHook <--> DB
    Alert[SMTP Gmail App Password] --> Airflow
```

### 7.1 Ranh giới trách nhiệm

| Nơi chạy | Thành phần | Không nên giả định |
| --- | --- | --- |
| Render | Django/Gunicorn, static files, PostgreSQL, dashboard | Không có GPU để chạy Qwen/PhoBERT full cascade. |
| GPU local/Colab | `run_test_pipeline.py`, model weights/adapters, report | Không dùng Render Internal Database URL; phải dùng External URL + SSL. |
| Docker Compose local | PostgreSQL, Django, Airflow profile `orchestration` | Airflow container không tự có GPU worker command. |
| GitHub Actions | Lint/check/test/dry-run | Không chạy crawl thật, không chạy GPU inference, không lưu secrets. |

### 7.2 Airflow DAG chính

File: `airflow/dags/social_affiliate_product_pipeline.py`

```text
ingest_videos_and_shorts
  → ingest_comments_from_vn_channels
  → run_gpu_nlp_cascade
  → sync_accesstrade_catalog (no-op unless ACCESSTRADE_CATALOG_SYNC_ENABLED=1)
  → build_purchase_intent_and_affiliate_recommendations
```

- Lịch: `0 */6 * * *` (mỗi 6 giờ), `catchup=False`.
- Retry: 1 lần, sau 10 phút.
- `run_gpu_nlp_cascade` dừng rõ ràng nếu thiếu `NLP_PIPELINE_COMMAND` thay vì
  âm thầm chạy một model không đúng môi trường.
- Catalog sync chỉ gọi AccessTrade khi đã bật cờ và có Access Key trong secret
  manager/.env của Airflow; nếu chưa cấu hình, task ghi rõ no-op và dùng catalog
  verified hiện có.
- Cảnh báo email chỉ hoạt động sau khi SMTP và Gmail App Password được cấu hình,
  và chỉ gửi khi task đã hết retry.
- Compose tạo DAG ở trạng thái paused theo mặc định; cần unpause có chủ đích sau
  khi test end-to-end một run nhỏ.

## 8. Entry point và lệnh vận hành

| Mục tiêu | Entry point | Ghi chú |
| --- | --- | --- |
| Discovery kênh | `channel_discovery.py` | Chạy thủ công, quota-aware, không thuộc run tổng. |
| Metadata | `video_short_ingestion.py` | Chỉ trên channel ledger theo country scope. |
| Bình luận | `run_comments_by_channel.py` | Dựa trên Video/Short đã có, có crawl state. |
| NLP cascade | `run_test_pipeline.py` | GPU khuyến nghị; lưu report/trace. |
| Intent + affiliate | `python manage.py process_purchase_intent` | Đọc NLP run `COMPLETED`. |
| Pipeline tổng | `python run_product_pipeline.py` | Thứ tự cố định metadata → comments → nlp → intent. |
| Kiểm tra không tốn quota/GPU | `python run_product_pipeline.py --dry-run` | Dùng trước khi chạy thật. |

Các biến môi trường nhạy cảm (`API_KEY_*`, `DATABASE_URL`, SMTP, App Password,
OpenAI API key) chỉ nằm trong `.env`/secret manager, không đưa vào Git,
README, output report hoặc dashboard.

## 9. Trạng thái kiến trúc cần hoàn tất trước demo production

1. Gắn lệnh/webhook GPU worker thực vào `NLP_PIPELINE_COMMAND`.
2. Đưa một NLP run `COMPLETED` vào Render PostgreSQL, rồi chạy intent/
   recommendation trên chính run đó.
3. Nạp catalog affiliate hợp lệ để ranking có dữ liệu đầu ra.
4. Cấu hình SMTP App Password, mở Docker engine và unpause DAG sau smoke test.
5. Chạy đánh giá Qwen3-4B trên full UIT-VSFC test split và một YouTube holdout
   có nhãn người trước khi công bố metric cuối.

Xem [PROGRESS.md](PROGRESS.md) để biết bằng chứng hiện có, metric đã đo và
thứ tự công việc đề xuất.

