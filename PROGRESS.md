# Tiến độ đồ án

> Cập nhật: 01/12/2026 (Asia/Ho_Chi_Minh)
> Phạm vi: hệ thống thu thập dữ liệu YouTube tiếng Việt, phân tích cảm xúc,
> purchase intent, gợi ý affiliate và dashboard. Tài liệu này là **trạng thái
> kiểm chứng được từ source, cấu hình và artefact hiện có**; không xem
> pseudo-label hoặc suy luận của mô hình là nhãn người (ground truth).

### Cập nhật vận hành 30/11/2026

- Đã chạy lại comment worker với phạm vi các kênh VN dashboard-eligible còn
  content chưa `backfill_completed`: worker chọn 22 kênh còn dở và chạy 11
  batch bounded, dùng 2.533 units bổ sung (sổ comments từ 202 lên
  2.735/5.000). Các
  trường hợp `commentsDisabled`/`videoNotFound` được checkpoint terminal để
  không gọi lặp lại.
- Đã tạo tập **200 raw comments** độc lập từ dữ liệu mới của lượt đó:
  150 random + 50 challenge, seed `20261130`, tại
  `outputs/evaluation/evaluation_raw_200_annotation.csv`. File chưa có dự đoán
  và chỉ chờ nhãn gold; tuyệt đối không train/tune rules từ file này.
- Đã bổ sung `build_raw_comment_evaluation_sample.py` để tái lập phép trích
  mẫu read-only theo cutoff; script không nạp model và không sửa PostgreSQL.
- Giao diện admin/dashboard đang có bản source mới: logo biểu đồ, footer và
  radio sáng/tối thống nhất; cần xác minh bản Render sau khi deploy commit.

### Cập nhật tính toàn vẹn ngôn ngữ 01/12/2026

- Đã thay bộ lọc heuristic tiếng Việt bằng tầng **fastText `lid.176.ftz`**
  chạy trước PhoBERT. Comment có top-label `vi` và confidence đạt ngưỡng cấu
  hình (mặc định `0,70`) được suy luận sentiment. Câu code-switching có bằng
  chứng tiếng Việt đủ mạnh được ghi rõ `vi-mixed` và vẫn đi tiếp; từ Việt lẻ
  hoặc dự đoán ngoại ngữ confidence cao vẫn bị loại.
- Mỗi quyết định đều được lưu cùng `language_label`, `language_confidence`,
  `language_source`, `language_reason`; file audit độc lập
  `outputs/language_id_audit_<run_id>.csv` giữ cả comment bị loại. Model nhị
  phân không đưa vào Git; script tải và checksum kích thước cho phép tái lập.
- Các kết quả NLP đã có trên Render được tạo **trước tầng LID này**. Cần chạy
  NLP run mới thì dashboard mới phản ánh việc loại comment không phải tiếng
  Việt; không diễn giải lại kết quả cũ như thể đã qua LID.

### Dọn dẹp an toàn 01/12/2026

- Đã chạy audit tĩnh lại toàn bộ source/configuration/workflow. Chỉ xóa
  `qwen4b_api.py`: wrapper tương thích không có import, lệnh, test, README,
  Airflow hay cấu hình nào tham chiếu; Qwen4B đang dùng
  `qwen4b_qlora_inference.py` trong pipeline. Các file khác thiếu bằng chứng
  loại bỏ an toàn đều được giữ để bảo toàn tái lập, training/evaluation và
  tài liệu bảo vệ.

## 1. Tóm tắt hiện trạng

| Hạng mục | Trạng thái | Bằng chứng / ghi chú |
| --- | --- | --- |
| Thu thập YouTube | Đã có | Lấy Video, Shorts và bình luận từ các kênh đã lưu; mặc định giới hạn `snippet.country = VN`. Quota metadata và comments được chia ngân sách độc lập. |
| Ưu tiên quota corpus VN | Đã điều chỉnh trong source, chờ lượt quota kế tiếp | Metadata mặc định chỉ ưu tiên Channel VN đã có Video/Short (dashboard-eligible); comment worker cũng chỉ lấy nhóm này. `audit_unverified_channels.py` tách riêng 1.918 Channel VN `NONE` để xác định thật sự trống hay chưa kịp crawl, không tiêu quota ưu tiên. |
| Đồng bộ comment theo trạng thái | Đã điều chỉnh trong source, chờ lượt quota kế tiếp | Comment worker chỉ chọn content chưa `backfill_completed`, tiếp tục bằng `next_page_token` và ưu tiên view cao trong từng Channel. Video có 11.383 comment trong kiểm tra UI chưa có crawl state nên đang hiển thị 0; không coi đó là dữ liệu YouTube đã hết comment. |
| Discovery kênh | Đã chạy riêng, có lọc VN | `channel_discovery.py` vẫn tách khỏi product pipeline; worker hiện chỉ lưu bản ghi có `snippet.country = VN`. Lượt 26/11/2026 đã dùng 4.949/5.000 discovery units và tự dừng trước khi vượt ngân sách. |
| PostgreSQL / ELT | Đã có | Dữ liệu kênh, nội dung, bình luận, crawl state, quota ledger và kết quả NLP được lưu có dấu vết. |
| Nhận diện ngôn ngữ | Đã tích hợp, chờ run mới | fastText `lid.176.ftz` là gate CPU trước PhoBERT; chỉ `vi` đủ confidence mới đi tiếp, đồng thời có audit CSV/payload. |
| PhoBERT fine-tune | Đã hoàn thành | Fine-tune trên UIT-VSFC; benchmark test người gán nhãn có accuracy **93,84%**, macro-F1 **82,67%**. |
| Qwen3-1.7B + LoRA | Đã tích hợp | Dùng cho nhóm câu khó do cascade chọn; không được phép chặn bước review mạnh hơn. |
| Qwen3-4B QLoRA review | Đã tích hợp | Adapter local tồn tại, review bắt buộc toàn bộ câu khó đi qua Qwen1.7B khi `QWEN_REVIEW=1`. |
| So sánh Qwen 1.7B / 4B | Đã có evaluator, chờ nhãn raw comments | `evaluate_cascade_variants.py` nhận `sentiment_gold` từ raw YouTube holdout và so sánh ba cấu hình trên cùng tập/router/prompt; chưa được báo metric khi chưa có nhãn người. |
| Rule ngữ cảnh | Đã có | Rule hiện tại xác định tín hiệu sarcasm, mixed sentiment và NEU dạng câu hỏi/thông tin; các tín hiệu này là audit flag, không phải nhãn cảm xúc thứ tư/thứ năm. Phương án thêm Context Detector đang được cân nhắc, chưa phải luồng chạy mặc định. |
| Purchase intent | ⚠️ Có code/schema, **chưa chạy trong lượt mẫu gần nhất** | Phân loại `READY_TO_BUY`, `CONSIDERING`, `RESEARCHING`, `NO_INTENT`; cần chạy sau khi NLP hoàn tất. |
| Content RAG / Affiliate | ⚠️ Đã có code/schema, **chưa chạy trên NLP run thật gần nhất** | Tạo `ContentRagProfile` từ title/description/category và truy xuất product catalog có `matched_terms`/provenance. Transcript là input tùy chọn, chưa có crawler transcript. Catalog có thể do Admin quản trị hoặc đồng bộ an toàn từ AccessTrade Publisher API; chưa thực hiện live sync vì chưa cấu hình Access Key. |
| Dashboard Django | ⚠️ Đã triển khai, **chưa xác minh đủ dữ liệu NLP/intent/affiliate và bản cập nhật avatar trên Render** | Dashboard có phân quyền, tìm kiếm, drill-down Channel → Video/Short → bình luận, thumbnail thực, biểu đồ; source đã có nút hiện/che mật khẩu, sáng/tối và icon tìm kiếm. Bản public Render vẫn cần kiểm tra sau deploy. |
| CI/CD | Đã có | GitHub Actions kiểm tra Django, migration drift, unit tests, dry-run và biên dịch các entry point. |
| Docker / Airflow | Đã cấu hình, chưa vận hành liên tục | Docker Compose có profile `orchestration`; Airflow cần Docker engine, GPU worker command, SMTP App Password và unpause DAG. |
| Render | Đã triển khai web + PostgreSQL | Render chỉ host Django/PostgreSQL. GPU NLP chạy ngoài Render và ghi về cùng database bằng External Database URL. |

### Đối chiếu với sơ đồ “Luồng hoạt động hoàn chỉnh”

Sơ đồ mục tiêu đang đi **đúng hướng**, nhưng không phải mọi ô trong sơ đồ đã
vận hành production. Luồng đã có trong source là:

```text
YouTube API → PostgreSQL raw/crawl state
  → fastText Language ID (`vi` + confidence threshold) → PhoBERT
  → [câu khó] Qwen3-1.7B + LoRA → Qwen3-4B QLoRA review
  → Context Rules → Final POS / NEU / NEG + flags
  → PostgreSQL versioned run → Purchase Intent
  → Content Profile + RAG catalog retrieval → Affiliate recommendation → Django
```

| Ô trong sơ đồ mục tiêu | Hiện trạng kiểm chứng được | Việc còn thiếu trước khi gọi là hoàn tất |
| --- | --- | --- |
| PhoBERT → Qwen1.7B → Qwen4B cho câu khó | ✅ Có và đã chạy local | Chạy lại vào PostgreSQL Render thành run `COMPLETED`. |
| Context Rules | ✅ Có trong cascade, sinh `sarcasm`, `mixed_sentiment`, `information_request` | Giữ là flag; không đổi thành nhãn sentiment thứ tư/thứ năm. |
| Context Detector | ⚠️ Có artefact huấn luyện, **chưa bật** | Đánh giá holdout trước khi ghép hai tầng flag. |
| Human review → expand train → fine-tune | ⚠️ Có dataset/provenance workflow, **chưa tự động** | Chỉ nạp mẫu đã xác nhận; tách holdout để chống leakage. |
| Transcript trong Content Profile | ⚠️ Field/schema có, crawler chưa có | Không tuyên bố dùng transcript khi chưa nạp dữ liệu thật. |
| RAG/Product retrieval | ✅ Có lexical grounded retrieval với evidence | Chạy trên một NLP run thật và catalog active. |
| Affiliate Opportunity Ranking gồm sentiment + intent + relevance + engagement | ⚠️ Intent + relevance/RAG đã có; **engagement-quality chưa là score riêng** | Cần định nghĩa, kiểm thử và lưu score/rationale trước khi bật. |
| Airflow chạy định kỳ + alert | ⚠️ DAG/config có | Cần Docker, lệnh GPU worker, SMTP App Password và smoke run. |

## ⚠️ Chuỗi mô hình chưa hoàn tất ở lần chạy gần nhất

Lượt smoke gần nhất mới chạy đến **NLP cascade và lưu kết quả**. File
`outputs/product_pipeline_run.json` hiện là `DRY_RUN`, vì vậy chưa được xem là
một lượt chạy tổng thể hoàn chỉnh. Không được bỏ qua các bước được đánh dấu
**CHƯA CHẠY** dưới đây.

| Thứ tự bắt buộc | Bước | Trạng thái hiện tại | Điều kiện để đánh dấu hoàn tất |
| ---: | --- | --- | --- |
| 1 | YouTube metadata: Video/Short | Có script và dữ liệu | Có dữ liệu đầu vào hợp lệ cho run cần chốt. |
| 2 | Crawl bình luận | Có script và dữ liệu | Bình luận đã có trong PostgreSQL, ưu tiên kênh `country = VN`. |
| 3 | FastText language ID | ✅ Đã tích hợp, **chưa áp dụng cho run cũ** | Audit phải ghi nhãn/confidence/reason; chỉ `vi` đủ ngưỡng được qua. |
| 4 | PhoBERT fine-tune | ✅ Đã chạy | Có prediction và confidence cho corpus đã qua LID. |
| 5 | Context rules: sarcasm/mixed/NEU information | ✅ Đã chạy trong NLP cascade | Cờ được lưu cùng kết quả POS/NEU/NEG. |
| 6 | Qwen3-1.7B + LoRA → Qwen3-4B review | ✅ Đã chạy trong NLP cascade | Câu khó đi qua đủ hai tầng và không có lỗi inference. |
| 7 | Lưu NLP vào database đích | ⚠️ **CẦN CHẠY LẠI SAU LID** | `sentiment_analysis_runs.status = COMPLETED` trên PostgreSQL Render. |
| 8 | Purchase intent | ❌ **CHƯA CHẠY Ở LƯỢT MẪU GẦN NHẤT** | Chạy `python manage.py process_purchase_intent` sau khi có NLP completed. |
| 9 | AccessTrade catalog sync (tùy chọn) | ⚠️ **ĐÃ TÍCH HỢP, CHƯA LIVE SYNC** | Cấu hình `ACCESSTRADE_ACCESS_KEY`, test `sync_accesstrade_catalog --dry-run`, rồi bật `ACCESSTRADE_CATALOG_SYNC_ENABLED=1` nếu muốn Airflow gọi API trước intent. |
| 10 | Content Profile + RAG retrieval | ❌ **CHƯA CHẠY TRÊN RUN THẬT** | Có bản ghi `ContentRagProfile`/`ContentRagRecommendation` với evidence; không coi transcript tồn tại nếu chưa nạp. |
| 11 | Affiliate recommendation | ❌ **CHƯA XÁC MINH** | Catalog active có URL thật hoặc record AccessTrade đã sync và có bản ghi `AffiliateRecommendation` nối với intent + RAG. |
| 12 | Dashboard cuối | ⚠️ **CHƯA XÁC MINH ĐỦ CHUỖI** | Chọn một Video/Short và thấy sentiment → intent → RAG → recommendation từ cùng run. |
| 13 | Airflow orchestration | ❌ **CHƯA VẬN HÀNH LIÊN TỤC** | DAG chạy được, GPU worker thực thi NLP, catalog sync (nếu bật), retry/email alert hoạt động. |

### Checklist bắt buộc trước khi gọi là “mô hình tổng đã chạy xong”

- [ ] Latest NLP run có trạng thái `COMPLETED`, không phải file trạng thái cũ hoặc `DRY_RUN`.
- [ ] Số `sentiment_comment_results` khớp với số bình luận đã NLP trong run.
- [ ] `process_purchase_intent` đã xử lý cùng tập kết quả NLP.
- [ ] `ContentRagProfile`/`ContentRagRecommendation` đã có provenance cho Video/Short thuộc run đó.
- [ ] Catalog sản phẩm active đã được nạp nếu cần trình diễn affiliate.
- [ ] Có bản ghi `AffiliateRecommendation` hoặc có log rõ ràng rằng không có sản phẩm phù hợp.
- [ ] Dashboard hiển thị được cả sentiment → purchase intent → affiliate trên cùng nội dung.
- [ ] Sau cùng mới đóng gói chuỗi bằng Airflow và kiểm tra một DAG run nhỏ.

## ⚠️ Vấn đề Dashboard/Render cần ghi nhận

Các mục dưới đây là lỗi hoặc yêu cầu giao diện được ghi nhận từ lần kiểm tra
host gần nhất; chưa được xem là đã xử lý:

| Hạng mục | Trạng thái | Việc cần kiểm tra/hoàn tất |
| --- | --- | --- |
| Avatar Channel trên Render | ❌ **Bản cập nhật chưa xác nhận đã lên host** | Source đã ưu tiên thumbnail thật từ metadata Channel và `i.ytimg.com` cho Video/Short; kiểm tra commit/build Render và database Render trước khi xác nhận public host. |
| Đăng nhập và lỗi bảo mật undo/redo | ❌ **Chưa xác định nguyên nhân, chưa khắc phục** | Tái hiện trên host, kiểm tra response đăng nhập, CSRF/session cookie và log Render; không đánh dấu hoàn tất chỉ vì local chạy được. |
| Biểu tượng mắt ở ô mật khẩu | ✅ Đã thêm trong source | Mặc định vẫn che, chỉ đổi `type` ở trình duyệt và không ghi mật khẩu vào log; cần xác nhận sau Render deploy. |
| Chế độ sáng/tối | ✅ Đã thêm trong source | Theme được lưu trong `localStorage`, áp dụng cho dashboard và Django Admin; cần kiểm tra trực quan public host. |
| Biểu tượng kính lúp ở thanh tìm kiếm | ✅ Đã cập nhật trong source | Icon bên trái mô tả ô nhập; nút gửi biểu mẫu là kính lúp riêng ở cuối thanh trên Channel/Video/Short list. Cần kiểm tra responsive sau Render deploy. |

## 2. Các kết quả đã đo được

### 2.1 Benchmark PhoBERT trên UIT-VSFC

Nguồn: `outputs/phobert_training_comparison.json`.

| Mô hình | Test set | Accuracy | Macro-F1 | Lưu ý |
| --- | ---: | ---: | ---: | --- |
| PhoBERT gốc | 3.166 câu UIT-VSFC | 76,56% | 63,83% | Baseline trước fine-tune. |
| PhoBERT fine-tune | 3.166 câu UIT-VSFC | **93,84%** | **82,67%** | Test dùng nhãn UIT-VSFC do người gán, không dùng pseudo-label. |

Macro-F1 thấp hơn accuracy chủ yếu vì lớp `NEU` khó hơn và ít mẫu hơn trong
test set. Các con số trên chỉ chứng minh hiệu quả trên benchmark UIT-VSFC;
không được diễn giải là accuracy chính thức trên toàn bộ bình luận YouTube.

### 2.2 Lượt NLP end-to-end local gần nhất có lưu report

Nguồn: `outputs/sentiment_run_report.json`, hoàn thành lúc
12:02:50 ngày 22/11/2026.

| Chỉ số | Giá trị |
| --- | ---: |
| Bình luận nạp từ database | 20.810 |
| Bình luận tiếng Việt đã xử lý | 18.261 |
| Câu khó chuyển sang Qwen1.7B + LoRA | 7.012 |
| Câu Qwen3-4B QLoRA review thành công | 7.012 |
| Lỗi Qwen | 0 |
| Cần audit/rà soát theo rule | 3.199 |
| Cờ sarcasm / mixed | 48 / 349 |
| Override NEU dạng yêu cầu thông tin | 1.779 |
| Kết quả cuối POS / NEU / NEG | 6.711 / 5.035 / 6.515 |
| Thời gian end-to-end | 59.835 giây (~16,6 giờ) |
| Tốc độ end-to-end | 0,3052 bình luận/giây |

Lượt chạy này chứng minh cascade chạy được trên GPU local và có xuất trace,
nhưng chưa tự động chứng minh kết quả đã được đẩy vào database Render hiện
tại. Trạng thái dashboard phải được xác thực riêng qua một `COMPLETED` NLP run
trong PostgreSQL Render.

### 2.3 Qwen3-4B: trạng thái đánh giá

Artefact QLoRA có tại `outputs/qwen3-4b_uit_qlora`. Báo cáo
`outputs/qwen4b_independent_eval_report.json` mới chỉ là **smoke test 5 câu**,
vì vậy accuracy 80% và macro-F1 61,90% trong file đó **không phải metric chính
thức**. Cần chạy toàn bộ test split UIT-VSFC tách biệt trước khi công bố metric
Qwen3-4B.

### 2.4 Lượt discovery kênh VN ngày 26/11/2026

| Chỉ số | Giá trị |
| --- | ---: |
| Discovery quota đã reserve | 4.949 / 5.000 units |
| Discovery quota còn lại trong budget phiên | 51 units |
| Tổng số kênh trong database sau lượt chạy | 32.856 |
| Kênh có `country = 'VN'` | 2.001 |
| Bản ghi VN được upsert/cập nhật trong ngày | 160 |
| Kênh chưa có country | 12.499 |

Lượt chạy đã bổ sung bộ lọc sau `channels.list`, vì kết quả `search.list` không
đảm bảo `snippet.country`. Worker chỉ lưu kênh có country đúng `VN`; lỗi API
không phải quota được ghi log và không làm giả kết quả. 51 units còn lại không
đủ cho request discovery tiếp theo theo cách tính hiện tại, nên worker đã dừng
đúng ngưỡng.

## 3. Phần đã hoàn thành

### Dữ liệu và vận hành quota

- Đã có schema và script lấy metadata Video/Short, bình luận, trạng thái crawl
  và quota usage.
- Product pipeline luôn ưu tiên kênh Việt Nam đã có trong database. Kênh không
  có Video/Short vẫn được giữ trong database nhưng được ẩn khỏi dashboard để
  tránh làm loãng giao diện.
- Discovery kênh là luồng chủ động, tách khỏi job tổng và DAG tổng.
- Pipeline runner có thể chạy từng stage hoặc toàn bộ: `metadata`, `comments`,
  `nlp`, `catalog` (chỉ khi AccessTrade được bật) và `intent`.

### NLP và khả năng truy vết

- Có lọc ứng viên tiếng Việt trước inference.
- PhoBERT fine-tune là tầng nhanh cho toàn bộ câu phù hợp.
- Qwen3-1.7B + LoRA xử lý nhóm câu khó, sau đó Qwen3-4B QLoRA review bắt buộc
  các câu đó khi review được bật.
- PhoBERT được giải phóng khỏi GPU trước khi nạp Qwen để giảm áp lực VRAM 4 GB.
- Kết quả lưu versioned run, payload, confidence, nguồn quyết định, cờ
  sarcasm/mixed và `manual_review_required` vào PostgreSQL; CSV/JSON vẫn được
  giữ ở `outputs/` để audit và tái lập.

### Dashboard, intent và affiliate

- Dashboard Django đã có phân quyền viewer/analyst/admin và Django Admin có
  liên kết quay về dashboard.
- Có search tự áp dụng theo từ khóa, filter cả bảng kênh và số liệu tổng hợp.
- Channel, Video và Short có thumbnail thật; drill-down nội dung hiển thị số
  liệu, biểu đồ và bình luận.
- Dashboard đã tách rõ số Video/Short và số bình luận của từng nguồn, thay cho
  một tổng nội dung khó diễn giải; tên Channel và tiêu đề Video/Short mở trực
  tiếp đúng nội dung trên YouTube, còn liên kết **Phân tích** giữ drill-down nội
  bộ.
- Quy ước hiển thị đã thống nhất: POS = phản hồi tích cực, NEG = phản hồi tiêu
  cực, NEU = trung lập/thông tin; sarcasm và mixed_sentiment là cờ ngữ cảnh độc
  lập, không phải nhãn thay thế ba nhãn sentiment.
- Source dashboard có theme sáng/tối, icon tìm kiếm và nút hiện/che mật khẩu;
  các thay đổi này chưa được xác nhận ở bản public Render tại thời điểm cập
  nhật tài liệu.
- Purchase intent dùng rule giải thích được; recommendation chỉ chạy trên
  catalog sản phẩm do quản trị viên kiểm soát hoặc AccessTrade Publisher API
  đồng bộ có provenance, và các đánh giá đủ điều kiện.

### Phương án đang cân nhắc: Context Rules và Context Detector

Đây là phương án thiết kế **chưa áp dụng vào pipeline hiện tại**. Nếu triển khai
sau khi đánh giá thêm, hai thành phần có thể tồn tại như hai tầng kiểm tra bổ
sung, không chọn một để ghi đè tuyệt đối thành phần còn lại:

```text
Bình luận
  ↓
Rule Engine ─────────────┐
  ├─ sarcasm_rule        ├─→ Hợp nhất cờ ngữ cảnh
  └─ mixed_rule          │
  ↓                      │
Context Detector ────────┘
  ├─ sarcasm_detector
  └─ mixed_detector
  ↓
Final sentiment: POS / NEU / NEG
Flags: sarcasm_flag, mixed_sentiment_flag, information_request_flag
```

- `sarcasm_flag` và `mixed_sentiment_flag` là **multi-label độc lập**; cả hai
  có thể cùng bằng `true` trên một câu.
- Rule giúp giải thích được tín hiệu; detector giúp bắt các trường hợp ngữ
  cảnh phức tạp mà rule bỏ sót.
- Khi hợp nhất cần lưu cả nguồn quyết định: `rule_only`, `detector_only`,
  `both` hoặc `none`; không làm mất kết quả từng tầng.
- Artefact detector hiện có tại `outputs/phobert_codex_context_detector`,
  nhưng **chưa được bật trong pipeline production**. Chỉ tích hợp sau khi đánh
  giá trên holdout. Không được coi 240 mẫu context là ground truth tổng quát
  cho toàn bộ YouTube nếu chưa kiểm tra độ bao phủ và trường hợp hai cờ cùng
  bật.

### Chất lượng triển khai

- Đã kiểm tra `python manage.py check`, migration drift, test Django, full
  `pytest`, product pipeline dry-run, `collectstatic`, shell script build và
  Docker Compose config ở đợt triển khai dashboard gần nhất.
- Không có file nào bị xóa trong lần cập nhật tài liệu này.

## 4. Việc còn lại theo mức ưu tiên

### P0 — Chốt dữ liệu và kết quả chạy cuối

1. **Xác minh trạng thái lượt NLP đang dở.** File
   `outputs/full_pipeline_task_status.json` vẫn ghi `running` từ 23/11/2026,
   nhưng không có tiến trình `run_test_pipeline.py` tương ứng khi kiểm tra
   29/11/2026. Đây là trạng thái stale, không phải job đang chạy. Cần đánh dấu
   fail/complete dựa trên log thực hoặc chạy lại có
   checkpoint, không dùng trạng thái file cũ để kết luận job còn chạy.
2. **Chạy GPU cascade vào đúng PostgreSQL Render** bằng External Database URL
   và đợi `sentiment_analysis_runs.status = COMPLETED`.
3. **Chạy `process_purchase_intent`** sau NLP, đồng thời nạp catalog sản phẩm
   hợp lệ/active có URL affiliate thật. Có thể chạy
   `sync_accesstrade_catalog --dry-run` trước, rồi bật sync có Access Key nếu
   cần. Đây là bước **chưa chạy trong lượt mẫu gần nhất**, nên chưa được báo
   cáo là đã hoàn tất.
4. **Xác minh affiliate và dashboard end-to-end.** Phải có kết quả intent,
   recommendation (hoặc log không tìm thấy sản phẩm phù hợp) và kiểm tra chúng
   xuất hiện trên đúng Video/Short trong dashboard.
5. **Chạy lại `python run_product_pipeline.py` ở chế độ thật** sau khi các
   bước trên sẵn sàng; chỉ ghi nhận hoàn tất khi report không còn là `DRY_RUN`.

### P1 — Đánh giá mô hình đáng tin cậy

1. Hoàn tất independent evaluation Qwen3-4B QLoRA trên toàn bộ UIT-VSFC test
   split; xuất prediction, classification report và confusion matrix.
2. Lập một holdout YouTube có nhãn người, tách hẳn khỏi dữ liệu train/tune, để
   đo end-to-end cascade trên domain thực tế.
3. Rà soát các cờ sarcasm/mixed/NEU. Chúng là rule hỗ trợ kiểm toán, không thay
   thế nhãn người. Chỉ đưa mẫu đã xác nhận và có provenance vào vòng fine-tune
   tiếp theo.
4. Đánh giá calibration, tốc độ, tỷ lệ review và chi phí/VRAM để xác định
   threshold phù hợp cho vận hành dài hạn.

### P1 — Đưa Airflow vào hoạt động an toàn

1. Mở Docker Desktop/Linux engine, rồi khởi động profile `orchestration`.
2. Cấu hình `NLP_PIPELINE_COMMAND` thành lệnh/webhook thực sự gọi GPU worker;
   Airflow container không có GPU và không được giả vờ chạy NLP.
3. Cấu hình SMTP bằng Gmail **App Password**, không dùng mật khẩu Gmail thông
   thường; điền `ALERT_EMAIL`, user, password và sender trong `.env` ngoài Git.
4. Unpause DAG `social_affiliate_product_pipeline`, theo dõi một run nhỏ trước
   khi bật lịch 6 giờ/lần. DAG hiện retry một lần sau 10 phút và chỉ email khi
   hết retry.

### P2 — Hoàn thiện sản phẩm và bảo vệ đồ án

- Bổ sung catalog affiliate thật có nguồn, trạng thái active và liên kết được
  kiểm chứng.
- Chụp lại screenshot/recording một run `COMPLETED` trên dashboard để làm demo.
- Hoàn tất báo cáo, slide, sơ đồ kiến trúc, dữ liệu benchmark, giới hạn nghiên
  cứu và cách tái lập kết quả.
- Thực hiện backup database, `.env` template và artefact model theo version trước
  khi demo/bảo vệ.

## 5. Cách kiểm tra an toàn trước khi chạy thật

Các lệnh dưới đây không crawl YouTube hoặc không nạp model GPU:

```powershell
# Kiểm tra luồng tổng và biến môi trường mà không gọi API/GPU
python run_product_pipeline.py --dry-run

# Kiểm tra Django và migration
python manage.py check
python manage.py makemigrations --check --dry-run

# Preview xử lý intent mà không ghi database (nếu command hỗ trợ dry-run)
python manage.py process_purchase_intent --dry-run

# Kiểm tra cấu hình orchestration, không khởi động service
docker compose --profile orchestration config --quiet
```

Trước một lượt chạy thật, cần chốt phạm vi kênh, quota còn lại, database đích,
`NLP_PIPELINE_VERSION`, thiết bị GPU và thư mục output. Không chạy discovery
kênh cùng product pipeline trừ khi chủ động cấp quota cho discovery.

## 6. Các nguồn sự thật trong repository

- Luồng kỹ thuật chi tiết: [ARCHITECTURE.md](ARCHITECTURE.md)
- Hướng dẫn lệnh và module: [README.md](README.md)
- Entry point pipeline: `run_product_pipeline.py`
- DAG tổng: `airflow/dags/social_affiliate_product_pipeline.py`
- Cấu hình deployment: `render.yaml`, `docker-compose.yml`
- Báo cáo model/run: `outputs/*.json`

## 2026-12-01 — Cascade failure-mode audit and rule/prompt hardening

- Audited the latest persisted run `render-vn-20261130T231222`: 42,752 Vietnamese comments, final NEG 17,105, NEU 9,897, POS 15,750; Qwen4B review succeeded for 15,872/15,873 candidates.
- Identified three main causes of the apparent negative skew: missed Vietnamese conversational questions without `?`, the over-broad `nóng` cue, and Qwen4B retaining NEG for information-seeking comments.
- Expanded `sentiment_review_rules.py` question patterns and narrowed the heat-related negative cue.
- Strengthened the contextual Qwen4B prompt to prioritize NEU for rule-confirmed information requests without explicit affect.
- Added regression tests; targeted cascade/rule suite: **32 passed**.
- Full production re-run is still required; old persisted rows remain unchanged for reproducibility.

## 2026-12-01 — Airflow daily schedule and retry policy

- Production DAG `social_affiliate_product_pipeline` is scheduled for **15:00 Asia/Ho_Chi_Minh daily**.
- Set `max_active_runs=1` to prevent overlapping quota/NLP runs.
- Set task retry policy to **5 retries**, with **10 minutes** between attempts.
- Existing `notify_on_final_failure` sends email only after the final retry, using `ALERT_EMAIL` and Airflow SMTP configuration.
- A new NLP run still requires the GPU worker command (`NLP_PIPELINE_COMMAND`) and the public Render `DATABASE_URL`; these credentials are not stored in the DAG.

