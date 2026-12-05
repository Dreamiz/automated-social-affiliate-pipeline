# AutomatedPipelineSystem

Hệ thống dữ liệu YouTube và phân tích phản hồi tiếng Việt phục vụ purchase
intent, gợi ý affiliate theo nội dung và dashboard Django.

## Tài liệu dự án

- [PROGRESS.md](PROGRESS.md): tiến độ đã kiểm chứng, metric hiện có, giới hạn
  hiện tại và thứ tự công việc còn lại.
- [ARCHITECTURE.md](ARCHITECTURE.md): kiến trúc dữ liệu, NLP cascade,
  intent/affiliate, deployment và Airflow.

Hai tài liệu này bổ sung cho README: README là hướng dẫn thao tác; PROGRESS và
ARCHITECTURE là nguồn tham chiếu cho trạng thái và thiết kế hệ thống.

## Kiến trúc vận hành đã chốt

Luồng **sản phẩm** không tìm kênh mới. Nó bắt đầu từ danh sách kênh đã được
chọn/lưu trước đó và mặc định chỉ dùng kênh có `snippet.country = VN`:

```text
Kênh VN đã có trong PostgreSQL
  → crawl metadata Video / Shorts
  → crawl bình luận Video / Shorts
  → lọc tiếng Việt
  → PhoBERT fine-tune
  → rule ngữ cảnh sarcasm / mixed / NEU
  → Qwen3-1.7B + LoRA
  → Qwen3-4B QLoRA review bắt buộc các câu khó
  → versioned NLP run trong PostgreSQL
  → purchase-intent scoring
  → Content Profile + RAG catalog retrieval
  → affiliate recommendation có provenance
  → Django dashboard / API
```

`channel_discovery.py` vẫn được giữ nhưng là luồng **tách riêng, chạy thủ
công, có ý thức quota**. Nó không phải task upstream của pipeline sản phẩm hay
Airflow DAG chính, nên một lượt chạy tổng không vô tình tiêu quota để tìm kênh.

Qwen inference cần GPU. Django/Render chỉ host dashboard, catalog và database;
GPU worker ghi kết quả NLP vào cùng PostgreSQL qua `DATABASE_URL`. Nếu worker
chạy ngoài Render (máy local/Colab), dùng **external PostgreSQL URL có SSL**;
URL internal Render chỉ dùng được giữa các service trong Render.

## 1. Chuẩn bị môi trường

Yêu cầu khuyến nghị:

- Windows 10/11
- Python 3.11
- PostgreSQL đang chạy ở cổng `5432`
- CUDA + PyTorch CUDA nếu muốn chạy PhoBERT/Qwen nhanh hơn
- Ollama nếu muốn gọi Qwen4B review qua API local

Tạo và kích hoạt virtual environment:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Nếu PowerShell chặn activate, có thể gọi Python trực tiếp:

```powershell
.\venv\Scripts\python.exe run_test_pipeline.py
```

## 2. Cấu hình `.env`

Tạo file `.env` ở thư mục gốc project. Không commit file này vào Git.

```dotenv
# YouTube Data API v3
API_KEY_1=your_key_here
API_KEY_2=optional_second_key

# PostgreSQL
DB_HOST=localhost
DB_PORT=5432
DB_NAME=postgres
DB_USER=postgres
DB_PASSWORD=your_password

# Thu thập Video/Short và bình luận từ channel có snippet.country = VN
CHANNEL_COUNTRY=VN
METADATA_CHANNEL_COUNTRY=VN
METADATA_CHANNELS_PER_RUN=10
CHANNELS_PER_RUN=10
COMMENT_CHANNEL_WORKERS=5
COMMENTS_PER_VIDEO=100
MAX_COMMENTS_PER_CHANNEL=1000

# AccessTrade Publisher API (tùy chọn; dùng để nạp catalog affiliate thật).
# Lấy key từ Publisher Profile, chỉ đặt trong .env/Render secret/Airflow secret.
ACCESSTRADE_CATALOG_SYNC_ENABLED=0
ACCESSTRADE_ACCESS_KEY=your_accesstrade_access_key
ACCESSTRADE_DATAFEEDS_PATH=/v1/datafeeds
ACCESSTRADE_MERCHANT=
ACCESSTRADE_DATE_FROM=
ACCESSTRADE_DATE_TO=
ACCESSTRADE_UPDATE_FROM=
ACCESSTRADE_UPDATE_TO=
# Tổng quota product/ngày, chia 50/50 một cách bền vững qua PostgreSQL.
YOUTUBE_DAILY_QUOTA_UNITS=10000
YOUTUBE_METADATA_QUOTA_SHARE=0.50
YOUTUBE_COMMENTS_QUOTA_SHARE=0.50
# Discovery tách riêng, chỉ bật khi chủ động cấp quota.
YOUTUBE_DISCOVERY_QUOTA_UNITS=0
YOUTUBE_QUOTA_TIMEZONE=Asia/Ho_Chi_Minh
YOUTUBE_QUOTA_TRACKING=1

# NLP / Qwen
NLP_MAX_COMMENTS=1000
QWEN_WORKERS=2
QWEN_REVIEW=1
QWEN_LORA_MAX_LENGTH=768
# 1 = giữ tầng Qwen3-1.7B + LoRA trước Qwen3-4B; 0 = PhoBERT gửi thẳng câu khó cho Qwen3-4B.
QWEN_1_7B_ENABLED=1
# qlora dùng adapter outputs/qwen3-4b_uit_qlora (mặc định); ollama là fallback bản gốc.
QWEN4B_BACKEND=qlora
QWEN4B_MAX_LENGTH=256
# Giới hạn offload cho GPU 4 GB; tăng nếu máy có VRAM cao hơn.
QWEN4B_GPU_MAX_MEMORY=3.5GiB
QWEN4B_CPU_MAX_MEMORY=12GiB

# Lưu trace từng batch NLP vào PostgreSQL (mặc định 1).
# CSV/JSON vẫn luôn được giữ tại outputs/ để export và khôi phục.
NLP_PERSIST_TO_POSTGRES=1
# Đặt lại khi thay đổi logic/prompt/rule có ảnh hưởng đến kết quả.
NLP_PIPELINE_VERSION=sentiment-cascade-2026.11

# Tạo dataset sarcasm/mixed tự động bằng OpenAI Batch API.
# ChatGPT/Codex Ultra không phải API model ID; dùng Terra + max trên API.
OPENAI_API_KEY=your_openai_api_key
OPENAI_GPT56_MODEL=gpt-5.6-terra
OPENAI_GPT56_REASONING_EFFORT=max

# Airflow gửi cảnh báo sau khi task dùng hết retry.
# Dùng Gmail App Password, tuyệt đối không dùng mật khẩu Gmail thông thường.
ALERT_EMAIL=owner@example.com
ALERT_SMTP_HOST=smtp.gmail.com
ALERT_SMTP_PORT=587
ALERT_SMTP_STARTTLS=True
ALERT_SMTP_SSL=False
ALERT_SMTP_USER=owner@example.com
ALERT_SMTP_PASSWORD=your_16_character_gmail_app_password
ALERT_SMTP_FROM=owner@example.com
```

Không đưa API key, mật khẩu database, token Hugging Face hoặc file model vào Git.

## 3. Thứ tự chạy khuyến nghị

### Luồng 0 — Discovery kênh (tách riêng, chỉ chạy khi chủ động dùng quota)

```powershell
python channel_discovery.py
```

Tìm kênh theo từ khóa trong `keywords.json`, phân loại danh mục và lưu vào
`youtube_channels`. Không chạy lệnh này như một phần của full product pipeline.

Nếu cần bổ sung `snippet.country` cho các kênh đã tồn tại, chạy riêng:

```powershell
python channel_country_backfill.py
```

### Luồng 1 — Data ingestion: Video/Shorts → comments

Metadata chỉ lấy các channel có `snippet.country = VN` theo mặc định
(`METADATA_CHANNEL_COUNTRY=VN`), tối đa `METADATA_CHANNELS_PER_RUN` channel:

```powershell
python video_short_ingestion.py
```

Lấy metadata video/Shorts của các kênh đã có trong database và lưu vào `videos`
và `youtube_shorts`. Nó không gọi `channel_discovery.py`.

Sau đó crawl comment **chỉ từ channel có `country = 'VN'`**:

```powershell
python run_comments_by_channel.py
```

Crawler dùng `youtube_comment_crawl_state` để tiếp tục từ page token cũ và
không gọi lại vô hạn video đã tắt comment/xóa. `youtube_api_quota_usage` là sổ
quota dùng chung: mặc định metadata Video/Short được tối đa 50% và comment tối
đa 50% của `YOUTUBE_DAILY_QUOTA_UNITS` trong ngày `Asia/Ho_Chi_Minh`. Khi một
nửa hết, đúng stage đó dừng có lỗi rõ ràng; nửa còn lại vẫn được bảo toàn cho
stage kia. Các giới hạn mặc định:

- 10 channel/lần chạy;
- 5 worker;
- tối đa 1.000 comment/channel/lần;
- tối đa 100 comment/video hoặc Short.

`master_run.py`, `etl_pipeline_runner.py`, `youtube_metadata_ingestion.py` và
`vn_comment_crawler.py` được giữ làm entry point tương thích. Chúng không còn
chain discovery với metadata.

Để xem quota đã được reserve (không làm thêm request YouTube):

```powershell
$env:YOUTUBE_QUOTA_STAGE='metadata'; python quota_budget.py
$env:YOUTUBE_QUOTA_STAGE='comments'; python quota_budget.py
```

Discovery kênh mặc định có budget bằng 0 để tránh hao quota ngoài ý muốn. Chỉ
khi thật sự muốn discovery mới đặt `YOUTUBE_DISCOVERY_QUOTA_UNITS` thành một số
dương cho lần chạy đó.

Nếu dashboard còn thiếu avatar Channel vì dữ liệu cũ chưa lưu
`snippet.thumbnails`, chỉ backfill phần ảnh (không crawl Video/Short/comment,
và không dùng phần quota metadata/comment của luồng sản phẩm):

```powershell
$env:YOUTUBE_DISCOVERY_QUOTA_UNITS=50
python backfill_channel_thumbnails.py --country VN
```

`channels.list` hỗ trợ tối đa 50 Channel/request; với 1.938 kênh VN, lượt
backfill đầy đủ tối đa khoảng 39 quota units ở stage `discovery`.

Khi Django đang dùng PostgreSQL Render riêng, đồng bộ **chỉ** avatar metadata
sau bước backfill (không copy lại Video/Short/comment) bằng External Database
URL ở biến môi trường của phiên PowerShell:

```powershell
$env:DATABASE_URL = 'postgresql://…?sslmode=require'
venv\Scripts\python.exe scripts\sync_render_channel_thumbnails.py --country VN
Remove-Item Env:DATABASE_URL
```

Metadata Video/Short mặc định chỉ ưu tiên kênh VN đã có ít nhất một nội dung
đang hiển thị trên dashboard. Điều này không có nghĩa các kênh còn lại đã
không có nội dung: chúng đang là **chưa xác minh** khi `crawl_status = NONE`.
Sau khi nhóm dashboard đã được ưu tiên, audit nhóm đó bằng entry point riêng:

```powershell
$env:METADATA_CHANNELS_PER_RUN=10
python audit_unverified_channels.py
```

Kênh trả về uploads playlist rỗng được lưu trạng thái `EMPTY`; lỗi API hoặc
quota dừng giữa chừng vẫn giữ `NONE`, nên hai trường hợp không bị lẫn.

Comment worker chỉ chọn các Video/Short chưa có state hoàn tất và ưu tiên nội
dung có lượt xem cao trong từng kênh. Mỗi lượt vẫn bị chặn bởi
`COMMENTS_PER_VIDEO` và `MAX_COMMENTS_PER_CHANNEL`, nên tổng comment hiển thị
trên YouTube không đồng nghĩa toàn bộ comment đã nằm trong PostgreSQL ngay ở
lượt đầu; crawl state sẽ tiếp tục từ `next_page_token` ở các lượt sau.

### Luồng 2 — Chạy pipeline NLP

```powershell
python run_test_pipeline.py
```

### Luồng 3 — Purchase intent và affiliate recommendation

```powershell
# Catalog demo (không có link affiliate thật), chỉ dùng khi chưa có AccessTrade.
python manage.py seed_affiliate_catalog --catalog data/affiliate_products.sample.json

# Đồng bộ Datafeeds từ AccessTrade vào AffiliateProduct (100 product/trang mặc định).
# Cần ACCESSTRADE_ACCESS_KEY trong .env; --dry-run gọi API nhưng không ghi DB.
python manage.py sync_accesstrade_catalog --dry-run
python manage.py sync_accesstrade_catalog --merchant <merchant_tu_access_trade> --max-pages 1
# Danh sách nổi bật ngắn, chỉ khi muốn dùng endpoint top_products:
python manage.py sync_accesstrade_catalog --source top-products --merchant <merchant_tu_access_trade>

# Từ catalog hiện hành, tính intent + Content RAG + affiliate recommendation.
python manage.py process_purchase_intent
```

`sync_accesstrade_catalog` mặc định dùng API Publisher chính thức `datafeeds`
(phân trang, tối đa 200 sản phẩm/trang); có thể chuyển sang `top_products` cho
danh sách nổi bật ngắn. Lệnh ghi
`product_id`, merchant, giá/giá khuyến mại, ảnh, product URL, affiliate URL và
payload nguồn vào `AffiliateProduct`. Nó **không** sinh link, không xóa hoặc
vô hiệu hóa product không xuất hiện trong một response, và không ghi đè record
catalog thủ công nếu trùng `external_id`. Khi chạy lệnh trên có catalog mới,
chạy `process_purchase_intent` (hoặc `refresh_content_rag`) để build lại RAG
retrieval cho NLP run hiện hành.

Lấy Access Key từ Publisher Profile của AccessTrade, đặt riêng trong `.env` hoặc
secret manager; không dán key vào README, terminal history, Git hay dashboard.
API này dùng `Authorization: Token <access_key>`. Xem tài liệu chính thức của
[xác thực Publisher](https://developers.accesstrade.vn/api-accesstrade-tai-lieu-tich-hop/authentication)
và [top products](https://developers.accesstrade.vn/api-publisher-vietnamese/top-cac-san-pham-ban-chay-nhat).

### Chạy một lệnh cho luồng sản phẩm (không bao gồm discovery)

```powershell
python run_product_pipeline.py
```

Lệnh này thực thi tuần tự `video_short_ingestion.py` →
`run_comments_by_channel.py` → `run_test_pipeline.py` →
`manage.py process_purchase_intent`. Dùng `--dry-run` để in lệnh kiểm tra mà
không cào dữ liệu hoặc nạp model.

Nếu muốn đồng bộ AccessTrade ngay trước intent/RAG trong lượt đó, cấu hình key
rồi thêm `--sync-accesstrade-catalog` (hoặc đặt
`ACCESSTRADE_CATALOG_SYNC_ENABLED=1`). Khi không bật, runner tiếp tục dùng
catalog đang có và không gọi API ngoài.

Kiểm tra số lượng bình luận:

```sql
SELECT source_type, COUNT(*) AS total_comments
FROM youtube_comments
GROUP BY source_type
ORDER BY source_type;
```

Kiểm tra crawler chỉ chọn channel Việt Nam:

```sql
SELECT COUNT(*) AS vn_channels
FROM youtube_channels
WHERE UPPER(COALESCE(country, '')) = 'VN';
```

Pipeline hiện tại:

1. Đọc bình luận từ `youtube_comments`.
2. Xác nhận ngôn ngữ bằng fastText `lid.176.ftz` trước PhoBERT; comment có
   top-label `vi` và confidence đạt `LANGUAGE_ID_MIN_CONFIDENCE` được đi tiếp.
   Khi `LANGUAGE_ID_ALLOW_MIXED_VI=1`, câu code-switching có bằng chứng tiếng
   Việt đủ mạnh (ví dụ “Đẹp quá, thank you”) cũng được nhận là `vi-mixed`; một
   từ Việt đơn lẻ hoặc một dự đoán ngoại ngữ confidence cao vẫn bị loại. Tải
   model một lần bằng `venv\Scripts\python.exe scripts\download_language_id_model.py`.
   Mọi quyết định, kể cả comment bị loại, được ghi vào
   `outputs/language_id_audit_<run_id>.csv`.
3. Chạy PhoBERT để dự đoán `POS`, `NEG`, `NEU`.
4. Rule tiền xử lý bắt cấu trúc tương phản, lời khen đi cùng sự cố, sarcasm/mixed và confidence thấp để chọn các câu cần Qwen3-1.7B + LoRA. Có thể tắt tầng này bằng `QWEN_1_7B_ENABLED=0`.
5. Qwen3-1.7B + LoRA chỉ sinh một nhãn `POS`/`NEG`/`NEU` bằng đúng prompt đã dùng khi fine-tune; nó không bị yêu cầu sinh JSON hay tự khai `sarcasm`/`mixed_sentiment`.
6. Mọi câu đã được PhoBERT/rule đánh dấu khó đều đi qua Qwen3-1.7B + LoRA **và bắt buộc đi tiếp** đến Qwen3-4B QLoRA. Qwen1.7B chỉ là tín hiệu trung gian, không thể chặn Qwen4B.
7. Rule `NEU_INFORMATION_REQUEST` nhận diện câu hỏi/xin thông tin thuần túy và bảo vệ nhãn cuối là `NEU`; không kích hoạt nếu có phàn nàn, thất vọng, lỗi lặp lại hoặc khen/chê rõ ràng. Rule này xử lý xu hướng các Qwen adapter gán nhầm câu hỏi kỹ thuật thành `NEG`.
8. Qwen3-4B nhận prompt review ngữ cảnh gồm tín hiệu sarcasm/mixed/`NEU_INFORMATION_REQUEST` từ rule nhưng vẫn chỉ sinh `POS`/`NEG`/`NEU`, đúng phạm vi UIT-VSFC đã fine-tune. Nhãn PhoBERT và Qwen1.7B không được đưa vào prompt Qwen4B để giữ review độc lập. Prompt được ghép theo token để luôn giữ rule, phần đầu/cuối của bình luận và hậu tố `Nhãn:` trong giới hạn VRAM. Adapter ở `outputs/qwen3-4b_uit_qlora/`.
9. Ghi rule evidence/đường đi của Qwen1.7B và Qwen4B để audit. Các trường `qwen17_*`, `rule_information_request_*`, `rule_neu_override`, `qwen4b_prompt_mode` và `qwen4_review_reasons` trong output giải thích cách một câu được review.
10. Khi chuyển từ PhoBERT sang Qwen, pipeline giải phóng PhoBERT khỏi GPU. Điều này không thay đổi nhãn Stage 1 nhưng trả lại VRAM cho Qwen1.7B/Qwen4B trên RTX 3050 4 GB.
11. Ghi kết quả vào:
   - `outputs/sentiment_results.csv`
   - `outputs/sentiment_results.json`
   - `outputs/sentiment_run_report.json` — số comment ở từng tầng, thời gian,
     throughput và cấu hình của lần chạy. Đây là báo cáo tốc độ vận hành, không
     phải metric accuracy trên YouTube vì dữ liệu crawl chưa có nhãn người gán.
   - PostgreSQL: `sentiment_analysis_runs` và `sentiment_comment_results` (mặc
     định bật). Mỗi batch có `run_id`, model manifest, fingerprint của rule,
     cấu hình và bằng chứng từng comment. Kết quả mới cũng giữ `video_id` để
     có thể nối sang content-based filtering/affiliate sau này.

### Quy ước nhãn sentiment và cờ ngữ cảnh

Ba nhãn cảm xúc là **một lựa chọn loại trừ nhau**; hai cờ dưới đây là thông tin
ngữ cảnh độc lập đi kèm nhãn cuối, không phải lớp sentiment thứ tư hoặc thứ năm.

| Thành phần | Định nghĩa vận hành |
| --- | --- |
| `POS` — Tích cực | Bình luận thể hiện hài lòng, khen, đồng tình hoặc đánh giá có lợi về nội dung/sản phẩm/dịch vụ. Không suy ra ý định mua chỉ từ nhãn này. |
| `NEG` — Tiêu cực | Bình luận thể hiện chê, phàn nàn, thất vọng, cảnh báo hoặc đánh giá bất lợi rõ ràng. |
| `NEU` — Trung lập/thông tin | Câu hỏi, yêu cầu thông tin, mô tả sự kiện hoặc phản hồi không có chiều khen/chê đủ rõ. Câu hỏi có phàn nàn vẫn là `NEG`; câu hỏi có khen rõ vẫn là `POS`. |
| `sarcasm_flag` | Cách nói, đối lập ngữ cảnh hoặc phóng đại khiến nghĩa bề mặt có thể trái với thái độ thực. Cờ này yêu cầu thận trọng khi diễn giải `POS`/`NEG`, nhưng không tự đổi nhãn. |
| `mixed_sentiment_flag` | Cùng một bình luận chứa cả ghi nhận tích cực và phê bình/góp ý tiêu cực đáng kể. Nhãn cuối vẫn chọn chiều thái độ trội; cờ giữ lại phần đối nghịch để audit. |

### Preview 200 câu — không ghi đè kết quả chính thức

Trước khi áp dụng rule/prompt mới cho full batch, chạy preview có giới hạn. Lệnh
dưới đây chỉ lấy comment thuộc channel có `country = VN`, chạy 200 câu trong bộ
nhớ, rồi in summary và các ca đại diện ra terminal; **không tạo/ghi đè**
`sentiment_results.csv`, JSON hay run report.

```powershell
$env:NLP_MAX_COMMENTS='200'
$env:NLP_REQUIRED_CHANNEL_COUNTRY='VN'
$env:NLP_DRY_RUN='1'
$env:NLP_RULE_PROFILE='candidate_20261122'
$env:QWEN4B_PROMPT_MODE='label_only'
venv\Scripts\python.exe run_test_pipeline.py
```

`candidate_20261122` là profile rule mặc định cho các lần chạy pipeline mới: nó
loại URL trước khi tìm sarcasm (tránh nhận nhầm `/s` trong link), chuẩn hóa
`ko/kh/hok/hong` thành phủ định, nhận diện phủ định nhiều từ như `không hư hỏng`
và `chẳng thấy chán`, bỏ qua lỗi đã được nói rõ là đã khắc phục, đồng thời chỉ
đánh dấu mixed khi có góp ý cải thiện đi kèm một sự ghi nhận tích cực. Dùng
`$env:NLP_RULE_PROFILE='baseline'` trước khi chạy nếu cần so sánh với logic cũ.
`label_only` dùng đúng họ prompt mà Qwen3-4B QLoRA đã thấy lúc fine-tune UIT-VSFC;
prompt review ngữ cảnh hiện tại vẫn được giữ khi không đặt biến môi trường này.

Với full crawl, dùng `run_full_pipeline_task.ps1` qua Windows Task Scheduler để
tránh giới hạn thời lượng terminal. Script ghi trạng thái tại
`outputs/full_pipeline_task_status.json` và log theo từng lần chạy tại
`outputs/full_pipeline_YYYYMMDD_HHMMSS.log`. Máy cần giữ đăng nhập, không sleep
và không đóng GPU driver cho đến khi `state` là `completed`.

Muốn chạy luôn purchase intent/affiliate sau NLP, thêm `-IncludeIntent`:

```powershell
.\run_full_pipeline_task.ps1 -IncludeIntent
```

Để xem tiến độ khi full pipeline đang chạy, mở một terminal khác và dùng:

```powershell
venv\Scripts\python.exe monitor_pipeline.py
```

CLI hiển thị stage, thanh tiến độ, số câu đã xong/tổng số, throughput live, ETA
live, nhiệt độ/VRAM/GPU utilization. ETA live chỉ xuất hiện sau ít nhất hai lần
refresh và không bị sai khi Windows từng sleep. Dùng `Ctrl+C` chỉ đóng màn hình
monitor, không dừng pipeline. Các tùy chọn hữu ích: `--refresh 2`, `--once`,
và `--no-clear`.

Khi cần tắt máy **sau một lần chạy full thành công**, có thể dùng
`watch_pipeline_and_shutdown.ps1`. Watcher chỉ gọi Windows shutdown khi status
là `completed` với `exit_code = 0`, hoặc khi worker kết thúc và có report đầu ra
mới xác nhận thành công; nếu pipeline lỗi thì máy vẫn bật để kiểm tra log.
Trong lúc chờ, watcher ngăn Windows tự sleep do idle. Shutdown có thời gian chờ
120 giây và có thể hủy bằng `shutdown /a`.

Bộ lọc tiếng Việt hiện là heuristic, không phải bộ nhận diện ngôn ngữ tuyệt đối. Vì vậy vẫn có thể cần kiểm tra hoặc huấn luyện thêm một language classifier riêng.

Qwen3-4B QLoRA được train trên UIT-VSFC cho `POS/NEG/NEU`; không được coi là model đã train trực tiếp cho sarcasm/mixed/aspect. Các cờ này do `sentiment_review_rules.py` tạo có giải thích; chỉ những dòng `manual_review_required=True` mới cần audit định kỳ. Đặt `QWEN4B_BACKEND=ollama` chỉ khi muốn dùng bản Qwen gốc qua Ollama, không phải adapter fine-tune.

Nếu trước đây quá trình tải Qwen3-4B bị ngắt và cache chứa shard 0 byte, sửa cache một lần bằng:

```powershell
python repair_qwen4b_base.py
```

Base model Qwen3-4B là bắt buộc vì QLoRA chỉ lưu phần adapter; cần để trống vài GB ở ổ cache Hugging Face (hiện cấu hình là `D:\HFCache`).

### Bước F — Bộ 10.000 pseudo-label (legacy, không dùng train)

`build_youtube_sentiment_dataset.py` cùng `outputs/youtube_sentiment_dataset/` được giữ lại làm dữ liệu tham chiếu, nhưng không còn nằm trong luồng huấn luyện. Không dùng `youtube_comments_10000_pseudo_labeled.csv` hoặc `youtube_comments_review_queue.csv` để train/đánh giá metric.

**Chính sách huấn luyện hiện tại:** PhoBERT/Qwen tiếp tục được train và đánh giá trên UIT-VSFC có nhãn thật. Chỉ khi mô hình đạt ít nhất **96% accuracy trên một tập validation/test có nhãn người gán độc lập**, các mẫu YouTube nghi vấn mới được rà soát rồi thêm vào vòng fine-tune kế tiếp. Không dùng accuracy so với pseudo-label để mở điều kiện này. `weak_label` bên dưới chỉ là candidate có kiểm soát, không tự động vượt qua điều kiện này.

### Bộ 120 mẫu YouTube cân bằng để gán nhãn đầu tiên

```powershell
python build_youtube_seed_120.py
```

Module tạo 120 candidate gồm 40 `POS`, 40 `NEG`, 40 `NEU`, chọn theo score PhoBERT cao và giới hạn tối đa 5 mẫu/channel trong mỗi nhãn. Kết quả ở `outputs/youtube_seed_120/youtube_120_high_confidence_candidates.csv`. Các cột `human_sentiment`, `human_sarcasm`, `human_mixed_sentiment` phải được người dùng rà soát trước khi dùng train. Bộ này **không phải test set** vì chọn score cao sẽ tạo sai lệch đánh giá.

Sau khi điền `human_sentiment` (`POS`/`NEG`/`NEU`) cho đủ 120 dòng, chạy:

```powershell
python build_youtube_seed_120.py --promote-confirmed
```

Lệnh này archive batch đã xác nhận, thêm các nhãn người gán vào `outputs/youtube_human_verified/youtube_verified_sentiment.csv`, rồi thay chính file candidate bằng 120 comment mới chưa từng chọn. Dataset verified mới là dữ liệu được phép dùng train.

Fine-tune tiếp từ checkpoint PhoBERT UIT bằng nhãn YouTube đã xác nhận:

```powershell
python train_phobert.py --base-model outputs/phobert_uit_vsfc_finetuned --verified-youtube-csv outputs/youtube_human_verified/youtube_verified_sentiment.csv --youtube-repeat 5 --model-output-dir outputs/phobert_uit_vsfc_youtube_adapted --report-prefix phobert_youtube_adaptation
```

Lệnh trên chỉ đọc `human_sentiment`, không đọc `suggested_sentiment`/pseudo-label. Test UIT-VSFC vẫn không bị thay đổi.

### Weak-label có kiểm soát và batch rule audit

Sau một lần chạy **không** dùng `NLP_DRY_RUN`, `run_test_pipeline.py` ghi thêm các trường `weak_label_*`. Đây là nhãn tự động có nguồn, lý do và phiên bản policy để audit; **không phải human-verified, không phải ground truth, không dùng để báo accuracy/Macro-F1**.

Policy hiện chỉ cho phép đưa một dòng vào candidate weak-label khi thỏa tất cả điều kiện liên quan:

- Không có lỗi dữ liệu, không có `sarcasm`/`mixed_sentiment` là `TRUE` hoặc `UNCERTAIN`.
- Với câu khó: PhoBERT, Qwen3-1.7B+LoRA và Qwen3-4B+QLoRA phải cùng nhãn `POS`/`NEG`/`NEU`; PhoBERT score tối thiểu 0,75.
- Với câu đơn giản không route Qwen: PhoBERT score tối thiểu 0,98.
- Với câu hỏi/xin thông tin: rule phải xác nhận; PhoBERT và Qwen3-4B phải cùng là `NEU`, PhoBERT score tối thiểu 0,80. Qwen3-1.7B vẫn được lưu để audit nhưng không phủ quyết nhánh này vì đã quan sát bias `NEU → NEG` của adapter 1.7B trên nhóm câu hỏi.

Tạo các batch sau khi pipeline đã xuất `outputs/sentiment_results.csv` theo schema mới:

```powershell
python build_weak_label_batches.py
```

Kết quả:

- `outputs/weak_label_batches/weak_label_sentiment_120.csv`: tối đa 40 mẫu `POS`, 40 `NEG`, 40 `NEU`, lấy theo `weak_label_selection_score` và giới hạn 5 mẫu/channel/nhãn.
- `outputs/weak_label_batches/context_rule_audit_240.csv`: tối đa 120 tín hiệu sarcasm và 120 tín hiệu mixed theo score rule cao nhất. Ưu tiên `TRUE`; chỉ dùng `UNCERTAIN` để đủ batch audit và giữ nguyên mức tín hiệu trong CSV. Đây chỉ là batch audit rule, **không** phải nhãn sentiment để train.
- `outputs/weak_label_batches/weak_label_batch_metadata.json`: số lượng thực tế và shortfall. Script không tự hạ chuẩn nếu một nhãn không đủ 40/120 mẫu.

Muốn dùng batch 120 để fine-tune PhoBERT phải opt-in rõ ràng; không có lệnh nào tự train từ output pipeline:

```powershell
python train_phobert.py --base-model outputs/phobert_uit_vsfc_finetuned --weak-label-csv outputs/weak_label_batches/weak_label_sentiment_120.csv --weak-label-repeat 1 --model-output-dir outputs/phobert_uit_vsfc_weak_label_adapted --report-prefix phobert_weak_label_adaptation
```

Lệnh này chỉ nhận dòng `weak_label_status=ELIGIBLE` và `weak_label_eligible_for_training=True`; metric vẫn chỉ tính trên UIT-VSFC test chưa đụng tới.

### Dataset sarcasm/mixed do Codex trực tiếp gán nhãn

Dataset context có nhãn gốc do Codex đọc ngữ cảnh và gán (`label_source=codex_model_annotation`). Ngày 23-11-2026, chủ đồ án đã rà bằng mắt và duyệt toàn bộ tập hiện hành; trạng thái được ghi trong `outputs/codex_context_dataset/project_owner_context_approval.json` và các cột `human_review_*` của dataset. Nguồn Codex vẫn được giữ nguyên theo từng dòng để truy vết; vì chỉ có một người duyệt, đây là **project-owner-approved internal reference**, chưa phải benchmark đa người gán độc lập.

Gói hiện tại gồm hai nguồn tách biệt:

- `outputs/codex_context_dataset/youtube_codex_sarcasm_mixed_dataset.csv`: 240 bình luận YouTube thật đã được Codex đọc trực tiếp; giữ nguyên `comment_id`, `channel_id`, text, confidence và ghi chú nhãn.
- `outputs/codex_context_dataset/codex_controlled_seed_examples.csv`: ví dụ kiểm soát do Codex soạn để phủ các cấu trúc sarcasm/mixed hiếm. Các dòng này có `source_kind=CODEX_AUTHORED_CONTROLLED_SEED`, không được coi là bình luận YouTube tự nhiên.

Tạo lại hai nguồn và dataset tổng hợp:

```powershell
venv\Scripts\python.exe build_codex_controlled_context_seed.py
venv\Scripts\python.exe build_codex_context_dataset.py
```

`build_codex_context_dataset.py` lưu report tại `outputs/codex_context_dataset/codex_context_dataset_report.json`, gồm phân bố nhãn, split, số dòng theo `source_kind` và trạng thái duyệt của chủ đồ án. Vì sarcasm trong comment thật rất hiếm, metric sau train chỉ là đánh giá nội bộ theo tập đã duyệt; không được thay thế đánh giá trên một test set lớn do nhiều người gán độc lập.

Huấn luyện detector PhoBERT đa nhãn tách riêng khỏi PhoBERT sentiment ba lớp:

```powershell
venv\Scripts\python.exe train_context_detector.py --epochs 3 --batch-size 8
```

Kết quả mặc định nằm ở `outputs/phobert_codex_context_detector/`. Model có hai đầu boolean độc lập (`sarcasm`, `mixed_sentiment`), vì một bình luận có thể đồng thời mang cả hai; không ép chúng thành các lớp loại trừ nhau với `POS`/`NEG`/`NEU`.

Để đối chiếu công bằng detector với hai phiên bản rule đã dùng trước đó, chạy:

```powershell
venv\Scripts\python.exe evaluate_context_comparison.py --split test
```

Lệnh xuất `outputs/context_evaluation/context_comparison_test.json` và CSV từng
dòng tương ứng. Báo cáo luôn tách `CODEX_AUTHORED_CONTROLLED_SEED` khỏi
`YOUTUBE_COMMENT_DIRECT_CODEX_ANNOTATION`, vì ví dụ kiểm soát do Codex soạn có
thể làm điểm tổng thể cao hơn thực tế vận hành. Lần đo nội bộ ngày 23-11-2026
trên 56 dòng test cho thấy: rule baseline đạt exact-match 32,14% / macro-F1
17,50%; rule candidate đạt 42,86% / 20,00%; detector đạt 85,71% / 87,33%.
Tuy nhiên, phần YouTube thật chỉ có 24 dòng (1 sarcasm, 5 mixed): candidate
đạt 58,33% / 26,32%, detector đạt 70,83% / 27,27%. Các dòng hiện đã được chủ
đồ án duyệt, nhưng lượng mẫu thật vẫn nhỏ và chưa có nhiều người gán độc lập;
vì vậy detector có thể dùng để route/audit trong lần chạy Airflow đầu, chưa nên
tự ghi đè `final_sentiment` cho đến khi có tập YouTube thực tế lớn hơn.

### Tùy chọn mở rộng: gán nhãn qua OpenAI Batch API

`gpt56_context_dataset.py` được giữ lại như một lựa chọn mở rộng riêng, không phải luồng đang dùng. Trong OpenAI API, model ID phù hợp là `gpt-5.6-terra` với reasoning `max`; `Ultra` là chế độ sản phẩm, không phải API model ID. Khi có `OPENAI_API_KEY`, có thể chuẩn bị/submit/collect batch theo [OpenAI Batch API](https://developers.openai.com/api/docs/guides/batch) và [GPT-5.6 Terra](https://developers.openai.com/api/docs/models/gpt-5.6-terra).

```powershell
venv\Scripts\python.exe gpt56_context_dataset.py prepare --limit 2400
venv\Scripts\python.exe gpt56_context_dataset.py submit
venv\Scripts\python.exe gpt56_context_dataset.py status
venv\Scripts\python.exe gpt56_context_dataset.py collect
```

Dataset API phải được train/evaluate thành một experiment riêng; không tự ghi đè dataset Codex hiện tại.

## 4. Huấn luyện model

### Fine-tune PhoBERT

```powershell
python train_phobert_sentiment.py
```

Dữ liệu ground truth nằm trong `data/uit_vsfc/`. Kết quả so sánh và confusion matrix nằm trong `outputs/`.

### Fine-tune Qwen bằng LoRA

```powershell
python train_qwen_lora_sentiment.py
```

Chương trình cho chọn phiên bản Qwen:

```text
1. Qwen3-0.6B
2. Qwen3-1.7B
3. Qwen3-4B
```

Khuyến nghị dùng Qwen3-1.7B cho LoRA trên GPU 4 GB. Adapter hiện dùng trong pipeline mặc định là:

```text
outputs/qwen3-1.7b_lora_sentiment/
```

Ví dụ giới hạn dữ liệu để test nhanh:

```powershell
python train_qwen_lora.py --model-name Qwen/Qwen3-0.6B --max-train 500 --max-test 100
```

Lưu ý: nhãn từ `sentiment_results.*` là pseudo-label, không được xem là ground truth khi đánh giá accuracy. Ground truth chính của quá trình đánh giá là UIT-VSFC.

### Fine-tune Qwen3-4B bằng Colab QLoRA (chỉ dùng UIT-VSFC)

Notebook [notebooks/colab_train_qwen3_4b_uit_qlora.ipynb](notebooks/colab_train_qwen3_4b_uit_qlora.ipynb) chỉ dùng `UIT-VSFC_train.csv`, `UIT-VSFC_valid.csv` và `UIT-VSFC_test.csv`; không dùng pseudo-label YouTube hay review queue. Trên Colab, chọn GPU T4 hoặc mạnh hơn, đặt ba file CSV vào `Google Drive/AutomatedPipelineSystem/data/uit_vsfc/`, rồi chạy notebook từ trên xuống.

Colab lưu adapter và report vào `Google Drive/AutomatedPipelineSystem/outputs/qwen3-4b_uit_qlora/`, đồng thời tải file ZIP về. Sau khi tải ZIP về máy, import vào project bằng:

```powershell
python import_colab_qwen4b_artifact.py "C:\Users\JUN\Downloads\qwen3-4b_uit_qlora.zip"
```

Kết quả sẽ nằm ở `outputs/qwen3-4b_uit_qlora/`.

### So sánh công bằng hai cascade trên Colab

Để quyết định có cần giữ Qwen3-1.7B hay dùng Qwen3-4B trực tiếp sau PhoBERT
trên raw YouTube comments, dùng [hướng dẫn Colab](docs/COLAB_CASCADE_COMPARISON.md).
Điền nhãn người vào `sentiment_gold` trước khi chạy. Script
`evaluate_cascade_variants.py` dùng cùng raw comment set, cùng router/rule
baseline và cùng prompt label-only; nó xuất accuracy, macro-F1 và confusion
matrix riêng cho PhoBERT-only, PhoBERT→Qwen1.7B và PhoBERT→Qwen4B.

### Qwen3-4B review cho batch YouTube 120 câu

Sau khi adapter Qwen3-4B QLoRA đã train và có metric UIT-VSFC đạt yêu cầu, chạy review riêng cho batch 120 câu:

```powershell
python review_seed_120_qwen4b.py --device cuda
```

Kết quả nằm tại `outputs/qwen3-4b_uit_qlora/youtube_120_pretrain_review.csv`. File này giữ riêng dự đoán PhoBERT, nhãn Qwen3-4B và `human_sentiment`; không ghi đè file candidate hay nhãn người gán. Nếu CSV candidate đã từng được Excel lưu với encoding Windows, script lấy lại phần `text` gốc từ nguồn UTF-8 theo `comment_id` trước khi review.

120 câu chỉ là **YouTube holdout trước khi train** nếu chưa từng được dùng để fine-tune Qwen3-4B. Sau khi dùng các nhãn này để fine-tune bất kỳ model nào, không được tiếp tục báo metric của chính model đó trên cùng 120 câu là accuracy độc lập; khi ấy phải tạo batch mới chưa từng dùng để đánh giá.

### Rule validation cho sarcasm và mixed sentiment

Chạy bộ rule độc lập sau khi đã có dự đoán PhoBERT và, nếu có, file review Qwen3-4B:

```powershell
python run_sentiment_rule_review.py
```

Kết quả được ghi tại:

```text
outputs/sentiment_rule_review/youtube_120_rule_review.csv
outputs/sentiment_rule_review/youtube_120_rule_review.json
```

`sentiment_review_rules.py` phân tích bằng chứng tích cực/tiêu cực theo mệnh đề và khía cạnh, cấu trúc tương phản, lời khen cường điệu đi kèm kết quả xấu, phủ định, emoji/cười mỉa và lỗi mã hóa. Các trạng thái chính:

- `PASS`: trường hợp đơn giản, không có xung đột đáng kể.
- `PASS_WITH_COMPLEX_FLAGS`: có bằng chứng mạnh cho sarcasm hoặc mixed sentiment.
- `REVIEW_MODEL_DISAGREEMENT`: PhoBERT và Qwen không đồng ý.
- `REVIEW_RULE_UNCERTAIN`: tín hiệu phức tạp nhưng rule chưa đủ chắc.
- `REVIEW_LOW_CONFIDENCE`: score PhoBERT dưới ngưỡng.
- `REJECT_DATA_QUALITY`: văn bản rỗng hoặc có dấu hiệu lỗi encoding.

Rule được dùng để giảm số mẫu cần kiểm tra thủ công và phù hợp làm một task batch trong Airflow. Rule **không được xem là nhãn người**. Chỉ các dòng thực sự có `human_sentiment`/`human_sarcasm`/`human_mixed_sentiment` mới được dùng để tính metric so với human reference; nếu thiếu, các cột đánh giá trả về `NOT_EVALUABLE`.

### Đánh giá độc lập Qwen3-4B

```powershell
python evaluate_qwen4b.py --max-test 10
python evaluate_qwen4b.py --workers 1 --resume
```

Module này chạy Qwen3-4B gốc trên `UIT-VSFC_test.csv` mà không đưa nhãn thật vào prompt. Kết quả được ghi vào `outputs/qwen4b_independent_eval_report.json`, `outputs/qwen4b_independent_eval_predictions.csv` và `outputs/qwen4b_independent_confusion_matrix.csv`. Dùng `--max-test 10` để kiểm tra Ollama trước; chạy toàn bộ 3.166 câu có thể mất nhiều thời gian.

### Đánh giá end-to-end trên YouTube bằng nhãn người

Metric UIT-VSFC đo chất lượng trên dataset chuẩn, nhưng không thay thế được
kiểm chứng trên bình luận YouTube thật. Trước khi chốt mô hình tổng, tạo một
holdout 300 câu cân bằng `POS`/`NEG`/`NEU`:

```powershell
python build_youtube_e2e_holdout.py
```

Script tạo hai file tách biệt trong `outputs/evaluation/`:

- `youtube_e2e_holdout_annotation_300.csv`: file **blind** cho người gán nhãn.
  Chỉ điền `human_sentiment` (`POS`/`NEG`/`NEU`), `human_sarcasm`,
  `human_mixed_sentiment`, người đánh giá/ngày/ghi chú. Không mở file prediction
  trong khi đang gán nhãn.
- `youtube_e2e_holdout_predictions_300.csv`: dự đoán PhoBERT, Qwen1.7B,
  Qwen4B và cascade cuối; giữ tách khỏi reviewer để tránh thiên lệch.

Holdout có vai trò `E2E_HOLDOUT_DO_NOT_TRAIN`: **không** dùng bất kỳ dòng nào
trong đó để fine-tune trước khi báo metric. Sau khi hoàn tất nhãn người, chạy:

```powershell
python evaluate_youtube_e2e.py
```

Lệnh sinh `youtube_e2e_evaluation_report.json` và confusion matrix riêng cho
PhoBERT, Qwen1.7B, Qwen4B, final cascade. Chỉ các nhãn người hợp lệ mới được
tính accuracy/Macro-F1; script không bao giờ lấy model/rule làm ground truth.
Nếu cần tạo holdout khác (vì holdout cũ đã được dùng train), dùng thư mục output
khác hoặc `--overwrite` **chỉ khi file annotation cũ chưa có nhãn người**.

## 5. Chức năng từng module

### Airflow và dbt

`dbt-postgres` đã được cài trong môi trường riêng `dbt_venv` để tránh xung đột với PyTorch, Transformers và các package ML của `venv` chính:

```powershell
.\dbt_venv\Scripts\Activate.ps1
dbt --version
```

Airflow vận hành qua Docker Linux và không cài vào `venv` ML. Compose chính thức
của đồ án là `docker-compose.yml` ở thư mục gốc. Render Blueprint **không** chạy
Airflow; Render chỉ host Django dashboard và PostgreSQL. Vì vậy Airflow chỉ chạy
khi Docker Desktop đang mở ở chế độ Linux containers và profile `orchestration`
được bật ở máy/worker vận hành:

```powershell
# Dashboard Django + PostgreSQL
docker compose up --build

# Dashboard + PostgreSQL + Airflow (chạy nền)
docker compose --profile orchestration up --build -d
docker compose --profile orchestration ps
```

Mở `http://127.0.0.1:8080`, đăng nhập Airflow và bật DAG chính khi đã xác nhận
quota/GPU. DAG mới được tạo ở trạng thái pause để không vô tình tiêu YouTube
quota; scheduler chỉ tạo run sau khi DAG được unpause. Sau khi Airflow chạy, có
hai DAG độc lập:

- `social_affiliate_product_pipeline`: `Video/Short → comment → GPU NLP →
  purchase intent → affiliate`. Không có discovery kênh.
- `channel_discovery_manual`: không có schedule. Chỉ trigger khi chủ động dùng
  YouTube Search quota để mở rộng sổ cái kênh.

Airflow container không chứa PyTorch/Qwen. Trước khi bật task `run_gpu_nlp_cascade`,
cấu hình `NLP_PIPELINE_COMMAND` thành lệnh/webhook của GPU worker đã duyệt. Nếu
biến này trống, task thất bại rõ ràng thay vì giả vờ chạy Qwen bằng CPU.

Hai DAG đều gọi `alerting.notify_on_final_failure`: sau khi task dùng hết retry,
Airflow gửi email đến `ALERT_EMAIL`. Để gửi qua Gmail, tạo **App Password** khi
đã bật 2-Step Verification, rồi đặt `ALERT_SMTP_USER`,
`ALERT_SMTP_PASSWORD` và `ALERT_SMTP_FROM` trong `.env`; không ghi mật khẩu Gmail
thường hoặc App Password vào Git. Nếu thiếu SMTP credential, task vẫn thất bại
đúng và log cảnh báo thay vì làm mất lỗi gốc.

Khi cần dừng local stack:

```powershell
docker compose --profile orchestration down
```

`requirements-dbt.txt` giữ riêng dependency dbt; không cài Airflow vào
`requirements.txt` chính vì Airflow cần bộ constraint và môi trường Linux/Docker riêng.

### Django dashboard, purchase intent và affiliate

Sau khi có một `sentiment_analysis_runs.status = COMPLETED`, lệnh
`process_purchase_intent` tạo bảng audit `PurchaseIntentAssessment` và chỉ gợi
ý product khi tín hiệu mua rõ, không có cờ sarcasm/mixed cần review. Trong cùng
lượt chạy, hệ thống tạo Content Profile cho Video/Short từ title, description
và category, rồi RAG truy xuất các product có bằng chứng khớp trong catalog.
`matched_terms` và field nguồn được lưu để giải thích; link affiliate luôn do
catalog thật trong Django Admin quản lý hoặc AccessTrade Publisher API đồng bộ
có provenance, không bao giờ do model tự bịa.

```powershell
python manage.py migrate
python manage.py bootstrap_operational_schema
# Optional: đồng bộ AccessTrade trước, sau đó chạy intent + Content RAG + affiliate decision.
python manage.py sync_accesstrade_catalog --merchant <merchant_tu_access_trade>
# Lệnh này chạy intent + Content RAG + affiliate decision cho NLP run COMPLETED mới nhất.
python manage.py process_purchase_intent
# Chỉ refresh Content Profile/RAG retrieval của một run, không tính lại intent.
python manage.py refresh_content_rag --run-id <RUN_ID>

# Build semantic vector indexes (PostgreSQL + pgvector, worker NLP only).
# The content_product namespace stores video/short context and active products;
# purchase_intent stores labelled intent examples for semantic review.
python manage.py migrate
python manage.py build_vector_rag --namespace all --run-id <RUN_ID>

# Rebuild only one namespace when iterating on a model or ruleset.
python manage.py build_vector_rag --namespace content --run-id <RUN_ID>
python manage.py build_vector_rag --namespace intent --run-id <RUN_ID>
python manage.py runserver
```

Mở `http://127.0.0.1:8000/` cho dashboard, `/catalog/` cho catalog và
`/admin/` để quản lý product/link sau khi đã tạo superuser.

Dashboard không dùng một cụm "tổng số" tách rời làm màn hình chính. Phần đầu
trang chỉ giải thích phạm vi corpus VN và trạng thái NLP; bảng trung tâm là
`Channels | Videos | Shorts | Total views | Subscribers | Final label | Intent /
affiliate`. Hai số Video và Shorts là link drill-down:

| Route | Nội dung hiển thị |
|---|---|
| `/channels/<channel_id>/` | Trang tóm tắt một channel, gồm quy mô, nhãn hiện có, intent và gợi ý sản phẩm. |
| `/channels/<channel_id>/video/` | Danh sách Video, title, views, likes, comment count và final label; tối đa 50 dòng/trang, có scroll và phân trang. |
| `/channels/<channel_id>/short/` | Tương tự cho Shorts. |
| `/content/video/<video_id>/` hoặc `/content/short/<video_id>/` | Metadata nội dung, line chart nhịp comment, bar chart sentiment, pie chart sarcasm/mixed, bảng comment giới hạn 250 dòng và gợi ý affiliate. |

Raw corpus vẫn xem được trong khi GPU worker đang chạy. `Final label`, biểu đồ
sentiment/context, purchase intent và affiliate chỉ được nối vào sau khi một
NLP run được persist ở trạng thái `COMPLETED`; không hiển thị số liệu giả khi
chưa có dữ liệu. Biểu đồ hiện sử dụng dữ liệu nguồn và kết quả PhoBERT + Qwen
cascade đã lưu. Dự án chưa triển khai SVM/KNN, nên giao diện không gọi nhầm các
biểu đồ này là SVM/KNN.

Mỗi Channel, Video và Short trong dashboard đều có thumbnail. Avatar Channel lấy
từ `youtube_channels.metadata.thumbnails` đã lưu khi channel discovery; Video/Short
tạo trực tiếp từ `video_id` theo URL
`https://i.ytimg.com/vi/<video_id>/hqdefault.jpg`. Cách này không cần crawl lại,
không cần migration và không tiêu thêm YouTube API quota; nếu ảnh nguồn không còn,
giao diện ẩn ảnh đó thay vì thay bằng ký tự đầu tên Channel hoặc làm hỏng bảng.

### Dashboard riêng tư, user và tìm kiếm

Dashboard, trang Channel/Video/Short, catalog và `/api/summary/` yêu cầu đăng
nhập. Chỉ `superuser` hoặc user thuộc một trong hai group `Dashboard Viewer` /
`Dashboard Analyst` mới đọc được dữ liệu; `/health/` vẫn công khai để Render
health check hoạt động. Build Render tự chạy `bootstrap_dashboard_roles` sau
`migrate`, nên hai group quyền luôn có sẵn trước khi tạo user. Admin cấp/thu quyền bằng Django Admin (`/admin/`) hoặc
bằng các lệnh không lưu password vào Git:

```powershell
# Chạy một lần cho mỗi database sau khi đã migrate schema Django.
venv\Scripts\python.exe manage.py migrate
venv\Scripts\python.exe manage.py bootstrap_dashboard_roles

# Tạo admin; password chỉ sống trong process PowerShell hiện tại
$env:DASHBOARD_USER_PASSWORD = 'đổi-thành-mật-khẩu-mạnh'
venv\Scripts\python.exe manage.py provision_dashboard_user --username quan_admin --role admin
Remove-Item Env:DASHBOARD_USER_PASSWORD

# Tạo Viewer/Analyst. Thêm --reset-password chỉ khi chủ động reset user đã có.
$env:DASHBOARD_USER_PASSWORD = 'đổi-thành-mật-khẩu-mạnh'
venv\Scripts\python.exe manage.py provision_dashboard_user --username analyst_01 --role analyst
Remove-Item Env:DASHBOARD_USER_PASSWORD
```

Khi triển khai Render lần đầu, có thể tạo ba tài khoản khởi tạo mà không đưa mật
khẩu vào Git. Thêm các biến bí mật sau trong Render Environment rồi chạy một
Manual Deploy: `DASHBOARD_ADMIN_USERNAME`, `DASHBOARD_ADMIN_PASSWORD`,
`DASHBOARD_ANALYST_USERNAME`, `DASHBOARD_ANALYST_PASSWORD`,
`DASHBOARD_VIEWER_USERNAME`, `DASHBOARD_VIEWER_PASSWORD`. Build sẽ tạo (hoặc
cập nhật role của) các user tương ứng; user đã tồn tại không bị đổi mật khẩu.

Để đổi mật khẩu của tài khoản đã có, giữ sáu biến trên với giá trị mới, đặt
`DASHBOARD_RESET_PASSWORDS=1`, rồi chạy **một** Manual Deploy. Sau build thành
công phải đổi biến này về `0`; như vậy password không bị ghi lại trong mã nguồn
hay bị đặt lại ở mọi lần Render tự deploy. Nhập tên đăng nhập và mật khẩu demo
được chủ dự án cung cấp trực tiếp trong Render Environment, không commit chúng
vào GitHub. Đăng nhập tại `/accounts/login/`. Sau lần khởi tạo, quản trị viên
đăng nhập `/admin/` để tạo thêm user/gán group và nên xóa các biến `*_PASSWORD`
khỏi Render Environment để không giữ mật khẩu khởi tạo dài hạn.

Dashboard tự ẩn các Channel chưa có Video/Short khỏi bảng để tránh loãng, nhưng
không xóa chúng khỏi PostgreSQL. Ô tìm kiếm Channel hỗ trợ tên/Channel ID; ô ở
danh sách Video hoặc Short hỗ trợ tiêu đề/Video ID. Trên dashboard, tìm kiếm tự
áp dụng sau khoảng 400 ms khi người dùng dừng gõ (nút tìm kiếm vẫn dùng được khi
tắt JavaScript). Bộ lọc này đồng thời giới hạn bảng Channel, phạm vi
Video/Short, các chỉ số purchase intent và danh sách gợi ý affiliate; không ảnh
hưởng bất kỳ dữ liệu nguồn nào. Django Admin dùng cùng giao diện màu YouTube/
Shopee và có nút **Về dashboard**.

### Render, GitHub Actions và giới hạn GPU

`render.yaml` tạo một web service Django và Render PostgreSQL ở cấu hình free;
nó không deploy Qwen model hoặc Render Cron Job. Purchase intent được refresh
ngay ở stage cuối của product pipeline/Airflow DAG sau NLP. GPU worker (máy
local/Colab hoặc worker riêng) dùng **external** `DATABASE_URL` của Render để
ghi ingestion/NLP vào đúng database mà dashboard đọc; service Render tự dùng
URL internal được Blueprint inject. Có thể bổ sung Render Cron Job sau này nếu
chấp nhận plan có phí.

Khi database Render còn mới, bootstrap corpus đã có thay vì crawl lại và tiêu
quota. `scripts/bootstrap_render_corpus.py` chỉ copy kênh có
`snippet.country = VN`, Video/Short, comment và crawl state; thao tác là upsert
không xóa dữ liệu đích. Chạy worker local với `DATABASE_URL` external có SSL
đặt tạm trong environment, rồi xóa biến sau khi hoàn tất:

```powershell
# DATABASE_URL phải là External Database URL của Render; không ghi URL này vào Git.
$env:DATABASE_URL = 'postgresql://…?sslmode=require'
venv\Scripts\python.exe scripts\bootstrap_render_corpus.py --country VN
Remove-Item Env:DATABASE_URL
```

Thử trước mà không ghi database:

```powershell
venv\Scripts\python.exe scripts\bootstrap_render_corpus.py --country VN --dry-run
```

`/.github/workflows/ci.yml` kiểm tra Django schema, migration drift, intent /
recommendation rules và `run_product_pipeline.py --dry-run`; CI không gọi
YouTube API, không nạp Qwen và không dùng quota.

Tạo `render.yaml` không tự deploy. Sau khi project được push lên GitHub, tạo
Blueprint trong Render, review plan/hạ tầng rồi mới apply. Tham khảo tài liệu
chính thức: [Django trên Render](https://render.com/docs/deploy-django) và
[Render Blueprints](https://render.com/docs/blueprint-spec).

### Tên module khuyến nghị

| Module | Chức năng |
|---|---|
| `channel_discovery.py` | Discovery channel theo keyword, độc lập và có ý thức quota. |
| `video_short_ingestion.py` | Lấy metadata Video/Short từ kênh đã lưu; không discovery. |
| `audit_unverified_channels.py` | Audit tách riêng Channel VN chưa từng crawl để phân biệt chưa đến lượt với Channel thực sự không có nội dung. |
| `run_comments_by_channel.py` | Crawl comment của kênh VN, có crawl state và giới hạn quota. |
| `quota_budget.py` | Sổ quota PostgreSQL chia 50/50 metadata/comment; discovery cần budget riêng. |
| `scripts/bootstrap_render_corpus.py` | Upsert corpus theo `snippet.country` từ local Postgres lên database Render, không crawl lại. |
| `scripts/sync_render_channel_thumbnails.py` | Đồng bộ riêng avatar Channel từ local PostgreSQL lên Render, không copy lại toàn bộ corpus. |
| `run_product_pipeline.py` | Entry point chuẩn: metadata → comment → NLP → (AccessTrade catalog khi bật) → intent/RAG/affiliate; không discovery. |
| `insights/services/accesstrade.py` | Client API Publisher AccessTrade `datafeeds` phân trang và `top_products`, Token auth, retry và chuẩn hóa dữ liệu có provenance. |
| `manage.py sync_accesstrade_catalog` | Upsert catalog AccessTrade an toàn; không xóa/disable item vắng mặt hoặc ghi đè catalog thủ công. |
| `db_handler.py` | PostgreSQL connection pool, schema và persist output NLP; hỗ trợ `DATABASE_URL`. |
| `sql/001_operational_schema.sql` | Bootstrap schema cho PostgreSQL local Docker/Render. |
| `channel_country_backfill.py` | Bổ sung `snippet.country`. |
| `backfill_channel_thumbnails.py` | Backfill avatar Channel từ `snippet.thumbnails`, tách quota discovery và không crawl nội dung/comment. |
| `run_test_pipeline.py` | Pipeline NLP chính, lưu run versioned/audit vào PostgreSQL. |
| `insights/services/purchase_intent.py` | Rule giải thích được cho `READY_TO_BUY`/`CONSIDERING`/`RESEARCHING`/`NO_INTENT`. |
| `insights/services/recommendations.py` | Content-based matching có matched terms, không dùng black-box/fake link. |
| `insights/services/content_rag.py` | Xây Content Profile và truy xuất catalog có bằng chứng title/description/category/transcript nếu có. |
| `insights/management/commands/refresh_content_rag.py` | Refresh độc lập Content Profile và RAG retrieval cho một NLP run đã hoàn tất. |
| `insights/access.py` | Chính sách role cho dashboard: superuser, Dashboard Viewer và Dashboard Analyst. |
| `insights/management/commands/bootstrap_dashboard_roles.py` | Tạo group dashboard có thể chạy lặp lại an toàn. |
| `insights/management/commands/provision_dashboard_user.py` | Tạo/cập nhật user bằng password chỉ có trong biến môi trường của phiên chạy. |
| `insights/` | Django models, admin, dashboard, API summary và management commands. |
| `docker-compose.yml` | Local Django + PostgreSQL; profile `orchestration` bổ sung Airflow. |
| `airflow/dags/social_affiliate_product_pipeline.py` | DAG chính không discovery kênh. |
| `airflow/dags/channel_discovery_manual.py` | DAG discovery manual, tách quota khỏi product pipeline. |
| `airflow/dags/alerting.py` | Callback email khi Airflow task thất bại sau retry. |
| `render.yaml` | Blueprint Render free cho Django dashboard và PostgreSQL. |
| `scripts/audit_project_dependencies.py` | Audit static tham chiếu, không xóa file; dùng trước cleanup. |
| `train_phobert_sentiment.py` | Fine-tune và đánh giá PhoBERT. |
| `train_qwen_lora_sentiment.py` | Fine-tune Qwen bằng PEFT/LoRA. |
| `evaluate_qwen4b.py` | Đánh giá độc lập Qwen3-4B bằng test split có ground truth chỉ ở bước tính metric. |
| `build_youtube_sentiment_dataset.py` | Legacy: tạo 10.000 pseudo-label để tham chiếu; không dùng trong luồng train hiện tại. |
| `build_youtube_seed_120.py` | Trích 120 candidate cân bằng POS/NEG/NEU từ pseudo-label cũ để người dùng xác nhận nhãn thủ công. |
| `weak_label_policy.py` | Chính sách strict, có version và lý do, quyết định một output row có đủ điều kiện làm weak-label candidate hay không. |
| `build_weak_label_batches.py` | Tạo batch weak-label cân bằng 120 và batch audit rule sarcasm/mixed 240; không tự train. |
| `build_codex_controlled_context_seed.py` | Tạo ví dụ kiểm soát sarcasm/mixed do Codex soạn; luôn mang provenance riêng, không giả là comment YouTube hay nhãn người. |
| `build_codex_context_dataset.py` | Ghép comment YouTube do Codex đọc trực tiếp với seed kiểm soát, gán split truy vết được và xuất dataset context train-ready. |
| `gpt56_context_dataset.py` | Tùy chọn mở rộng: chọn comment thật, tạo/submit/collect OpenAI Batch API và xuất một dataset context experiment riêng. |
| `train_context_detector.py` | Fine-tune PhoBERT đa nhãn riêng cho sarcasm và mixed sentiment từ dataset context có provenance. |
| `project_owner_context_approval.json` | Manifest ghi nhận chủ đồ án đã duyệt toàn bộ dataset context; không xóa nguồn gốc nhãn Codex. |
| `evaluate_context_comparison.py` | So sánh detector context với rule baseline/candidate trên cùng split giữ lại; tách metric comment YouTube thật và seed kiểm soát. |
| `review_seed_120_qwen4b.py` | Chạy Qwen3-4B QLoRA review riêng cho 120 candidate và giữ kết quả độc lập với nhãn người gán. |
| `build_youtube_e2e_holdout.py` | Tạo holdout YouTube 300 câu blind, cân bằng nhãn để gán nhãn người và đánh giá end-to-end. |
| `evaluate_youtube_e2e.py` | Đối chiếu dự đoán PhoBERT/Qwen/cascade với nhãn người, xuất accuracy, Macro-F1 và confusion matrix. |
| `build_progress_deck.mjs` | Dựng slide báo cáo tiến độ với chart, confusion matrix và sơ đồ editable. |

Các module tên cũ bên dưới vẫn tồn tại để tương thích với code/import cũ.

| File | Chức năng |
|---|---|
| `api_youtube.py` | Khởi tạo YouTube client, đọc API keys, gọi API có giới hạn tốc độ, tìm channel/video và đọc metadata. |
| `db_handler.py` | Quản lý connection pool PostgreSQL, tạo/cập nhật bảng, lưu channel/video/Short/comment và trạng thái crawl. |
| `discover_channels.py` | Tìm channel theo từ khóa và lưu channel mới vào database. |
| `main.py` | Lấy metadata video và Shorts từ các channel đã có trong database. |
| `master_run.py` | Legacy metadata runner; không chain discovery. |
| `backfill_channel_country.py` | Bổ sung `snippet.country` cho các channel hiện có. |
| `comments_ingestion.py` | Logic gọi `commentThreads.list`, phân trang và chuẩn hóa comment. |
| `run_comments_by_channel.py` | Chỉ crawl comment của channel `country = VN`, gồm cả video và Shorts; có worker, giới hạn quota và crawl state. |
| `sarcasm.py` | PhoBERT inference và các luật hỗ trợ sarcasm, mixed sentiment, aspect. |
| `test_qwen_api.py` | Bộ lọc tiếng Việt, prompt/parse/validate JSON và gọi Qwen4B qua Ollama. |
| `qwen17_context_rules.py` | Rule chuyên sâu, độc lập với model, nhận diện cấu trúc sarcasm/mixed và quyết định chuyển Qwen1.7B/Qwen4B. |
| `qwen_lora_inference.py` | Nạp Qwen3-1.7B + LoRA và chỉ sinh nhãn POS/NEG/NEU theo prompt đã fine-tune; gọi rule ngữ cảnh để quyết định Qwen4B review. |
| `weak_label_policy.py` | Xác nhận tự động có điều kiện bằng đồng thuận model/rule; không thay thế nhãn người. |
| `build_weak_label_batches.py` | Chọn dataset weak-label và context audit từ `sentiment_results.csv` theo policy đã ghi. |
| `evaluate_qwen4b.py` | Đánh giá độc lập Qwen3-4B trên test split UIT-VSFC bằng nhãn ground truth chỉ ở bước tính metric. |
| `run_test_pipeline.py` | Entry point NLP chính: lọc ngôn ngữ → PhoBERT → Qwen LoRA → Qwen4B review → ghi output và report tốc độ. |
| `run_full_pipeline_task.ps1` | Launcher bền vững cho full pipeline qua Task Scheduler, lưu status/log để theo dõi batch dài. |
| `monitor_pipeline.py` | CLI chỉ đọc để theo dõi stage, tiến độ, throughput live, ETA và nhiệt độ/VRAM GPU của full pipeline. |
| `watch_pipeline_and_shutdown.ps1` | Watcher một lần: chỉ tắt Windows sau khi full pipeline hoàn tất thành công; không tắt khi pipeline lỗi. |
| `train_phobert.py` | Fine-tune và đánh giá PhoBERT trên UIT-VSFC. |
| `train_qwen_lora.py` | Fine-tune Qwen bằng PEFT/LoRA và xuất report. |
| `sql/create_youtube_comments.sql` | DDL/index cho bảng comment; `db_handler.py` cũng có cơ chế tạo bảng khi mở kết nối. |
| `tests/test_pipeline_logic.py` | Kiểm thử logic pipeline, không phải kiểm thử chất lượng nhãn toàn bộ dataset. |

### Lệnh chạy nhanh theo mục tiêu

```powershell
# Discovery chỉ khi muốn tiêu quota để mở rộng tập kênh
python channel_discovery.py

# Luồng sản phẩm đầy đủ, không discovery
python run_product_pipeline.py

# Hoặc từng stage data ingestion
python video_short_ingestion.py
python channel_country_backfill.py
python run_comments_by_channel.py

# Chạy NLP trên dữ liệu đã có
python run_test_pipeline.py
python manage.py process_purchase_intent

# Trích 200 bình luận raw mới để gán nhãn độc lập (150 random + 50 challenge).
# Không chạy model, không ghi DB và không dùng file này để train/tune.
python build_raw_comment_evaluation_sample.py --since 2026-11-30T05:00:00+07:00

# Huấn luyện/đánh giá model
python train_phobert_sentiment.py
python train_qwen_lora_sentiment.py
python evaluate_qwen4b.py --max-test 10
```

`evaluate_qwen4b.py` hiện mới có smoke test/khung đánh giá độc lập. Đánh giá chính thức toàn bộ test split cần chạy đủ dữ liệu; lần đo hiện tại ước tính khoảng 36–45 giờ tùy tốc độ Ollama, GPU và cấu hình worker.

## 6. Các bảng PostgreSQL chính

- `youtube_channels`: channel ID, tên channel, metadata và `country`.
- `videos`: metadata video dài.
- `youtube_shorts`: metadata Shorts.
- `youtube_comments`: comment đã thu thập, có `source_type` là `video` hoặc `short`.
- `youtube_api_quota_usage`: số unit quota đã reserve theo ngày/stage; không chứa API key.
- `youtube_comment_crawl_state`: token/trạng thái đã crawl của từng video hoặc Short.
- `sentiment_analysis_runs`: metadata bất biến của từng batch NLP: `run_id`,
  phiên bản pipeline/rule/model manifest, cấu hình, thời gian và run report.
- `sentiment_comment_results`: kết quả sentiment theo `(run_id, comment_id)`,
  nhãn của các tầng model, rule flag và payload audit đầy đủ.
- `insights_affiliateproduct`: catalog product/affiliate URL do chủ đồ án quản lý hoặc AccessTrade đồng bộ; có merchant, giá và payload nguồn để audit.
- `insights_contentragprofile`: Content Profile versioned của từng Video/Short;
  title, description/category và transcript nếu đã nạp thực tế.
- `insights_contentragrecommendation`: product được RAG truy xuất với score,
  matched terms và field bằng chứng.
- `insights_purchaseintentassessment`: score/nhãn/evidence purchase intent của
  mỗi result NLP.
- `insights_affiliaterecommendation`: gợi ý kết hợp intent + RAG có rank, score
  và rationale truy vết được.

## 7. Xử lý lỗi thường gặp

### Hết quota YouTube

Lỗi có dạng `quotaExceeded`. Sổ quota dừng stage trước ngưỡng cấu hình để
metadata và comments không giành hết quota của nhau. Chờ quota reset hoặc chỉnh
`YOUTUBE_DAILY_QUOTA_UNITS` theo quota thực tế của các project API; không chạy
vòng lặp retry vô hạn. Có thể dùng nhiều API key hợp lệ trong `.env`, nhưng vẫn
phải theo dõi quota từng project.

### Cache model bị hỏng

Nếu gặp `config.json is not a valid JSON file`, xóa đúng thư mục cache model bị lỗi trong thư mục Hugging Face rồi chạy lại. Không xóa thư mục `outputs` nếu chưa sao lưu adapter/kết quả.

### Thiếu VRAM/RAM

- Giảm `batch size` và `max length`.
- Ưu tiên Qwen3-1.7B hoặc 0.6B thay vì 4B khi train.
- Đảm bảo không chạy đồng thời Ollama, model training và các ứng dụng nặng.
- Kiểm tra CUDA bằng:

```powershell
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

## 8. Kiểm thử

```powershell
# Dashboard / intent / recommendation
venv\Scripts\python.exe manage.py check
venv\Scripts\python.exe manage.py makemigrations --check --dry-run
venv\Scripts\python.exe manage.py test insights.tests
venv\Scripts\python.exe -m pytest -q insights\tests\test_purchase_intent.py insights\tests\test_recommendations.py
# Full suite (bao gồm rule/context và contract model không nạp weights)
venv\Scripts\python.exe -m pytest -q

# Kiểm tra Docker, Render YAML và luồng tổng mà không tốn quota/GPU
docker compose config --quiet
venv\Scripts\python.exe run_product_pipeline.py --dry-run

# Audit dependency trước mọi đợt cleanup (chỉ đọc, không xóa)
venv\Scripts\python.exe scripts\audit_project_dependencies.py

# Tạo/kiểm tra schema PostgreSQL mà không chạy inference model
venv\Scripts\python.exe -c "from db_handler import open_db_connection, close_db_connection; open_db_connection(); close_db_connection(); print('PostgreSQL NLP schema ready.')"
```

## 9. Quy tắc cập nhật README

Mỗi thay đổi ảnh hưởng đến đồ án phải cập nhật README trong cùng commit/thay đổi, tối thiểu ở một trong các mục sau:

- Lệnh chạy hoặc thứ tự pipeline.
- Tên module, trách nhiệm module hoặc luồng dữ liệu.
- Biến môi trường, giới hạn crawl hoặc giới hạn model.
- Schema/bảng database.
- Model, adapter, dataset hoặc thư mục output.
- Yêu cầu cài đặt và xử lý lỗi.

Khi thêm module mới, phải thêm module đó vào bảng **Chức năng từng module**. Khi đổi entry point, phải cập nhật **Thứ tự chạy khuyến nghị** và kiểm tra lại toàn bộ lệnh trong README.
