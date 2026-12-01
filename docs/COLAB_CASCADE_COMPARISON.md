# So sánh hai cascade sentiment trên Google Colab

Mục tiêu là đo công bằng hai lựa chọn trên **cùng một test split chưa dùng để
train**:

1. PhoBERT fine-tuned → Qwen3-1.7B + LoRA fine-tuned.
2. PhoBERT fine-tuned → Qwen3-4B + QLoRA fine-tuned.

`evaluate_cascade_variants.py` giữ nguyên router/rule `baseline` và dùng cùng
prompt label-only cho cả hai Qwen. Khi router không đánh dấu câu khó, cả hai
cascade giữ nhãn PhoBERT; khi router đánh dấu, mỗi Qwen chạy độc lập trên
chính câu đó. Qwen3-1.7B không gửi nhãn sang Qwen3-4B trong phép đo này.

Đối với mục tiêu của đồ án, dùng **raw YouTube comments** và cột
`sentiment_gold` do người gán nhãn. Không dùng `final_sentiment` của pipeline
làm ground truth.

## Chuẩn bị Colab

Chọn **Runtime → Change runtime type → T4 GPU** (hoặc mạnh hơn), sau đó:

```python
from google.colab import drive
drive.mount('/content/drive')

!git clone https://github.com/Dreamiz/automated-social-affiliate-pipeline.git
%cd /content/automated-social-affiliate-pipeline
!pip install -q -r requirements.txt
!mkdir -p data/uit_vsfc outputs
!cp /content/drive/MyDrive/AutomatedPipelineSystem/data/uit_vsfc/UIT-VSFC_*.csv data/uit_vsfc/
```

Copy ba artifact đã fine-tune từ Drive về đúng đường dẫn project. Không dùng
`UIT-VSFC_test.csv` để fine-tune lại trước phép đo này.

```python
!mkdir -p outputs/qwen3-1.7b_lora_sentiment outputs/qwen3-4b_uit_qlora outputs/phobert_uit_vsfc_finetuned
!cp -r /content/drive/MyDrive/AutomatedPipelineSystem/outputs/qwen3-1.7b_lora_sentiment/. outputs/qwen3-1.7b_lora_sentiment/
!cp -r /content/drive/MyDrive/AutomatedPipelineSystem/outputs/qwen3-4b_uit_qlora/. outputs/qwen3-4b_uit_qlora/
!cp -r /content/drive/MyDrive/AutomatedPipelineSystem/outputs/phobert_uit_vsfc_finetuned/. outputs/phobert_uit_vsfc_finetuned/
```

## Gán nhãn raw comments trước khi đo

File đã tạo trước đó là:

```text
outputs/evaluation/evaluation_raw_200_annotation.csv
```

Điền `sentiment_gold` cho từng dòng bằng đúng một trong `POS`, `NEU`, `NEG`.
Không xem hoặc copy nhãn dự đoán của model vào cột này.

## Chạy và đọc kết quả

Chạy smoke test trước:

```python
!python evaluate_cascade_variants.py --dataset outputs/evaluation/evaluation_raw_200_annotation.csv --max-test 10
```

Sau đó chạy đầy đủ 3.166 dòng test và lưu lại vào Drive:

```python
!python evaluate_cascade_variants.py --dataset outputs/evaluation/evaluation_raw_200_annotation.csv
!cp -r outputs/cascade_variant_evaluation /content/drive/MyDrive/AutomatedPipelineSystem/outputs/
```

`cascade_variant_report.json` gồm baseline PhoBERT và hai cascade trên raw
YouTube comments, mỗi cái có
**accuracy**, **macro-F1** và confusion matrix. Ưu tiên Macro-F1 khi POS/NEG/NEU
không cân bằng. Chỉ giữ Qwen3-4B khi cải thiện đủ rõ trên cả Macro-F1 hoặc lớp
khó trong confusion matrix, đồng thời chi phí/thời gian inference chấp nhận được.

Không dùng raw YouTube chưa có `human_sentiment` làm ground truth. Với YouTube,
dùng holdout có nhãn người và `evaluate_youtube_e2e.py`.
