# Colab bundle — cascade sentiment comparison

## Files in this bundle

- `evaluate_cascade_variants.py`: evaluates PhoBERT-only, PhoBERT → Qwen3-1.7B + LoRA, and PhoBERT → Qwen3-4B + QLoRA.
- `sentiment_review_rules.py`, `qwen17_context_rules.py`: the shared router/rule logic.
- `qwen_lora_inference.py`, `qwen4b_qlora_inference.py`: inference wrappers.
- `sarcasm.py`: PhoBERT first-stage inference.
- `language_identification.py`: language gate used by the first stage.
- `evaluation_raw_500_annotation.csv`: 500 raw comments. Fill `sentiment_gold` with independent labels `POS`, `NEU`, or `NEG` before running.
- `evaluation_raw_500_metadata.json`: records that `ai_provisional_label` is for review only and is not ground truth.
- `annotate_raw_comments.py`: GUI annotator with arrows, progress counters, three sentiment labels, two context flags, and Vietnamese TRUE/FALSE.
- `requirements-colab.txt`: only the runtime dependencies needed by this evaluator.

## Required model artifacts

Upload or copy these separately into the project root on Colab:

```text
outputs/phobert_uit_vsfc_finetuned/
outputs/qwen3-1.7b_lora_sentiment/
outputs/qwen3-4b_uit_qlora/
```

The base Qwen models are downloaded from Hugging Face by the wrappers. The adapters and PhoBERT directory must be the exact artifacts used for the experiment.

## Run

```python
!pip install -q -r requirements-colab.txt
!python evaluate_cascade_variants.py \
  --dataset evaluation_raw_500_annotation.csv \
  --output-dir cascade_variant_evaluation
```

The output contains `cascade_variant_report.json`, prediction CSV, and one confusion-matrix CSV per model. Do not use `final_sentiment` from production as `sentiment_gold`.

## Label quickly on Windows

```powershell
python annotate_raw_comments.py --input evaluation_raw_500_utf8.csv
```

Use the radio buttons or Left/Right arrows. The export dialog writes UTF-8 with BOM so Vietnamese text opens correctly in Excel. The AI suggestion is displayed for reference but is never copied into gold fields automatically.
