# Cascade failure-mode audit — 2026-12-01

## Scope

Audit of `outputs/sentiment_run_report.json` and `outputs/sentiment_results.csv` for run `render-vn-20261130T231222`.

## Observed evidence

- 42,752 Vietnamese comments were processed and persisted.
- Final labels: NEG 17,105 (40.0%), NEU 9,897 (23.2%), POS 15,750 (36.8%).
- PhoBERT produced NEG for 15,375 final-NEG rows; 12,027 of those stayed at the PhoBERT stage.
- Qwen3-4B reviewed 15,873 candidates and succeeded on 15,872. Its review source contributed 5,077 final-NEG rows.
- 3,564 rows received the deterministic NEU information-request override.
- The CSV contains cases where Qwen4B emitted NEG while the rule audit identified an information request; the final rule can correct eligible rows after inference, but the model output remains visible in provenance.

## Failure modes

1. **Question ellipsis** — Vietnamese comments frequently omit `?` and end with `à bạn`, `hay sao ạ`, `đúng không`, `nhỉ`, or `hả`. The previous patterns missed these forms, so NEG from PhoBERT/Qwen was not protected.
2. **Broad lexical cue** — `nóng` was treated as a negative cue even when it described weather or ambient conditions. It is now restricted to concrete adverse expressions such as `nóng máy`, `nóng ran`, and `nóng bất thường`.
3. **Model review bias** — Qwen4B can preserve a negative upstream result for factual/tutorial comments. The contextual prompt now gives a hard NEU instruction when `information_request=TRUE` and no explicit affect is present.
4. **Pending is not negative** — empty result rows are rendered as `Đang phân tích`; they must not be included in sentiment distributions as NEG.
5. **Provenance versus final label** — `qwen4b_label` records the model response, while `final_sentiment` may be corrected by the post-inference rule. These fields must be read separately during evaluation.

## Changes applied

- Expanded information-question detection for conversational Vietnamese endings and explicit “cho mình hỏi/mình hỏi/xin hỏi” forms.
- Narrowed the generic `nóng` negative cue to context-specific adverse phrases.
- Strengthened the Qwen4B contextual prompt with an explicit NEU priority for information requests without affect.
- Added regression tests for the three observed false-negative examples and the weather-use of `nóng`.

## Re-run requirement

The persisted production run is not silently rewritten. Run the cascade again with the updated rule/prompt fingerprint, then compare the old and new reports by `run_id`, label counts, information-request overrides, and a sampled audit of comments that changed label.
