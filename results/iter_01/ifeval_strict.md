# iter_01 — Deterministic IFEval Strict Grading (bf16 A100 Outputs)

- **Prompts graded:** `300` | **Total constraints:** `452` | **Unimplemented:** `0`
- **`prompt_level_strict`:** **`33.67%`** (`101/300`, 95% CI `[28.56, 39.19]`) *(HF card ref: `34.05%`)*
- **`inst_level_strict`:** **`46.90%`** (`212/452`, 95% CI `[42.35, 51.51]`)

## Per-Constraint Breakdown

| Constraint Type | Passed | Total | Pass% |
|---|---:|---:|---:|
| `change_case:capital_word_frequency` | 10 | 14 | 71.4% |
| `change_case:english_capital` | 5 | 17 | 29.4% |
| `change_case:english_lowercase` | 10 | 19 | 52.6% |
| `combination:repeat_prompt` | 0 | 19 | 0.0% |
| `combination:two_responses` | 7 | 19 | 36.8% |
| `detectable_content:number_placeholders` | 5 | 14 | 35.7% |
| `detectable_content:postscript` | 12 | 13 | 92.3% |
| `detectable_format:constrained_response` | 0 | 5 | 0.0% |
| `detectable_format:json_format` | 2 | 8 | 25.0% |
| `detectable_format:multiple_sections` | 4 | 7 | 57.1% |
| `detectable_format:number_bullet_lists` | 10 | 13 | 76.9% |
| `detectable_format:number_highlighted_sections` | 20 | 32 | 62.5% |
| `detectable_format:title` | 16 | 21 | 76.2% |
| `keywords:existence` | 19 | 26 | 73.1% |
| `keywords:forbidden_words` | 12 | 26 | 46.2% |
| `keywords:frequency` | 14 | 22 | 63.6% |
| `keywords:letter_frequency` | 10 | 16 | 62.5% |
| `language:response_language` | 6 | 16 | 37.5% |
| `length_constraints:nth_paragraph_first_word` | 0 | 5 | 0.0% |
| `length_constraints:number_paragraphs` | 6 | 18 | 33.3% |
| `length_constraints:number_sentences` | 13 | 29 | 44.8% |
| `length_constraints:number_words` | 10 | 25 | 40.0% |
| `punctuation:no_comma` | 16 | 33 | 48.5% |
| `startend:end_checker` | 4 | 11 | 36.4% |
| `startend:quotation` | 1 | 24 | 4.2% |
