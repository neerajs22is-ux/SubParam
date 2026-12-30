---
license: apache-2.0
language:
  - en
library_name: transformers
pipeline_tag: image-text-to-text
tags:
  - patram
  - visual-document-understanding
  - visual-question-answering
  - indian-documents
  - key-value-extraction
  - multi-turn-chat
  - chain-of-thought-reasoning
  - ocr
  - table-understanding
  - chart-understanding
  - custom_code
extra_gated_heading: "Get access to Patram 1.5"
extra_gated_description: "Free under Apache 2.0. Access is granted straight away."
extra_gated_prompt: "BharatGen receives your Hugging Face username and email address, and your answers below, to understand who uses our models and to contact you about them. We don't sell them. How we handle them: https://bharatgen.com/privacy-policy/#downloads"
extra_gated_fields:
  Full name: text
  Organisation: text
  Country: country
  I am a:
    type: select
    options:
      - Student
      - Researcher
      - Developer
      - Startup
      - Company
      - Government or public sector
      - Not-for-profit
      - Other
  What will you use it for?: text
  Send me email updates about new BharatGen models:
    type: select
    options:
      - "Yes"
      - "No"
extra_gated_button_content: "Get access"
---

<p align="center">
  <img src="https://huggingface.co/bharatgenai/patram-7b-instruct/resolve/main/assets/bharatgen_logo.png" width="300" alt="BharatGen logo"/>
</p>

<hr>

<div align="center" style="line-height: 1;">
  <a href="https://bharatgen.com/blogs/introducing-patram-1-5" target="_blank"><img alt="Tech Blog" src="https://img.shields.io/badge/%F0%9F%93%B0%20Tech%20Blog-Patram%201.5%207B-2d3748?color=2d3748&logoColor=white"/></a>
  <a href="https://playground.bharatgen.com/vision" target="_blank"><img alt="Chat" src="https://img.shields.io/badge/%F0%9F%92%AC%20Chat-Patram%201.5-4f7cf3?color=4f7cf3&logoColor=white"/></a>
  <a href="https://bharatgen.com/models/vision" target="_blank"><img alt="Homepage" src="https://img.shields.io/badge/Homepage-BharatGen-white?logo=googlehome&logoColor=black"/></a>
  <br>
  <a href="https://huggingface.co/bharatgenai" target="_blank"><img alt="Hugging Face" src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-BharatGen-ffc107?color=ffc107&logoColor=white"/></a>
  <a href="https://x.com/BharatGen_Com" target="_blank"><img alt="Twitter Follow" src="https://img.shields.io/badge/Twitter-BharatGen_Com-white?logo=x&logoColor=white"/></a>
  <a href="https://www.linkedin.com/company/bharatgen/" target="_blank"><img alt="LinkedIn" src="https://img.shields.io/badge/LinkedIn-BharatGen-0a66c2?logo=linkedin&logoColor=white"/></a>
  <br>
  <a href="https://www.apache.org/licenses/LICENSE-2.0" target="_blank"><img alt="License" src="https://img.shields.io/badge/License-Apache%202.0-blue.svg"/></a>
</div>

# Patram 1.5

Patram 1.5 7B from BharatGen is a multi-task vision foundation model, built in India. It reads documents as images, including scans, forms, tables, charts and pages with text in more than one language, and works from the page itself rather than from a separate OCR step. It parses pages, answers questions about them, extracts key-value data and transcribes on request, and it can decline to answer when a page does not contain the answer.

## News

- **[2026-11-26]** Released Patram 1.5, with two new capabilities: OCR 3.0 and abstention (see [Capabilities](#capabilities)).

## Index

1. [News](#news)
2. [Capabilities](#capabilities)
3. [Benchmarks](#benchmarks)
4. [Inference](#inference)
   - [Environment](#environment)
   - [Hugging Face](#hugging-face)
   - [vLLM](#vllm)
5. [Citation](#citation)
6. [Contact](#contact)
7. [License](#license)

## Capabilities

Patram 1.5 covers six capabilities, from reading a page to reasoning over it. OCR 3.0 and abstention are new in this release.

| Capability | What it does |
|---|---|
| Doc parsing | Converts a page to plain text, Markdown, HTML or JSON, including handwritten, scene-text and code-mixed text. |
| Element parsing | Parses elements within a page: tables (including nested and complex tables), charts, formulas and diagrams. |
| Ask anything | Answers questions about a document, including multi-image and multi-step questions. |
| Key-value extraction | Extracts fields as JSON, either with a schema you provide or as printed, with normalised units. |
| OCR 3.0 | OCR that the prompt controls: which part of the page (by position or by meaning), which format, which details (text, structure, style, layout, image quality), whose labels, and what to leave out. |
| Abstention | Says "I don’t know", or marks what is unclear, when the document does not contain the answer, the text cannot be read as asked, the question is ambiguous or the evidence conflicts. |

## Benchmarks

Patram 1.5 was evaluated on PatramBench, BharatGen's own benchmark (15 tasks), and on 34 public benchmarks, against 27 other models: 20 vision-language models and 7 OCR and parsing systems. Every score is from our own run with the same settings. The overall score is the mean of the PatramBench and public results, weighted equally. Public benchmarks use English test items only.

<p align="center">
  <img src="assets/benchmarks/overall-ranking.png" width="700" alt="Full ranking of the 21 vision-language models by overall score. Patram 1.5, DeepSeek-V4.1-Flash and Qwen3.5-397B-A17B share first place at 83. Tied models share a place."/>
</p>

*Overall score, 21 vision-language models. Models with the same score share a place.*

<p align="center">
  <img src="assets/benchmarks/score-vs-size.png" width="800" alt="Overall score against model size, 21 vision-language models. Patram 1.5 is 7.8B and scores 83."/>
</p>

*Patram 1.5 sets the Pareto front in accuracy versus model size.*

For every benchmark and the full results, refer to the [blog](https://bharatgen.com/blogs/introducing-patram-1-5).

<details>
<summary><b>Technical details</b></summary>

| Property | Details |
|---|---|
| Vision encoder | [google/siglip2-so400m-patch14-384](https://huggingface.co/google/siglip2-so400m-patch14-384) |
| Language decoder | [allenai/Olmo-3-7B-Instruct](https://huggingface.co/allenai/Olmo-3-7B-Instruct) |
| Parameters | 7.8B |
| Context length | 32,768 tokens |
| Languages | English and code-mixed pages |
| License | Apache 2.0 |

</details>

## Inference

### Environment

```bash
pip install torch==2.10.0 torchvision transformers==4.57.6 accelerate einops pillow huggingface_hub
# the repository is gated: accept the access conditions on the model page, then
export HF_TOKEN=hf_........
```

Tested with torch 2.10.0 and transformers 4.57.6. Models load with `trust_remote_code=True`.

<a id="hugging-face"></a>
<details>
  <summary>Hugging Face</summary>

Load the model with Hugging Face, then run the sample questions with one call to [`run_examples`](./examples/hf_examples.py). The sample files (`examples/assets/` in this repository) are downloaded from the Hub, each question is printed with the model's answer, and the answer to expect is in the comment under each question in [`examples/hf_examples.py`](./examples/hf_examples.py). Use greedy decoding (`do_sample=False`).

```python
import os

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

MODEL_ID = os.environ.get("PATRAM_MODEL", "bharatgenai/Patram1.5-7B")  # a Hub id or a local folder
HF_TOKEN = os.environ.get("HF_TOKEN")  # needed only while the repository is gated
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True, token=HF_TOKEN)
model = AutoModelForImageTextToText.from_pretrained(
    MODEL_ID, trust_remote_code=True, torch_dtype=torch.bfloat16, device_map=DEVICE, token=HF_TOKEN
).eval()

# Run the sample questions (run this from the repository folder)
from examples.hf_examples import run_examples
run_examples(model, processor, MODEL_ID, HF_TOKEN)
```

**Note**: If you're trying this on an Apple Silicon (M1/M2/M3/M4/...) chip, please follow the official documentation by PyTorch and Hugging Face for installing dependencies:

- [PyTorch&#39;s official guide on installation (macOS)](<https://pytorch.org/get-started/locally/#:~:text=torch%20torchvision%20torchaudio-,Installing%20on%20macOS,-PyTorch%20can%20be>)
- [Hugging Face Transformers performance tips](https://huggingface.co/docs/transformers/main/en/perf_train_special)

</details>

<a id="vllm"></a>
<details>
  <summary>vLLM</summary>

**Quick start**:

```bash
export HF_TOKEN=<your token>

# 1. Download (~16 GB, includes the vLLM patch and examples)
hf download bharatgenai/Patram1.5-7B --local-dir ./Patram1.5-7B --token $HF_TOKEN

# 2. Start the server: bash launch_vllm.sh <gpu_id> <port> <model_dir>
bash ./Patram1.5-7B/vllm_patch/launch_vllm.sh 0 8000 ./Patram1.5-7B
docker logs -f patram15-vllm-gpu0-$USER        # wait for "Application startup complete" (~2-3 min)

# 3. Test it
curl http://localhost:8000/v1/models           # should list "patram"
pip install requests
python ./Patram1.5-7B/examples/vllm_examples.py --url http://localhost:8000 --assets ./Patram1.5-7B/examples/assets

# 4. Stop
docker rm -f patram15-vllm-gpu0-$USER
```

If docker's bridge network is broken (`veth... Device does not exist`), put `HOST_NET=1` in front of the `bash` command in step 2.

</details>

Try Patram 1.5 now in the [playground](https://playground.bharatgen.com/vision).

To get API access, join the [API waitlist](https://bharatgen.com/api-waitlist/).

## Citation

```
@misc{bharatgen_patram1_5_2026,
  title        = {Introducing Patram 1.5},
  author       = {{BharatGen Team}},
  year         = {2026},
  howpublished = {\url{https://bharatgen.com/blogs/introducing-patram-1-5}},
  note         = {Accessed: 26/11/2026}
}
```

## Contact

* [Contact Form](https://bharatgen.com/contact)
* Hugging Face Community Tab

## License

* [LICENSE](https://huggingface.co/bharatgenai/Patram1.5-7B/blob/main/LICENSE)
* [NOTICE](https://huggingface.co/bharatgenai/Patram1.5-7B/blob/main/NOTICE)
