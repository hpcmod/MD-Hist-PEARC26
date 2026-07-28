# Local LLM Benchmarking for MD Article Extraction

This subproject adapts the OpenAI-based extraction workflow in
`04_AI_Extraction_OpenAI_Models` to benchmark local open models on different
hardware. The first implementation target is **Ollama/llama.cpp** for both GPU
and CPU-only inference. vLLM and SGLang should be added later as additional
serving backends after the document, prompting, validation, and scoring pipeline
is stable.

## Goal

Benchmark how well local LLMs extract molecular dynamics simulation metadata
from scientific articles, compared with manually extracted reference data.

The benchmark should measure both:

* **Accuracy**: agreement with manually curated extraction results.
* **Performance**: wall time, token throughput, model load time, memory use, and
  hardware utilization.

Initial hardware targets:

* High-end desktop GPU mode:
  * NVIDIA GeForce RTX 5090, 32 GB VRAM.
  * AMD Ryzen 9 9950X3D 16-Core Processor.
  * 128 GB system RAM.
* High-end desktop CPU-only mode:
  * Same Ryzen system, GPU unused.
* Arm server CPU mode:
  * Ampere One M system.
  * 192 cores.
  * Approximately 700 GB system RAM.

## Initial Scope

Start with a text-first benchmark using Ollama/llama.cpp:

1. Convert PDFs into reproducible text artifacts.
2. Feed the same article text, extraction prompt, and JSON schema target to each
   model/backend/hardware combination.
3. Validate model output against `schema_v2.json` from the OpenAI workflow.
4. Compare validated outputs with manually extracted gold data.
5. Report speed and accuracy.

Multimodal extraction from page images should be treated as a later benchmark
track. The first pass should avoid mixing text-only and vision-capable models in
the same comparison.

## Relationship to the OpenAI Workflow

The local benchmark should reuse as much of the existing OpenAI pipeline as
possible:

* Source schema:
  `04_AI_Extraction_OpenAI_Models/schema_v2.json`
* Source prompt:
  `04_AI_Extraction_OpenAI_Models/prompts_v2.md`
* Reference extractor behavior:
  `04_AI_Extraction_OpenAI_Models/md_spec_extractor_v2.py`

The main difference is that local models should receive pre-extracted article
text instead of uploaded PDF files.

## Proposed Directory Layout

```text
05_AI_Extraction_LocalModels/
  README.md
  configs/
    test_articles.json
    models.yaml
    hardware.yaml
    benchmark_sets.yaml
  preprocessing/
    pdf_to_article_preps.py
  extractors/
    ollama_extractor.py
    llama_cpp_extractor.py
  evaluation/
    score_against_gold.py
    score_extractions.py
    validate_schema.py
    metrics.py
  gold/
    manual_extractions.jsonl
  runs/
    ...
data/
  article_preps/
    a1/
      text.txt
      page001.jpeg
      page002.jpeg
      metadata.json
```

## Pipeline

### 1. PDF Preprocessing

Convert each PDF into a stable article package before model inference.

Recommended first tool: **PyMuPDF**.

For each input PDF, generate:

```text
data/article_preps/a<article_id>/
  text.txt
  metadata.json
  page001.jpeg
  page002.jpeg
  ...
```

Initial required fields in `metadata.json`:

* article id
* PDF path
* number of pages
* text extraction method
* text character count
* image render DPI
* image quality
* source PDF SHA-256 hash
* preprocessing wall time

Generate article prep folders with:

```bash
uv pip install -r 05_AI_Extraction_LocalModels/requirements.txt
python 05_AI_Extraction_LocalModels/preprocessing/pdf_to_article_preps.py --article-ids 1 2 10
```

Generate article prep folders for the shared accuracy-test set with:

```bash
python 05_AI_Extraction_LocalModels/preprocessing/pdf_to_article_preps.py --test-articles
```

Generate all available PDF preps with:

```bash
python 05_AI_Extraction_LocalModels/preprocessing/pdf_to_article_preps.py
```

Regenerate existing prep folders with:

```bash
python 05_AI_Extraction_LocalModels/preprocessing/pdf_to_article_preps.py --overwrite
```

Later extensions can add Docling, OCR, table extraction, figure extraction, and
caption linking.

The shared accuracy-test article IDs are stored in:

```text
05_AI_Extraction_LocalModels/configs/test_articles.json
```

This config was derived from the `a<article_id>_fixed.json` files in:

```text
data/extracted_info_openai_models/test/gpt-5_4__reasoning-medium/
```

### 2. Prompt Construction

Build a local prompt from:

1. The extraction instructions from `prompts_v2.md`.
2. The article text from `article.txt`.
3. A strict instruction to return only JSON matching the schema.

Because local models may not follow structured-output instructions perfectly,
the local extractor should always store:

* raw model output
* parsed JSON, if parsing succeeds
* validation errors, if schema validation fails
* repaired JSON, if a repair pass is used

### 3. Local Inference Backends

#### Ollama

Use Ollama first for quick model iteration and operational simplicity.

Benchmark dimensions:

* model name
* quantization, if visible from model metadata
* context length
* temperature
* seed, if supported
* CPU vs GPU execution mode
* prompt tokens
* output tokens
* total wall time

Ollama is useful for the first working harness, but it may hide some low-level
llama.cpp settings. Keep that in mind when interpreting performance results.

Run text-only extraction for one article with the local `gemma4:12b` model:

```bash
05_AI_Extraction_LocalModels/.venv/bin/python \
  05_AI_Extraction_LocalModels/extractors/ollama_extractor.py \
  --model gemma4:12b \
  --article-ids 1 \
  --mode text \
  --num-predict 20000
```

Run text-only extraction for the shared accuracy-test set:

```bash
05_AI_Extraction_LocalModels/.venv/bin/python \
  05_AI_Extraction_LocalModels/extractors/ollama_extractor.py \
  --model gemma4:12b \
  --test-articles \
  --mode text \
  --num-predict 20000
```

Run an initial text+images smoke test:

```bash
05_AI_Extraction_LocalModels/.venv/bin/python \
  05_AI_Extraction_LocalModels/extractors/ollama_extractor.py \
  --model gemma4:12b \
  --article-ids 19 \
  --mode text-images \
  --max-images 2 \
  --num-predict 12000
```

Run artifacts are written under:

```text
05_AI_Extraction_LocalModels/runs/ollama_<model>_<mode>_<timestamp>/
```

Each article directory stores the raw Ollama response, raw generated text,
parsed JSON when parsing succeeds, schema-validation errors, and per-article
metrics in `metrics.jsonl`.

#### llama.cpp

Use llama.cpp for controlled CPU/GPU benchmarking.

Benchmark dimensions:

* GGUF model file
* quantization
* context length
* number of CPU threads
* GPU layers
* batch size / prompt processing batch size
* memory-mapped loading settings
* flash attention setting, where available
* CPU-only vs CUDA GPU mode

For CPU-only runs, force zero GPU layers.

For RTX 5090 GPU runs, use CUDA-enabled llama.cpp and vary GPU layer placement
where useful.

For Ampere One M runs, use an Arm-native llama.cpp build and benchmark thread
counts rather than assuming all 192 cores will be optimal for every model.

### 4. Schema Validation and Repair

Validate every model response against:

```text
04_AI_Extraction_OpenAI_Models/schema_v2.json
```

Record:

* valid JSON on first pass: yes/no
* schema-valid on first pass: yes/no
* number and type of schema validation errors
* whether a repair prompt was attempted
* schema-valid after repair: yes/no

The benchmark should report first-pass quality separately from repaired quality.
This distinction matters because repair improves usability but adds latency.

### 5. Accuracy Scoring

Compare model outputs to manually extracted gold records.

Suggested scoring:

* Exact match for categorical fields:
  * `screening.article_type`
  * `screening.md_simulation_types`
  * `summary_metrics.md_focus`
  * `summary_metrics.area`
  * `summary_metrics.production_ensemble`
* Set precision/recall/F1 for list fields:
  * `md_software`
  * `force_field`
  * `funding_award_ids`
  * `hpc_center`
* Numeric scoring with tolerance:
  * `typical_run_simulation_length_ns`
  * `max_simulation_length_ns`
  * `total_simulation_length_ns`
  * `typical_atoms_count`
  * `max_atoms_count`
* Screening task scores:
  * eligible/not eligible
  * has relevant atomistic MD
  * original research vs review/book

For atom counts and simulation lengths, report both strict and tolerant scores.
Tolerant scoring should include relative error bands, for example within 5%,
10%, and 25%.

### 6. Evaluation Without Rerunning the LLM

Evaluation is a separate step from extraction. Existing run artifacts can be
rescored at any time without calling Ollama or rerunning the model.

Manual reference values are stored in:

```text
data/expert_reviews/md_hist_manual_extraction_30.csv
```

Score an existing local Ollama run:

```bash
05_AI_Extraction_LocalModels/.venv/bin/python \
  05_AI_Extraction_LocalModels/evaluation/score_extractions.py \
  --run-dir 05_AI_Extraction_LocalModels/runs/<run_id> \
  --no-rerun
```

Score an OpenAI-style prediction directory containing `a<article_id>_fixed.json`
files. If a fixed file is absent, the scorer can also read `a<article_id>_raw.json`
and use its `result` field:

```bash
05_AI_Extraction_LocalModels/.venv/bin/python \
  05_AI_Extraction_LocalModels/evaluation/score_extractions.py \
  --openai-results-dir data/extracted_info_openai_models/test/gpt-5_4__reasoning-medium \
  --output-dir 05_AI_Extraction_LocalModels/runs/openai_gpt-5_4_reasoning-medium_eval \
  --no-rerun
```

By default, only articles with existing prediction JSON are scored. Use
`--include-missing` to include all manual-review rows and count missing
predictions as failures.

The evaluator writes:

```text
evaluation/scores.csv
evaluation/summary.json
```

The total accuracy score is the average of these criteria after hierarchical
masking. Masked criteria are written as `NA`/blank in `scores.csv` and are not
included in the article-level or aggregate averages.

* relevant all-atomic/United-Atom molecular mechanics method and original
  research article type identified correctly
* atom count inferability identified correctly
* simulation length inferability identified correctly
* total independent runs within 20%
* typical run simulation length within 20%
* max simulation length within 20%
* total simulation length within 20%
* typical atoms count within 20%
* max atoms count within 20%
* typical atoms count within 50%
* max atoms count within 50%

Hierarchy rules:

* If the relevance/original-research criterion is incorrect, criteria 2-11 are
  set to `NA`.
* If atom-count inferability is incorrect, atom-count numeric criteria 8-11 are
  set to `NA`.
* If simulation-length inferability is incorrect, simulation-length numeric
  criteria 5-7 are set to `NA`.

Raw unmasked criterion values are retained in `scores.csv` with `raw_` prefixes.

### 7. Performance Metrics

Record at minimum:

* preprocessing wall time
* model load time
* prompt construction time
* inference wall time
* total article wall time
* input tokens
* output tokens
* prompt processing tokens/sec
* generation tokens/sec
* peak system RAM
* peak GPU VRAM, when applicable
* CPU utilization
* GPU utilization, when applicable
* GPU power draw, when available

Long scientific articles may be dominated by prompt processing rather than JSON
generation, so prompt and generation throughput should be reported separately
whenever the backend exposes enough information.

## Benchmark Matrix

Initial model families to consider:

* Llama instruct models
* Qwen instruct models
* Mistral / Mixtral instruct models
* Gemma instruct models

Initial size tiers:

* small: 7B-9B
* medium: 14B-32B
* large: 70B-class quantized models, where hardware permits

Initial execution modes:

```text
desktop_ollama_gpu
desktop_llama_cpp_gpu
desktop_llama_cpp_cpu
ampere_llama_cpp_cpu
```

Keep the first benchmark set small:

* 5-10 articles for smoke testing
* 25-50 articles for initial model ranking
* larger corpus only after the harness is stable

## Run Artifacts

Each extraction run should produce a self-contained result directory:

```text
runs/<run_id>/
  run_config.json
  hardware_snapshot.json
  results.jsonl
  metrics.jsonl
  validation_errors.jsonl
  scores.json
  logs/
```

Each row in `results.jsonl` should include:

* article id
* model
* backend
* hardware profile
* prompt hash
* schema hash
* raw output path
* parsed output path
* validation status
* timing metrics
* scoring summary, if gold data is available

## Accuracy Analysis



## Implementation Milestones

1. Create the article package preprocessor using PyMuPDF.
2. Create a small gold-data format for manually extracted references.
3. Implement an Ollama extractor that accepts `article.txt` and returns raw JSON.
4. Add JSON parsing and `schema_v2.json` validation.
5. Implement a simple field-level scorer against gold data.
6. Add llama.cpp direct runner for controlled CPU/GPU tests.
7. Add hardware snapshots and resource monitoring.
8. Run a smoke benchmark on 5-10 articles.
9. Expand to a 25-50 article benchmark set.
10. Add vLLM and SGLang backends after the Ollama/llama.cpp path is stable.

## Later Extensions

* Add Docling-based PDF conversion for better layout/table handling.
* Add OCR fallback for scanned PDFs.
* Add multimodal benchmark track using rendered page images.
* Add vLLM for high-throughput GPU serving.
* Add SGLang for structured-output and high-performance serving experiments.
* Add repeated runs for variance estimates.
* Add cost-equivalent comparisons, such as articles/hour/watt.
