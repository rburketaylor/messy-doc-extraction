# Messy Document Extraction

**Dirty-to-clean invoice extraction pipeline (code complete; live run not yet performed):** synthetic data generation → teacher labeling → QLoRA VLM fine-tuning → field-level gold evaluation.

This repo implements the full applied fine-tuning loop on a realistic document-AI problem:

1. Generate self-consistent synthetic invoices with Faker across four markdown template families.
2. Apply label-preserving corruptions (date/amount reformatting, boilerplate, reordering) and verify
   with an invariant test that value tokens survive.
3. Label dirty invoices to clean JSON with a strong teacher model (DeepSeek V4 Flash), including
   retry/repair/quarantine handling.
4. Re-validate, deterministically split, and build strict-JSON SFT records.
5. Fine-tune a small open vision-language model (`LiquidAI/LFM2.5-VL-1.6B-Extract`) with 4-bit NF4
   QLoRA (TRL SFTTrainer + PEFT).
6. Evaluate base vs. fine-tuned models with a three-layer gate: parse → schema → canonicalized-leaf
   micro-F1, Hungarian line-item matching, and paired bootstrap confidence intervals.

## What This Demonstrates

- **Applied ML engineering:** synthetic data design, teacher/student distillation, QLoRA training,
  and evaluation harnesses — not just notebook fine-tuning.
- **Evaluation discipline:** field-level micro-F1, line-item matching, and paired bootstrap CI rather
  than a single aggregate score.
- **Reproducible workflow:** one console command (`doc-extract`) and Make targets for every stage,
  plus fast local checks that need no API key or GPU (`make check`, `make doctor`).

> **Status:** the pipeline code, tests, and evaluation harness are complete. The live
> teacher-labeling run against the DeepSeek API and the CUDA GPU training/evaluation run have not
> yet been performed, so no run metrics or artifacts are committed. When those runs are executed,
> results will be written to `artifacts/metrics.json` and `artifacts/comparison_metrics.json`.
>
> **Scope:** built as a learning project to practice the fine-tuning loop. Training in this phase
> is text-only; the `-VL` image/vision path is unused (see `src/doc_extract/train.py`).

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e '.[dev]'
```

Set `DEEPSEEK_API_KEY` only when running the teacher-labeling stage. The CLI automatically loads
a repo-root `.env` file if present:

```bash
printf "DEEPSEEK_API_KEY=sk-...\n" > .env   # never commit it
```

Shell environment values take precedence over `.env` values.

Training/evaluation requires a CUDA GPU with >=16GB VRAM (developed on a 24GB RTX 3090).

## Run

Fast local checks, no API key or GPU:

```bash
make check
make doctor
```

No-API sample data for inspecting generation/corruption output and manifests:

```bash
make sample-data SAMPLE_DOCS=20
ls data/sample
```

Full API/GPU learning loop:

```bash
make data      # generate -> corrupt -> teacher-label (needs DEEPSEEK_API_KEY)
make prepare   # deterministic train/test split -> data/sft
make train     # QLoRA SFT -> artifacts/checkpoints/{adapter,merged}
make evaluate  # base vs fine-tuned -> artifacts/metrics.json
make all       # the whole loop
make baseline  # evaluate the base model only on the gold test split (no training, no API key)
```

Active-learning LiquidAI base-vs-extract study:

```bash
make active-data                         # generate/corrupt/split; no DeepSeek calls
make active-label MAX_TEACHER_LABELS=100 # mine hard cases, teacher-label only those, build SFT
make train-general                       # fine-tune LiquidAI/LFM2.5-VL-1.6B
make train-extract                       # fine-tune LiquidAI/LFM2.5-VL-1.6B-Extract
make compare                             # writes artifacts/comparison_metrics.json
make active-demo                         # full active workflow with N_DOCS=500 by default
```

The same stages are available through one console command:

```bash
doc-extract generate --n-docs 20 --out data/sample/clean.jsonl
doc-extract corrupt --in data/sample/clean.jsonl --out data/sample/dirty.jsonl
doc-extract label --in data/dirty.jsonl --out data/labeled.jsonl
doc-extract prepare --in data/labeled.jsonl --out-dir data/sft
doc-extract split-gold --in data/dirty.jsonl
doc-extract mine-failures --max-labels 100
doc-extract prepare-active
doc-extract compare
doc-extract doctor
```

Existing module entrypoints still work, for example `python -m doc_extract.generate` and
`python -m doc_extract.run_all`.

## Architecture

Four stages plus an evaluation harness, sharing one Pydantic invoice schema as the single source
of truth (teacher validation, eval canonicalization, and synthetic generation all read it):

1. **generate** — Faker self-consistent invoices rendered to 4 markdown template families.
2. **corrupt** — label-preserving corruption (date/amount reformat, boilerplate, reorder); verified
   by an invariant test that value tokens survive.
3. **teacher_labeler** — DeepSeek V4 Flash extracts clean JSON with retry/repair/quarantine.
4. **prepare** — re-validate, deterministic seeded split, strict-JSON `{prompt, completion}`.
5. **train** — 4-bit NF4 QLoRA (TRL SFTTrainer + PEFT) of LFM2.5-VL-1.6B-Extract.
6. **evaluate** — 3-layer gate (parse -> schema -> canonicalized-leaf micro-F1), Hungarian line
   items, paired bootstrap CI proving the fine-tuned model beats the base.

See `docs/REFLECTION_TEMPLATE.md` for the per-stage learning reflection template to fill in after
the live run.
