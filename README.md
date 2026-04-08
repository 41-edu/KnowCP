# KnowCP Evaluation Scripts Repository

Project homepage and benchmark details:
https://41-edu.github.io/KnowCP-Benchmark/

Official dataset (Hugging Face):
https://huggingface.co/datasets/g41/KnowCP

## What is KnowCP

KnowCP is a benchmark for evaluating multimodal large language models on Chinese painting understanding. It covers foundational knowledge tasks, visual content understanding, and deep reasoning tasks.

## What this repository is for

This repository is the script-side evaluation toolkit for running models on the KnowCP dataset in batch mode and computing benchmark scores.

Main capabilities:
1. Batch inference over question files.
2. Unified output writing to JSONL answer files.
3. Automatic score computation with type-aware metrics.
4. Optional one-shot prompt augmentation for selected short-answer types.

## Quick Start

### 1. Prepare environment variables

1. Copy [github_repo/.env.example](github_repo/.env.example) to a new file named .env in the same folder.
2. Edit .env and set at least:
   API_KEY=your_api_key
   API_BASE_URL=your_api_base_url

You can keep using OpenRouter format, for example:
API_BASE_URL=https://openrouter.ai/api/v1

### 2. Download the KnowCP dataset

Download the dataset from:
https://huggingface.co/datasets/g41/KnowCP

Recommended folder layout:
- benchmark/
  - github_repo/
  - hf_repo/

This is the default layout assumed by [github_repo/run_eval_for_hf.py](github_repo/run_eval_for_hf.py).

### 3. Configure paths after download

If your folder layout is not the default one, set these runtime arguments explicitly:
1. --workspace-root : root folder containing both github_repo and hf_repo.
2. --items-dir or --items : question JSONL folder or file.
3. --image-root : image root used to resolve relative image paths.
4. --env-file : your environment file path.

Most users do not need to edit source code if they pass these arguments.

### 4. Run evaluation

Example command:
python github_repo/run_eval_for_hf.py --workspace-root D:/mylib/benchmark --items-dir D:/mylib/benchmark/hf_repo/questions/by_type --model bytedance-seed/seed-2.0-lite --api-base https://openrouter.ai/api/v1 --api-key YOUR_API_KEY

Optional commonly used arguments:
1. --number N : sample N groups per question type.
2. --max-images N : limit number of images per question.
3. --request-timeout, --max-retries, --retry-sleep : inference robustness controls.
4. --judge-model, --judge-api-base, --judge-api-key : scoring judge endpoint setup.

### 5. One-shot support

This repository supports one-shot prompt augmentation through:
--one-shot

When enabled, one-shot examples are automatically appended for short-answer types:
1. VA
2. CC
3. PR

Example:
python github_repo/run_eval_for_hf.py --workspace-root D:/mylib/benchmark --items-dir D:/mylib/benchmark/hf_repo/questions/by_type --model bytedance-seed/seed-2.0-lite --api-base https://openrouter.ai/api/v1 --api-key YOUR_API_KEY --one-shot

## Core script roles

1. [github_repo/run_eval_for_hf.py](github_repo/run_eval_for_hf.py)
   Orchestrator script. It discovers input files, optionally samples by type, runs model inference, then runs scoring.

2. [github_repo/eval_for_hf_api.py](github_repo/eval_for_hf_api.py)
   Inference script. It reads question JSONL, resolves images, calls the model API, writes answers, and handles prompt assembly (including focus overlays, MHQA context stitching, and optional one-shot augmentation).

3. [github_repo/score_for_hf.py](github_repo/score_for_hf.py)
   Scoring script. It computes type-specific metrics (for example accuracy, IoU-based scores, CER-based scores, and judge-based scores for deep reasoning tasks) and writes a score summary.

## Notes

1. The scripts are designed for batch evaluation workflows.
2. For dataset content and benchmark interpretation, always refer to the project homepage:
   https://41-edu.github.io/KnowCP-Benchmark/
