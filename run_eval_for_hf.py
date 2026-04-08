from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path


def _default_workspace_root() -> Path:
    # Expect layout: <workspace_root>/github_repo/run_eval_for_hf.py
    return Path(__file__).resolve().parent.parent


def _resolve_existing_path(candidates: list[Path], label: str) -> Path:
    for p in candidates:
        if p.exists():
            return p
    details = "\n".join(str(x) for x in candidates)
    raise FileNotFoundError(f"{label} not found. Tried:\n{details}")


def _load_env(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text or text.startswith("#") or "=" not in text:
            continue
        k, v = text.split("=", 1)
        k = k.strip()
        v = v.strip()
        if k and k not in os.environ:
            os.environ[k] = v


def _redact_cmd(cmd: list[str]) -> list[str]:
    masked = list(cmd)
    for i, token in enumerate(masked[:-1]):
        if token in {"--api-key", "--judge-api-key"}:
            masked[i + 1] = "***REDACTED***"
    return masked


def run_cmd(cmd: list[str], *, stream_output: bool = True) -> None:
    repo_root = Path(__file__).resolve().parent
    if stream_output:
        subprocess.run(cmd, check=True, cwd=repo_root)
        return

    proc = subprocess.run(cmd, check=False, cwd=repo_root, capture_output=True, text=True)
    if proc.returncode != 0:
        if proc.stdout:
            print(proc.stdout, flush=True)
        if proc.stderr:
            print(proc.stderr, flush=True)
        raise subprocess.CalledProcessError(proc.returncode, cmd)


def _load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text:
            continue
        rows.append(json.loads(text))
    return rows


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _sequence_group_key(row: dict) -> str:
    conv = str(row.get("conversation_id") or "").strip()
    if conv:
        return f"conv:{conv}"

    qid = str(row.get("qid") or "").strip()
    if qid:
        # Treat multi-turn sequence questions as one group, e.g. ..._L1/_L2/_L3.
        qid_norm = re.sub(r"_L\d+$", "", qid)
        return f"qid:{qid_norm}"

    qno = str(row.get("question_no") or "").strip()
    if qno:
        qno_norm = re.sub(r"_L\d+$", "", qno)
        return f"qno:{qno_norm}"

    return f"row:{id(row)}"


def _sample_items_by_number(rows: list[dict], number: int) -> tuple[list[dict], dict]:
    if number <= 0:
        raise ValueError("--number must be >= 1")

    type_to_group_order: dict[str, list[str]] = {}
    type_to_group_rows: dict[str, dict[str, list[dict]]] = {}

    for row in rows:
        qtype = str(row.get("type") or "UNKNOWN")
        gkey = _sequence_group_key(row)
        if qtype not in type_to_group_order:
            type_to_group_order[qtype] = []
            type_to_group_rows[qtype] = {}
        if gkey not in type_to_group_rows[qtype]:
            type_to_group_rows[qtype][gkey] = []
            type_to_group_order[qtype].append(gkey)
        type_to_group_rows[qtype][gkey].append(row)

    selected_groups_by_type: dict[str, set[str]] = {}
    summary: dict[str, dict[str, int]] = {}
    for qtype, order in type_to_group_order.items():
        picked = order[:number]
        selected_groups_by_type[qtype] = set(picked)
        row_count = 0
        for g in picked:
            row_count += len(type_to_group_rows[qtype][g])
        summary[qtype] = {
            "picked_groups": len(picked),
            "picked_rows": row_count,
            "total_groups": len(order),
        }

    sampled_rows: list[dict] = []
    for row in rows:
        qtype = str(row.get("type") or "UNKNOWN")
        gkey = _sequence_group_key(row)
        if gkey in selected_groups_by_type.get(qtype, set()):
            sampled_rows.append(row)

    meta = {
        "number": number,
        "total_rows": len(rows),
        "sampled_rows": len(sampled_rows),
        "per_type": summary,
    }
    return sampled_rows, meta


def main() -> None:
    default_workspace_root = _default_workspace_root()
    default_items_dir = default_workspace_root / "hf_repo" / "questions" / "smoke_by_type"
    default_out_dir = Path(__file__).resolve().parent / "results"
    default_env_file = Path(__file__).resolve().parent / ".env"

    parser = argparse.ArgumentParser(description="for_hf eval entry: run eval then run scoring.")
    parser.add_argument(
        "--workspace-root",
        default=str(default_workspace_root),
        help="Workspace root path. Expected subfolders include github_repo and hf_repo. Modify this one path when moving the project.",
    )
    parser.add_argument("--items", default=None, help="Question jsonl file path (single-file mode).")
    parser.add_argument(
        "--items-dir",
        default=str(default_items_dir),
        help="Directory that contains question jsonl files for batch mode. Default: hf_repo/questions/by_type",
    )
    parser.add_argument("--model", default=os.environ.get("MODEL_NAME", "qwen/qwen3.6-plus:free"))
    parser.add_argument("--mode", default="api", choices=["api", "mock"])
    parser.add_argument("--out-dir", default=str(default_out_dir))
    parser.add_argument("--env-file", default=str(default_env_file))
    parser.add_argument("--api-base", default=None)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--judge-model", default=None)
    parser.add_argument("--judge-api-base", default=None)
    parser.add_argument("--judge-api-key", default=None)
    parser.add_argument("--judge-timeout", type=int, default=120)
    parser.add_argument("--judge-max-retries", type=int, default=2)
    parser.add_argument("--judge-retry-sleep", type=float, default=2.0)
    parser.add_argument("--max-images", type=int, default=0, help="<=0 means no image count limit")
    parser.add_argument("--request-timeout", type=int, default=45)
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--retry-sleep", type=float, default=2.0)
    parser.add_argument(
        "--focus-temp-dir",
        default=None,
        help="Runtime temp directory for generated focus overlay images. Default: <answers_dir>/_focus_runtime",
    )
    parser.add_argument(
        "--keep-focus-images",
        action="store_true",
        help="Keep generated focus overlay images for debugging. Default: auto-delete after each question.",
    )
    parser.add_argument(
        "--image-root",
        default=None,
        help="Image root for resolving relative image paths in questions. Default: <workspace-root>/hf_repo",
    )
    parser.add_argument(
        "--eval-script",
        default=None,
        help="Path to eval_for_hf_api.py. Default uses github_repo/eval_for_hf_api.py.",
    )
    parser.add_argument(
        "--scoring-script",
        default=None,
        help="Path to score_for_hf.py. Default uses github_repo/score_for_hf.py.",
    )
    parser.add_argument(
        "--number",
        type=int,
        default=None,
        help="Per question type sample size. Example: 1 means each type runs one sample (sequence questions counted by one group). Default: run full items.",
    )
    parser.add_argument(
        "--one-shot",
        action="store_true",
        help="Append one-shot answer examples for CC/VA/PR short-answer questions.",
    )
    args = parser.parse_args()

    workspace_root = Path(args.workspace_root).resolve()
    env_file = Path(args.env_file).resolve()
    _load_env(env_file)

    api_base = args.api_base or os.environ.get("API_BASE_URL", "")
    api_key = args.api_key or os.environ.get("API_KEY", "")
    judge_model = args.judge_model or args.model
    judge_api_base = args.judge_api_base or api_base
    judge_api_key = args.judge_api_key or api_key

    if args.items:
        item_files = [Path(args.items).resolve()]
    else:
        items_dir = Path(args.items_dir).resolve()
        if not items_dir.exists() or not items_dir.is_dir():
            raise FileNotFoundError(f"items dir not found: {items_dir}")
        item_files = sorted(p for p in items_dir.glob("*.jsonl") if p.is_file())
        if not item_files:
            raise FileNotFoundError(f"no jsonl files found in items dir: {items_dir}")

    for p in item_files:
        if not p.exists():
            raise FileNotFoundError(f"items not found: {p}")

    image_root = Path(args.image_root).resolve() if args.image_root else (workspace_root / "hf_repo")
    if not image_root.exists():
        raise FileNotFoundError(f"image root not found: {image_root}")

    local_dir = Path(__file__).resolve().parent
    if args.eval_script:
        run_eval_script = Path(args.eval_script).resolve()
    else:
        run_eval_script = _resolve_existing_path([local_dir / "eval_for_hf_api.py"], "eval script")

    if args.scoring_script:
        scoring_script = Path(args.scoring_script).resolve()
    else:
        scoring_script = _resolve_existing_path([local_dir / "score_for_hf.py"], "scoring script")

    fs_model = args.model.replace("/", "_").replace(":", "_")
    run_summaries: list[dict] = []

    for items in item_files:
        task_name = items.stem
        out_root = Path(args.out_dir) / fs_model / task_name
        out_root.mkdir(parents=True, exist_ok=True)

        items_for_eval = items
        sample_meta: dict | None = None
        if args.number is not None:
            all_rows = _load_jsonl(items)
            sampled_rows, sample_meta = _sample_items_by_number(all_rows, args.number)
            sampled_items_path = out_root / f"{task_name}.sample_n{args.number}.jsonl"
            _write_jsonl(sampled_items_path, sampled_rows)
            items_for_eval = sampled_items_path

        answers_path = out_root / "answers.jsonl"
        score_path = out_root / "score_summary.json"

        if answers_path.exists() and answers_path.is_dir():
            shutil.rmtree(answers_path)

        print(json.dumps({"task_json": items.name}, ensure_ascii=False), flush=True)

        run_eval_cmd = [
            sys.executable,
            str(run_eval_script),
            "--model",
            args.model,
            "--items",
            str(items_for_eval),
            "--out",
            str(answers_path),
            "--image-root",
            str(image_root),
            "--env-file",
            str(env_file),
            "--max-images",
            str(args.max_images),
            "--timeout",
            str(args.request_timeout),
            "--max-retries",
            str(args.max_retries),
            "--retry-sleep",
            str(args.retry_sleep),
        ]
        if args.focus_temp_dir:
            run_eval_cmd.extend(["--focus-temp-dir", str(Path(args.focus_temp_dir).resolve())])
        if args.keep_focus_images:
            run_eval_cmd.append("--keep-focus-images")
        if args.one_shot:
            run_eval_cmd.append("--one-shot")
        if api_base:
            run_eval_cmd.extend(["--api-base", api_base])
        if api_key:
            run_eval_cmd.extend(["--api-key", api_key])
        run_cmd(run_eval_cmd, stream_output=True)

        score_cmd = [
            sys.executable,
            str(scoring_script),
            "--answers",
            str(answers_path),
            "--out",
            str(score_path),
            "--judge-model",
            judge_model,
            "--judge-api-base",
            judge_api_base,
            "--judge-timeout",
            str(args.judge_timeout),
            "--judge-max-retries",
            str(args.judge_max_retries),
            "--judge-retry-sleep",
            str(args.judge_retry_sleep),
        ]
        if judge_api_key:
            score_cmd.extend(["--judge-api-key", judge_api_key])
        run_cmd(score_cmd, stream_output=False)

        run_summaries.append({
            "task": task_name,
            "items_input": str(items),
            "items_eval": str(items_for_eval),
            "number": args.number,
            "sample_meta": sample_meta,
            "answers": str(answers_path),
            "score": str(score_path),
        })

        _ = run_summaries


if __name__ == "__main__":
    main()
