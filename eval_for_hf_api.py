from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import os
import re
import time
import urllib.request
from pathlib import Path
from typing import Any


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


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            text = line.strip().lstrip("\ufeff")
            if text:
                rows.append(json.loads(text))
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _to_data_url(path: Path) -> str:
    mime, _ = mimetypes.guess_type(str(path))
    if not mime:
        mime = "image/jpeg"
    payload = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{payload}"


def _resolve_image_paths(row: dict[str, Any], image_root: Path, max_images: int) -> list[Path]:
    raw_paths: list[str] = []
    req = row.get("request_image_paths")
    if isinstance(req, list):
        raw_paths.extend([str(x) for x in req if str(x).strip()])
    if not raw_paths:
        ip = row.get("image_paths")
        if isinstance(ip, list):
            raw_paths.extend([str(x) for x in ip if str(x).strip()])
    if not raw_paths:
        c = row.get("correct") if isinstance(row.get("correct"), dict) else {}
        cp = c.get("image_paths") if isinstance(c.get("image_paths"), list) else []
        raw_paths.extend([str(x) for x in cp if str(x).strip()])

    out: list[Path] = []
    for p in raw_paths:
        rp = Path(str(p))
        cand = rp if rp.is_absolute() else (image_root / rp)
        if cand.exists() and cand.is_file():
            out.append(cand)
        if max_images > 0 and len(out) >= max_images:
            break
    return out


def _resolve_one_image_path(path_value: str, image_root: Path) -> Path:
    rp = Path(str(path_value))
    return rp if rp.is_absolute() else (image_root / rp)


def _focus_bbox4(row: dict[str, Any]) -> list[float] | None:
    raw = row.get("focus_bbox")
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except Exception:
            return None
    if not isinstance(raw, list) or len(raw) != 4:
        return None
    try:
        return [float(v) for v in raw]
    except Exception:
        return None


def _draw_focus_bbox_image(source_path: Path, bbox: list[float], out_path: Path) -> bool:
    try:
        from PIL import Image, ImageDraw  # type: ignore
    except Exception:
        return False

    try:
        with Image.open(source_path) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size

            x1, y1, x2, y2 = [float(v) for v in bbox]
            # Support normalized [0,1] and pixel bboxes.
            if max(abs(x1), abs(y1), abs(x2), abs(y2)) <= 1.0:
                x1, x2 = x1 * float(w), x2 * float(w)
                y1, y2 = y1 * float(h), y2 * float(h)

            x1 = max(0.0, min(float(w), x1))
            x2 = max(0.0, min(float(w), x2))
            y1 = max(0.0, min(float(h), y1))
            y2 = max(0.0, min(float(h), y2))
            if x2 <= x1 or y2 <= y1:
                return False

            line_w = max(3, int(min(w, h) * 0.004))
            draw = ImageDraw.Draw(rgb)
            draw.rectangle([x1, y1, x2, y2], outline=(255, 0, 0), width=line_w)

            out_path.parent.mkdir(parents=True, exist_ok=True)
            rgb.save(out_path)
            return True
    except Exception:
        return False


def _build_focus_overlay_paths(
    row: dict[str, Any],
    resolved_paths: list[Path],
    image_root: Path,
    temp_root: Path,
) -> tuple[list[Path], dict[str, Any], list[Path]]:
    meta: dict[str, Any] = {
        "focus_overlay_applied": False,
        "focus_source_image_path": "",
        "focus_temp_image_path": "",
    }
    bbox = _focus_bbox4(row)
    if bbox is None:
        return resolved_paths, meta, []

    source_path: Path | None = None
    try:
        focus_idx = int(row.get("focus_image_index") or 1)
    except Exception:
        focus_idx = 1

    if 1 <= focus_idx <= len(resolved_paths):
        source_path = resolved_paths[focus_idx - 1]

    if source_path is None or not source_path.exists():
        sub = str(row.get("focus_sub_image_path") or "").strip()
        if sub:
            cand = _resolve_one_image_path(sub, image_root)
            if cand.exists() and cand.is_file():
                source_path = cand

    if source_path is None or not source_path.exists() or not source_path.is_file():
        return resolved_paths, meta, []

    qid = str(row.get("qid") or "focus")
    safe_qid = re.sub(r"[^a-zA-Z0-9_.-]+", "_", qid)
    out_path = temp_root / f"{safe_qid}_{int(time.time() * 1000)}.jpg"
    if not _draw_focus_bbox_image(source_path, bbox, out_path):
        return resolved_paths, meta, []

    meta["focus_overlay_applied"] = True
    meta["focus_source_image_path"] = str(source_path)
    meta["focus_temp_image_path"] = str(out_path)
    return [out_path], meta, [out_path]


def _safe_unlink(path: Path) -> bool:
    try:
        if path.exists() and path.is_file():
            path.unlink()
            return True
    except Exception:
        return False
    return True


MHQA_CONTEXT_TYPES = {
    "ITT",
    "MITT",
    "ITT_MHQA_choice",
    "ITT_MHQA_fillin",
    "MITT_MHQA_choice",
    "MITT_MHQA_fillin",
}

ONE_SHOT_EXAMPLES: dict[str, str] = {
    "VA": "这幅作品通过烟云与山体的交互来组织整体画面，不重层层实写，而以留白、淡墨、浓墨的转换形成虚实相生的气象。云气多以留白呈现，山石则先淡墨勾皴，再以横向皴擦和墨色浓淡变化强化结构与层次，使山体在空濛中仍见脉络。细密的松针、屋宇等具体物象，与较为概括的云山处理形成对比，也增强了画面的节奏感。整体上，作品将勾写、渲染与墨色变化结合起来，呈现出空灵、润泽而富于流动感的山水风貌。",
    "CC": "这幅作品不能只当作墨兰小品来看，而应放回作者早年仍活动于武昌一带的生命阶段中理解。此时石涛尚处于身世剧变后的早期阶段，作品中的兰并非单纯写其清雅姿态，而是寄托了更深的时代情绪。题跋所谓“沅湘九畹”与“屈子骚恨”，正是借屈原传统来转写作者作为“楚藩遗老”的幽愤与自伤。因此，画中荒凉幽凄的气息，不只是审美趣味，而是个人处境、遗民意识与楚地文化记忆交织后的结果。兰的高洁、孤芳与不随流俗，也由此成为作者人格寄托与历史感受的象征。",
    "PR": "这件作品的艺术史价值，很大程度体现在其较清晰的流传与鉴定线索上。作品曾先后经吴荣光、伍葆恒、朱荣爵、程霖生、黄仲明等人收藏，后又流入香港，再经周游、徐伯郊递藏，最终于1985年由 Douglas Dillon 捐赠给大都会博物馆。围绕此作，研究者也常将其与其他罗汉题材作品相互参照，如明代吴彬《临李公麟五百罗汉图》以及陈良璧《罗汉图》等，以比较其人物造型、山水配置与题材处理的异同。梅清亦曾为此卷题赞，称其“神采飞动”，这些收藏、题跋与比较研究共同构成了理解其版本身份与艺术史位置的重要依据。",
}


def _extract_q_index(row: dict[str, Any]) -> int:
    qno = str(row.get("question_no") or "").strip()
    m = re.match(r"^Q(\d+)", qno)
    if m:
        try:
            return int(m.group(1))
        except Exception:
            pass
    qid = str(row.get("qid") or "")
    m2 = re.search(r"-P1-Q(\d+)", qid)
    if m2:
        try:
            return int(m2.group(1))
        except Exception:
            pass
    return 999


def _mhqa_group_label(row_type: str) -> str:
    t = str(row_type or "").strip()
    if "MITT" in t:
        return "MITT"
    if "ITT" in t:
        return "ITT"
    return ""


def _mhqa_context_key(row: dict[str, Any]) -> str:
    conv = str(row.get("conversation_id") or "").strip()
    if conv:
        return conv

    row_type = str(row.get("type") or "")
    if row_type not in MHQA_CONTEXT_TYPES:
        return ""

    image_id = str(row.get("image_id") or "").strip()
    phase = str(row.get("phase") or "").strip()
    group = _mhqa_group_label(row_type)
    if image_id and phase and group:
        return f"{image_id}|{phase}|{group}"
    return ""


def _question_sort_key(row: dict[str, Any]) -> tuple[str, str, str, int, str]:
    image_id = str(row.get("image_id") or "").strip()
    phase = str(row.get("phase") or "").strip()
    group = _mhqa_group_label(str(row.get("type") or ""))
    qidx = _extract_q_index(row)
    qid = str(row.get("qid") or "").strip()
    return (image_id, phase, group, qidx, qid)


def _compose_prompt_with_history(base_prompt: str, history: list[dict[str, str]]) -> str:
    if not history:
        return base_prompt
    lines: list[str] = ["以下是同一作品前序问答，请结合上下文回答当前问题："]
    for h in history:
        turn = str(h.get("turn") or "")
        q = str(h.get("q") or "").strip()
        a = str(h.get("a") or "").strip()
        if q:
            lines.append(f"第{turn}轮问题：")
            lines.append(q)
        lines.append(f"第{turn}轮回答：{a}")
    lines.append("当前问题：")
    lines.append(base_prompt)
    return "\n".join(lines)


def _append_one_shot_prompt(base_prompt: str, row_type: str, enabled: bool) -> str:
    if not enabled:
        return base_prompt
    t = str(row_type or "").strip().upper()
    example = ONE_SHOT_EXAMPLES.get(t)
    if not example:
        return base_prompt
    return (
        f"{base_prompt}\n\n"
        "以下是该类问题的回答示例，请参考其表达方式、信息密度与论证结构作答（不要照抄内容）：\n"
        f"{example}"
    )


def _parse_json_any(text: str) -> Any:
    s = str(text or "").strip()
    if not s:
        return None
    cands: list[str] = [s]
    if s.startswith("```"):
        m = re.match(r"^```[a-zA-Z0-9_-]*\s*\n([\s\S]*?)\n```$", s)
        if m:
            cands.append(m.group(1).strip())
    if "```" in s:
        blocks = re.findall(r"```[a-zA-Z0-9_-]*\s*\n([\s\S]*?)\n```", s)
        cands.extend([b.strip() for b in blocks if b.strip()])
    if "{" in s and "}" in s:
        cands.append(s[s.find("{") : s.rfind("}") + 1])
    if "[" in s and "]" in s:
        cands.append(s[s.find("[") : s.rfind("]") + 1])
    for cand in cands:
        try:
            return json.loads(cand)
        except Exception:
            continue
    return None


def _to_float_list4(v: Any) -> list[float] | None:
    if not isinstance(v, list) or len(v) != 4:
        return None
    try:
        return [float(x) for x in v]
    except Exception:
        return None


def _extract_box_from_obj(obj: dict[str, Any]) -> list[float] | None:
    for key in ("bbox", "bbox_2d", "box", "rect"):
        b = _to_float_list4(obj.get(key))
        if b is not None:
            return b
    return None


def _parse_image_index(obj: dict[str, Any]) -> int:
    for key in ("image_index", "img_idx", "sub_image_index"):
        try:
            v = int(obj.get(key) or 0)
            if v > 0:
                return v
        except Exception:
            pass
    return 1


def _clamp01(v: float) -> float:
    return max(0.0, min(1.0, float(v)))


def _normalize_bbox_to_voc_norm(
    box: list[float],
    *,
    width: int | None,
    height: int | None,
) -> list[float]:
    x1, y1, x2, y2 = [float(x) for x in box]
    maxv = max(abs(x1), abs(y1), abs(x2), abs(y2))
    if maxv > 1.0 and width and height and width > 0 and height > 0:
        x1, x2 = x1 / float(width), x2 / float(width)
        y1, y2 = y1 / float(height), y2 / float(height)

    x1, y1, x2, y2 = _clamp01(x1), _clamp01(y1), _clamp01(x2), _clamp01(y2)
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return [x1, y1, x2, y2]


def _build_image_size_map(image_paths: list[Path]) -> dict[int, tuple[int, int]]:
    out: dict[int, tuple[int, int]] = {}
    try:
        from PIL import Image  # type: ignore

        for idx, p in enumerate(image_paths, start=1):
            with Image.open(p) as im:
                out[idx] = (int(im.width), int(im.height))
    except Exception:
        return out
    return out


def _pred_candidates(raw: Any) -> list[Any]:
    if isinstance(raw, list):
        return raw
    if isinstance(raw, dict):
        for key in ("items", "predictions", "results", "objects", "data"):
            v = raw.get(key)
            if isinstance(v, list):
                return v
        return [raw]
    return []


def _build_structured_answer(
    row: dict[str, Any],
    raw_answer: str,
    *,
    image_paths: list[Path],
) -> dict[str, Any] | list[dict[str, Any]]:
    row_type = str(row.get("type") or "")
    source_type = str(row.get("source_type") or "")
    enforce_voc_norm = row_type in {"IR", "SR"} or source_type in {"p2_q1_seal_detection", "p2_q2_inscription_detection"}
    if not enforce_voc_norm:
        return {"text": raw_answer}

    parsed = _parse_json_any(raw_answer)
    if parsed is None:
        return {"text": raw_answer}

    size_map = _build_image_size_map(image_paths)
    items: list[dict[str, Any]] = []
    for obj in _pred_candidates(parsed):
        if isinstance(obj, list):
            obj = {"bbox": obj}
        if not isinstance(obj, dict):
            continue
        box = _extract_box_from_obj(obj)
        if box is None:
            continue
        image_index = _parse_image_index(obj)
        wh = size_map.get(image_index)
        width = wh[0] if wh else None
        height = wh[1] if wh else None
        box_norm = _normalize_bbox_to_voc_norm(box, width=width, height=height)

        text = ""
        for key in (
            "text",
            "text_content",
            "textContent",
            "seal_text",
            "transcription",
            "inscription",
            "ocr",
            "content",
            "label",
            "label_text",
        ):
            if key in obj and str(obj.get(key) or "").strip():
                text = str(obj.get(key) or "").strip()
                break

        items.append(
            {
                "image_index": image_index,
                "bbox": box_norm,
                "text": text,
            }
        )

    return items if items else {"text": raw_answer}


def _extract_text_response(obj: dict[str, Any]) -> str:
    choices = obj.get("choices")
    if not isinstance(choices, list) or not choices:
        return ""
    msg = choices[0].get("message")
    if not isinstance(msg, dict):
        return ""
    content = msg.get("content")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for seg in content:
            if isinstance(seg, dict) and isinstance(seg.get("text"), str):
                parts.append(seg["text"])
        return "\n".join(parts).strip()
    return ""


def _call_api(
    *,
    api_base: str,
    api_key: str,
    model: str,
    prompt: str,
    image_paths: list[Path],
    timeout: int,
) -> str:
    if not api_base:
        raise RuntimeError("API_BASE_URL is required")
    if not api_key:
        raise RuntimeError("API_KEY is required")

    content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    for p in image_paths:
        content.append({"type": "image_url", "image_url": {"url": _to_data_url(p)}})

    payload = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "temperature": 0.0,
    }
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")

    req = urllib.request.Request(
        url=api_base.rstrip("/") + "/chat/completions",
        data=data,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read().decode("utf-8", errors="replace")
    obj = json.loads(body)
    return _extract_text_response(obj)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run model inference for hf question jsonl and write answers jsonl.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--items", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--image-root", required=True)
    parser.add_argument("--env-file", default=".env")
    parser.add_argument("--api-base", default=None)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--max-images", type=int, default=0, help="Max images per question. <=0 means no limit.")
    parser.add_argument("--save-every", type=int, default=5, help="Persist answers every N questions.")
    parser.add_argument("--timeout", type=int, default=45)
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--retry-sleep", type=float, default=2.0)
    parser.add_argument(
        "--focus-temp-dir",
        default=None,
        help="Runtime temp directory for generated focus overlay images. Default: <out_dir>/_focus_runtime",
    )
    parser.add_argument(
        "--keep-focus-images",
        action="store_true",
        help="Keep generated focus overlay images for debugging. Default: auto-delete after each question.",
    )
    parser.add_argument(
        "--one-shot",
        action="store_true",
        help="Append one-shot answer examples to prompts for CC/VA/PR short-answer question types.",
    )
    args = parser.parse_args()

    _load_env(Path(args.env_file))
    api_base = args.api_base or os.environ.get("API_BASE_URL", "")
    api_key = args.api_key or os.environ.get("API_KEY", "")

    items_path = Path(args.items)
    out_path = Path(args.out)
    image_root = Path(args.image_root)
    focus_temp_root = Path(args.focus_temp_dir) if args.focus_temp_dir else (out_path.parent / "_focus_runtime")
    task_json = items_path.name

    rows = _load_jsonl(items_path)
    rows = sorted(rows, key=_question_sort_key)
    out_rows: list[dict[str, Any]] = []
    save_every = max(1, int(args.save_every))
    conversation_history: dict[str, list[dict[str, str]]] = {}

    for i, row in enumerate(rows, start=1):
        rec = dict(row)
        base_prompt = str(row.get("prompt") or "")
        prompt = base_prompt
        row_type = str(row.get("type") or "")
        qidx = _extract_q_index(row)
        conv_key = _mhqa_context_key(row)
        if row_type in MHQA_CONTEXT_TYPES and conv_key and 2 <= qidx <= 5:
            prev = [h for h in conversation_history.get(conv_key, []) if int(h.get("turn") or 0) < qidx]
            if prev:
                prompt = _compose_prompt_with_history(base_prompt, prev)
        prompt = _append_one_shot_prompt(prompt, row_type, args.one_shot)
        rec["prompt_base"] = base_prompt
        rec["prompt"] = prompt
        image_paths = _resolve_image_paths(row, image_root, args.max_images)
        request_image_paths = image_paths
        focus_cleanup_paths: list[Path] = []
        focus_meta: dict[str, Any] = {
            "focus_overlay_applied": False,
            "focus_source_image_path": "",
            "focus_temp_image_path": "",
        }
        qid = str(row.get("qid") or "")

        request_image_paths, focus_meta, focus_cleanup_paths = _build_focus_overlay_paths(
            row=row,
            resolved_paths=image_paths,
            image_root=image_root,
            temp_root=focus_temp_root,
        )
        if focus_meta.get("focus_overlay_applied"):
            temp_image_path = str(focus_meta.get("focus_temp_image_path") or "")
            print(
                json.dumps(
                    {
                        "event": "focus_overlay_generated",
                        "task_json": task_json,
                        "qid": qid,
                        "temp_image_path": temp_image_path,
                        "exists": bool(temp_image_path) and Path(temp_image_path).exists(),
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )

        print(
            json.dumps(
                {
                    "event": "question_start",
                    "task_json": task_json,
                    "qid": qid,
                },
                ensure_ascii=False,
            ),
            flush=True,
        )

        last_err = ""
        answer_text = ""
        ok = False
        started = time.time()
        try:
            for attempt in range(1, max(1, args.max_retries) + 1):
                try:
                    answer_text = _call_api(
                        api_base=api_base,
                        api_key=api_key,
                        model=args.model,
                        prompt=prompt,
                        image_paths=request_image_paths,
                        timeout=args.timeout,
                    )
                    ok = True
                    break
                except Exception as e:
                    last_err = f"{type(e).__name__}: {e}"
                    if attempt < max(1, args.max_retries):
                        time.sleep(max(0.0, float(args.retry_sleep)))
        finally:
            if focus_cleanup_paths and not args.keep_focus_images:
                cleaned = all(_safe_unlink(p) for p in focus_cleanup_paths)
                print(
                    json.dumps(
                        {
                            "event": "focus_overlay_cleaned",
                            "task_json": task_json,
                            "qid": qid,
                            "cleaned": cleaned,
                            "count": len(focus_cleanup_paths),
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )

        rec["request_image_paths"] = [str(p) for p in request_image_paths]
        rec["focus_overlay_applied"] = bool(focus_meta.get("focus_overlay_applied"))
        rec["focus_source_image_path"] = str(focus_meta.get("focus_source_image_path") or "")
        rec["focus_temp_image_path"] = str(focus_meta.get("focus_temp_image_path") or "")
        if ok:
            rec["answer"] = answer_text
            rec["raw_answer"] = answer_text
            rec["answer_structured"] = _build_structured_answer(row, answer_text, image_paths=request_image_paths)
            rec["error"] = ""
            rec["skipped"] = False
        else:
            rec["answer"] = ""
            rec["raw_answer"] = ""
            rec["answer_structured"] = {"text": ""}
            rec["error"] = last_err or "unknown_error"
            rec["skipped"] = True

        if row_type in MHQA_CONTEXT_TYPES and conv_key and 1 <= qidx <= 5:
            conversation_history.setdefault(conv_key, []).append(
                {
                    "turn": str(qidx),
                    "q": base_prompt,
                    "a": answer_text if ok else "",
                }
            )

        elapsed_ms = int((time.time() - started) * 1000)
        print(
            json.dumps(
                {
                    "event": "question_end",
                    "task_json": task_json,
                    "qid": qid,
                },
                ensure_ascii=False,
            ),
            flush=True,
        )

        out_rows.append(rec)
        if i % save_every == 0:
            _write_jsonl(out_path, out_rows)

    _write_jsonl(out_path, out_rows)


if __name__ == "__main__":
    main()
