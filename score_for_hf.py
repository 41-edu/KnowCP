from __future__ import annotations

import argparse
import json
import os
import re
import time
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any


CHOICE_TYPES = {"MITT", "ITT", "TTI", "TR_choice"}
MHQA_CHOICE_TYPES = {"MITT_MHQA_choice", "ITT_MHQA_choice"}
MHQA_FILLIN_TYPES = {"MITT_MHQA_fillin", "ITT_MHQA_fillin"}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            text = line.strip()
            if text:
                rows.append(json.loads(text))
    return rows


def _normalize_text(s: str) -> str:
    return re.sub(r"\s+", "", str(s or "").strip().lower())


def character_error_rate(pred: str, gt: str) -> float:
    p = _normalize_text(pred)
    g = _normalize_text(gt)
    if not g:
        return 0.0 if not p else 1.0
    n = len(g)
    m = len(p)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[0]
        dp[0] = i
        gi = g[i - 1]
        for j in range(1, m + 1):
            tmp = dp[j]
            cost = 0 if gi == p[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = tmp
    return float(dp[m]) / float(max(1, len(g)))


def _parse_first_option_letter(text: str) -> str:
    m = re.search(r"\b([A-Z])\b", str(text or "").upper())
    return m.group(1) if m else ""


def _clip01(v: float) -> float:
    return max(0.0, min(1.0, float(v)))


def _normalize_ocr_text(s: str) -> str:
    s = str(s or "")
    s = re.sub(r"\s+", "", s)
    return s.strip().lower()


def _bbox_iou(a: list[float], b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    aa = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    bb = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = aa + bb - inter
    if denom <= 0:
        return 0.0
    return inter / denom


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


def _clip_box(box: list[float], width: int | None, height: int | None) -> list[float]:
    x1, y1, x2, y2 = [float(x) for x in box]
    if width:
        x1 = max(0.0, min(float(width), x1))
        x2 = max(0.0, min(float(width), x2))
    if height:
        y1 = max(0.0, min(float(height), y1))
        y2 = max(0.0, min(float(height), y2))
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return [x1, y1, x2, y2]


def _infer_bbox_profile(row: dict[str, Any]) -> str:
    _ = row
    return "voc_xyxy_norm_01"


def _to_pixel_xyxy(box: list[float], profile: str, width: int | None, height: int | None) -> list[float]:
    p = str(profile or "").strip()
    vals = [float(v) for v in box]
    if p == "gemini_yxyx_1000":
        ymin, xmin, ymax, xmax = vals
        vals = [xmin, ymin, xmax, ymax]
        if width and height:
            vals = [vals[0] * width / 1000.0, vals[1] * height / 1000.0, vals[2] * width / 1000.0, vals[3] * height / 1000.0]
    elif p == "openimages_xxyy_norm_01":
        xmin, xmax, ymin, ymax = vals
        vals = [xmin, ymin, xmax, ymax]
        if width and height:
            vals = [vals[0] * width, vals[1] * height, vals[2] * width, vals[3] * height]
    elif p in {"qwen_bbox2d_norm_01", "voc_xyxy_norm_01"}:
        if width and height:
            vals = [vals[0] * width, vals[1] * height, vals[2] * width, vals[3] * height]
    elif p in {"qwen_bbox2d_1000", "voc_xyxy_1000"}:
        if width and height:
            vals = [vals[0] * width / 1000.0, vals[1] * height / 1000.0, vals[2] * width / 1000.0, vals[3] * height / 1000.0]
    else:
        maxv = max(vals) if vals else 0.0
        if maxv <= 1.0 and width and height:
            vals = [vals[0] * width, vals[1] * height, vals[2] * width, vals[3] * height]
        elif maxv <= 1000.0 and width and height and (width > 1000 or height > 1000):
            vals = [vals[0] * width / 1000.0, vals[1] * height / 1000.0, vals[2] * width / 1000.0, vals[3] * height / 1000.0]
    return _clip_box(vals, width, height)


def _build_image_size_map(row: dict[str, Any]) -> dict[int, tuple[int, int]]:
    out: dict[int, tuple[int, int]] = {}
    paths: list[str] = []
    req = row.get("request_image_paths")
    if isinstance(req, list):
        paths.extend([str(x) for x in req if str(x).strip()])
    if not paths:
        ip = row.get("image_paths")
        if isinstance(ip, list):
            paths.extend([str(x) for x in ip if str(x).strip()])
    if not paths:
        c = row.get("correct") if isinstance(row.get("correct"), dict) else {}
        cp = c.get("image_paths") if isinstance(c.get("image_paths"), list) else []
        paths.extend([str(x) for x in cp if str(x).strip()])

    try:
        from PIL import Image  # type: ignore

        for idx, p in enumerate(paths, start=1):
            pp = Path(p)
            if not pp.exists():
                continue
            with Image.open(pp) as im:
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
    return []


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


def _row_ok(row: dict[str, Any]) -> bool:
    if row.get("skipped"):
        return False
    err = row.get("error")
    if isinstance(err, str) and err.strip():
        return False
    if isinstance(err, dict) and err:
        return False
    return True


def _pred_text(row: dict[str, Any]) -> str:
    if isinstance(row.get("answer_structured"), dict):
        st = row["answer_structured"]
        if isinstance(st.get("text"), str):
            return st["text"]
        if isinstance(st.get("choice"), str):
            return st["choice"]
    if isinstance(row.get("answer"), str):
        return row["answer"]
    return str(row.get("raw_answer") or "")


def _detail_head(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "qid": row.get("qid"),
        "phase": row.get("phase"),
        "type": row.get("type"),
        "question_no": row.get("question_no"),
    }


def _stage_for_type(t: str) -> str:
    if t in CHOICE_TYPES:
        return "objective_single_choice"
    if t in MHQA_CHOICE_TYPES:
        return "mhqa_choice"
    if t in MHQA_FILLIN_TYPES:
        return "mhqa_fillin_cer"
    if t == "IR":
        return "bbox_iou"
    if t == "SR":
        return "bbox_iou_text_cer"
    if t == "ER_choice":
        return "er_grouped_choice"
    if t == "ER_fillin":
        return "er_fillin_cer"
    if t == "TR_fillin":
        return "tr_fillin_cer"
    if t in {"VA", "CC", "PR"}:
        return "llm_judge"
    return "unsupported"


def _extract_pred_entries(row: dict[str, Any]) -> list[dict[str, Any]]:
    profile = _infer_bbox_profile(row)
    size_map = _build_image_size_map(row)

    raw = row.get("answer_structured")
    # Some runs may produce structured boxes with empty text while raw JSON still has text_content/text.
    if isinstance(raw, list):
        has_any_text = False
        for it in raw:
            if isinstance(it, dict) and str(it.get("text") or "").strip():
                has_any_text = True
                break
        if not has_any_text:
            raw = None
    if isinstance(raw, dict) and set(raw.keys()) == {"text"}:
        raw = _parse_json_any(str(raw.get("text") or ""))
    if not raw:
        raw = _parse_json_any(_pred_text(row))

    out: list[dict[str, Any]] = []
    for obj in _pred_candidates(raw):
        if not isinstance(obj, (dict, list)):
            continue
        if isinstance(obj, list):
            obj = {"bbox": obj}
        if not isinstance(obj, dict):
            continue

        box = _extract_box_from_obj(obj)
        box4 = _to_float_list4(box) if box is not None else None
        if box4 is None:
            continue

        image_index = _parse_image_index(obj)
        wh = size_map.get(image_index)
        width = wh[0] if wh else None
        height = wh[1] if wh else None
        box_px = _to_pixel_xyxy(box4, profile, width, height)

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

        out.append({
            "image_index": image_index,
            "bbox": box_px,
            "text": text,
        })
    return out


def _extract_gt_entries(row: dict[str, Any]) -> list[dict[str, Any]]:
    profile = _infer_bbox_profile(row)
    size_map = _build_image_size_map(row)
    c = row.get("correct") if isinstance(row.get("correct"), dict) else {}
    if not c:
        c = row.get("ground_truth") if isinstance(row.get("ground_truth"), dict) else {}
    items = c.get("items") if isinstance(c.get("items"), list) else []
    out: list[dict[str, Any]] = []
    for obj in items:
        if not isinstance(obj, dict):
            continue
        box = _to_float_list4(obj.get("bbox"))
        if box is None:
            continue
        image_index = _parse_image_index(obj)
        wh = size_map.get(image_index)
        width = wh[0] if wh else None
        height = wh[1] if wh else None
        box_px = _to_pixel_xyxy(box, profile, width, height)
        out.append(
            {
                "image_index": image_index,
                "bbox": box_px,
                "text": str(obj.get("text") or "").strip(),
                "text_gt_available": bool(obj.get("text_gt_available")),
            }
        )
    return out


def _match_boxes(pred: list[dict[str, Any]], gt: list[dict[str, Any]]) -> tuple[list[tuple[int, int, float]], list[float]]:
    if not gt:
        return [], []

    candidates: list[tuple[float, int, int]] = []
    for gi, g in enumerate(gt):
        gb = g.get("bbox") if isinstance(g.get("bbox"), list) else None
        if not isinstance(gb, list) or len(gb) != 4:
            continue
        gimg = int(g.get("image_index") or 1)
        for pi, p in enumerate(pred):
            pb = p.get("bbox") if isinstance(p.get("bbox"), list) else None
            if not isinstance(pb, list) or len(pb) != 4:
                continue
            pimg = int(p.get("image_index") or 1)
            if pimg != gimg:
                continue
            iou = _bbox_iou(pb, gb)
            if iou > 0:
                candidates.append((iou, gi, pi))

    candidates.sort(reverse=True, key=lambda x: x[0])
    used_g: set[int] = set()
    used_p: set[int] = set()
    matches: list[tuple[int, int, float]] = []
    best_iou_per_gt = [0.0 for _ in gt]

    for iou, gi, pi in candidates:
        if iou > best_iou_per_gt[gi]:
            best_iou_per_gt[gi] = iou
        if gi in used_g or pi in used_p:
            continue
        used_g.add(gi)
        used_p.add(pi)
        matches.append((gi, pi, iou))
    return matches, best_iou_per_gt


def _score_choice(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ok_rows = [r for r in rows if _row_ok(r)]
    scores: list[float] = []
    details: list[dict[str, Any]] = []
    for r in ok_rows:
        pred = _parse_first_option_letter(_pred_text(r))
        gt = _parse_first_option_letter(r.get("correct") or r.get("ground_truth") or "")
        score = 1.0 if pred and pred == gt else 0.0
        scores.append(score)
        details.append({
            **_detail_head(r),
            "pred": pred,
            "gt": gt,
            "score": score,
            "detail_stage": "objective_single_choice",
        })
    return {
        "success_count": len(ok_rows),
        "mean_score": (sum(scores) / len(scores)) if scores else 0.0,
        "details": details,
    }


def _mhqa_series_key(row: dict[str, Any]) -> str:
    qid = str(row.get("qid") or "")
    return qid.rsplit("-Q", 1)[0] if "-Q" in qid else qid


def _mhqa_question_key(row: dict[str, Any]) -> str:
    qno = str(row.get("question_no") or "").strip().upper()
    m = re.match(r"Q(\d+)", qno)
    if m:
        return f"Q{int(m.group(1))}"
    qid = str(row.get("qid") or "")
    m2 = re.search(r"-Q(\d+)", qid.upper())
    if m2:
        return f"Q{int(m2.group(1))}"
    return "Q0"


def _infer_mhqa_summary_type(row_types: set[str], variant: str) -> str:
    if variant == "choice":
        if "MITT_MHQA_choice" in row_types:
            return "MITT_MHQA_choice"
        if "ITT_MHQA_choice" in row_types:
            return "ITT_MHQA_choice"
        return "MHQA_choice"
    if "MITT_MHQA_fillin" in row_types:
        return "MITT_MHQA_fillin"
    if "ITT_MHQA_fillin" in row_types:
        return "ITT_MHQA_fillin"
    return "MHQA_fillin"


def _score_mhqa_choice(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ok_rows = [r for r in rows if _row_ok(r)]
    bucket_q: dict[str, list[float]] = defaultdict(list)
    details: list[dict[str, Any]] = []
    for r in ok_rows:
        pred = _parse_first_option_letter(_pred_text(r))
        gt = _parse_first_option_letter(r.get("correct") or r.get("ground_truth") or "")
        score = 1.0 if pred and pred == gt else 0.0
        qk = _mhqa_question_key(r)
        bucket_q[qk].append(score)
        details.append({
            **_detail_head(r),
            "q_key": qk,
            "pred": pred,
            "gt": gt,
            "score": score,
            "detail_stage": "mhqa_choice",
        })

    q_mean_score = {k: (sum(v) / len(v) if v else 0.0) for k, v in sorted(bucket_q.items())}
    q2_to_q5_vals: list[float] = []
    for qk, vals in bucket_q.items():
        if qk in {"Q2", "Q3", "Q4", "Q5"}:
            q2_to_q5_vals.extend(vals)
    all_vals = [x for vals in bucket_q.values() for x in vals]
    q1_vals = bucket_q.get("Q1", [])

    return {
        "success_count": len(ok_rows),
        "q_mean_score": q_mean_score,
        "overall_mean_score": (sum(all_vals) / len(all_vals)) if all_vals else 0.0,
        "q1_mean_score": (sum(q1_vals) / len(q1_vals)) if q1_vals else None,
        "q2_to_q5_mean_score": (sum(q2_to_q5_vals) / len(q2_to_q5_vals)) if q2_to_q5_vals else None,
        "details": details,
    }


def _score_mhqa_fillin(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ok_rows = [r for r in rows if _row_ok(r)]
    bucket_q: dict[str, list[float]] = defaultdict(list)
    q1_choice_scores: list[float] = []
    details: list[dict[str, Any]] = []
    for r in ok_rows:
        qk = _mhqa_question_key(r)
        if qk == "Q1":
            pred = _parse_first_option_letter(_pred_text(r))
            gt = _parse_first_option_letter(r.get("correct") or r.get("ground_truth") or "")
            score = 1.0 if pred and pred == gt else 0.0
            q1_choice_scores.append(score)
            details.append({
                **_detail_head(r),
                "q_key": qk,
                "pred": pred,
                "gt": gt,
                "score": score,
                "detail_stage": "objective_single_choice",
            })
            continue
        if qk not in {"Q2", "Q3", "Q4", "Q5"}:
            continue
        pred = _pred_text(r)
        gt = str(r.get("correct") or r.get("ground_truth") or "")
        cer = character_error_rate(pred, gt)
        bucket_q[qk].append(cer)
        details.append({
            **_detail_head(r),
            "q_key": qk,
            "pred": pred,
            "gt": gt,
            "cer": cer,
            "detail_stage": "mhqa_fillin_cer",
        })

    q_mean_cer = {k: (sum(v) / len(v) if v else 0.0) for k, v in sorted(bucket_q.items())}
    q2_to_q5_vals: list[float] = []
    for qk, vals in bucket_q.items():
        if qk in {"Q2", "Q3", "Q4", "Q5"}:
            q2_to_q5_vals.extend(vals)
    all_vals = [x for vals in bucket_q.values() for x in vals]

    return {
        "success_count": len(ok_rows),
        "q1_choice_accuracy": (sum(q1_choice_scores) / len(q1_choice_scores)) if q1_choice_scores else None,
        "q_mean_cer": q_mean_cer,
        "overall_mean_cer": (sum(all_vals) / len(all_vals)) if all_vals else 0.0,
        "q2_to_q5_mean_cer": (sum(q2_to_q5_vals) / len(q2_to_q5_vals)) if q2_to_q5_vals else None,
        "details": details,
    }


def _score_ir_or_sr(rows: list[dict[str, Any],], iou_threshold: float, include_text_cer: bool) -> dict[str, Any]:
    ok_rows = [r for r in rows if _row_ok(r)]
    all_ious: list[float] = []
    matched = 0
    gt_total = 0
    text_cers: list[float] = []
    per_item_cer: dict[str, float] = {}
    ocr_text_eval_coverage: dict[str, float] = {}
    ocr_not_scored_no_text_gt_count = 0
    ocr_not_scored_unmatched_count = 0
    details: list[dict[str, Any]] = []

    for r in ok_rows:
        pred_entries = _extract_pred_entries(r)
        gt_entries = _extract_gt_entries(r)
        matches, best_iou_per_gt = _match_boxes(pred_entries, gt_entries)

        all_ious.extend(best_iou_per_gt)
        gt_total += len(gt_entries)
        cur_matched = sum(1 for v in best_iou_per_gt if v >= iou_threshold)
        matched += cur_matched
        details.append({
            **_detail_head(r),
            "gt_count": len(gt_entries),
            "pred_count": len(pred_entries),
            "mean_iou": (sum(best_iou_per_gt) / len(best_iou_per_gt)) if best_iou_per_gt else 0.0,
            "matched_count": cur_matched,
            "accuracy": (cur_matched / len(gt_entries)) if gt_entries else 0.0,
            "detail_stage": "bbox_iou_text_cer" if include_text_cer else "bbox_iou",
        })

        if include_text_cer and gt_entries and pred_entries:
            row_cers: list[float] = []
            row_text_gt_available = 0
            row_text_scored = 0
            for gi, pi, iou in matches:
                if iou < iou_threshold:
                    gt_text_norm = _normalize_ocr_text(str(gt_entries[gi].get("text") or ""))
                    if bool(gt_entries[gi].get("text_gt_available")) and gt_text_norm:
                        row_text_gt_available += 1
                        ocr_not_scored_unmatched_count += 1
                    continue
                gt_text = str(gt_entries[gi].get("text") or "")
                pred_text = str(pred_entries[pi].get("text") or "")
                gt_text_norm = _normalize_ocr_text(gt_text)
                gt_has_text = bool(gt_entries[gi].get("text_gt_available")) and bool(gt_text_norm)
                if gt_has_text:
                    row_text_gt_available += 1
                    cer = character_error_rate(pred_text, gt_text)
                    row_cers.append(cer)
                    text_cers.append(cer)
                    row_text_scored += 1
                else:
                    ocr_not_scored_no_text_gt_count += 1
            if row_cers:
                per_item_cer[str(r.get("qid") or "")] = sum(row_cers) / len(row_cers)
            if row_text_gt_available > 0:
                ocr_text_eval_coverage[str(r.get("qid") or "")] = float(row_text_scored) / float(row_text_gt_available)

    return {
        "success_count": len(ok_rows),
        "mean_iou": (sum(all_ious) / len(all_ious)) if all_ious else 0.0,
        "accuracy": (matched / gt_total) if gt_total > 0 else 0.0,
        "gt_total": gt_total,
        "matched_count": matched,
        "per_question_mean_cer": per_item_cer if (include_text_cer and per_item_cer) else None,
        "overall_mean_cer": (sum(text_cers) / len(text_cers)) if (include_text_cer and text_cers) else None,
        "ocr_text_eval_coverage": ocr_text_eval_coverage if (include_text_cer and ocr_text_eval_coverage) else None,
        "ocr_not_scored_no_text_gt_count": ocr_not_scored_no_text_gt_count if include_text_cer else None,
        "ocr_not_scored_unmatched_count": ocr_not_scored_unmatched_count if include_text_cer else None,
        "details": details,
    }


def _extract_er_level(row: dict[str, Any]) -> int | None:
    qid = str(row.get("qid") or "")
    m = re.search(r"_L(\d+)$", qid)
    if m:
        try:
            return int(m.group(1))
        except Exception:
            return None
    qno = str(row.get("question_no") or "")
    m2 = re.search(r"L(\d+)$", qno)
    if m2:
        try:
            return int(m2.group(1))
        except Exception:
            return None
    return None


def _extract_er_group_key(row: dict[str, Any]) -> str:
    qid = str(row.get("qid") or "")
    if qid:
        return re.sub(r"_L\d+$", "", qid)
    return qid


def _extract_er_gt_for_level(gt: Any, level: int | None) -> str:
    if isinstance(gt, dict):
        if level == 1:
            return _normalize_text(str(gt.get("highest") or gt.get("level1") or ""))
        if level == 2:
            return _normalize_text(str(gt.get("middle") or gt.get("level2") or ""))
        if level == 3:
            return _normalize_text(str(gt.get("lowest") or gt.get("level3") or gt.get("leaf") or ""))
        for k in ["lowest", "level3", "middle", "level2", "highest", "level1", "leaf", "parent", "grandparent"]:
            v = str(gt.get(k) or "").strip()
            if v:
                return _normalize_text(v)
        return ""
    if isinstance(gt, list):
        arr = [_normalize_text(str(x)) for x in gt if str(x).strip()]
        if not arr:
            return ""
        if level == 3:
            return arr[-1]
        if level == 2:
            return arr[-2] if len(arr) >= 2 else ""
        if level == 1:
            return arr[-3] if len(arr) >= 3 else (arr[0] if arr else "")
        return arr[-1]
    return _normalize_text(str(gt or ""))


def _score_er_choice(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ok_rows = [r for r in rows if _row_ok(r)]
    group_items: dict[str, dict[int, dict[str, Any]]] = defaultdict(dict)
    group_row_ref: dict[str, dict[int, dict[str, Any]]] = defaultdict(dict)
    details: list[dict[str, Any]] = []
    for r in ok_rows:
        pred = _normalize_text(_pred_text(r))
        gt = r.get("correct") if r.get("correct") is not None else r.get("ground_truth")
        level = _extract_er_level(r)
        gt_text = _extract_er_gt_for_level(gt, level)
        is_correct = bool(pred and gt_text and pred == gt_text)
        gk = _extract_er_group_key(r)
        if level is None:
            level = 99
        group_items[gk][level] = {
            "qid": r.get("qid"),
            "level": level,
            "pred": pred,
            "gt": gt_text,
            "is_correct": is_correct,
            "item_score": 1.0 if is_correct else 0.0,
            "is_skipped": False,
            "skip_reason": None,
        }
        group_row_ref[gk][level] = r

    per_group_score: dict[str, float] = {}
    group_details: list[dict[str, Any]] = []
    for gk, levels in sorted(group_items.items()):
        level_keys = sorted([lv for lv in levels.keys() if lv < 99])
        if not level_keys:
            level_keys = sorted(levels.keys())

        # Hierarchical gating: once an upper level is wrong, all deeper levels are skipped.
        blocked = False
        highest_effective_correct_level: int | None = None
        for lv in level_keys:
            item = levels[lv]
            if blocked:
                item["is_skipped"] = True
                item["skip_reason"] = "parent_level_incorrect"
                item["item_score"] = None
                continue
            if bool(item.get("is_correct")):
                highest_effective_correct_level = lv
            else:
                blocked = True

        max_level = max(level_keys) if level_keys else 0
        score = 0.0
        if highest_effective_correct_level is not None:
            if max_level <= 1:
                score = 1.0 if highest_effective_correct_level >= 1 else 0.0
            else:
                score = float(highest_effective_correct_level) / float(max_level)

        per_group_score[gk] = score
        group_details.append({
            "group_key": gk,
            "max_level": max_level,
            "group_score": score,
            "levels": {str(lv): levels[lv] for lv in sorted(levels.keys())},
        })

        for lv in sorted(levels.keys()):
            item = levels[lv]
            row_ref = group_row_ref.get(gk, {}).get(lv)
            if not isinstance(row_ref, dict):
                continue
            details.append({
                **_detail_head(row_ref),
                "group_key": gk,
                "level": lv,
                "pred": item.get("pred"),
                "gt": item.get("gt"),
                "is_correct": bool(item.get("is_correct")),
                "is_skipped": bool(item.get("is_skipped")),
                "skip_reason": item.get("skip_reason"),
                "score": item.get("item_score"),
                "detail_stage": "er_grouped_choice" if not item.get("is_skipped") else "skipped",
            })

    group_vals = list(per_group_score.values())
    return {
        "success_count": len(ok_rows),
        "group_count": len(per_group_score),
        "per_group_score": per_group_score,
        "mean_group_score": (sum(group_vals) / len(group_vals)) if group_vals else 0.0,
        "group_details": group_details,
        "details": details,
    }


def _score_er_fillin(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ok_rows = [r for r in rows if _row_ok(r)]
    min_cers: list[float] = []
    details: list[dict[str, Any]] = []
    for r in ok_rows:
        pred = _pred_text(r)
        gt = r.get("correct") if r.get("correct") is not None else r.get("ground_truth")
        cands: list[str] = []
        if isinstance(gt, dict):
            for k in ["lowest", "level3", "middle", "level2", "highest", "level1"]:
                if isinstance(gt.get(k), str) and gt.get(k).strip():
                    cands.append(gt[k].strip())
        elif isinstance(gt, list):
            cands.extend([str(x) for x in gt if str(x).strip()])
        else:
            cands.append(str(gt or ""))
        cands = cands[-3:] if len(cands) >= 3 else cands
        if not cands:
            min_cers.append(1.0)
            details.append({
                **_detail_head(r),
                "pred": pred,
                "gt_candidates": cands,
                "min_cer": 1.0,
                "detail_stage": "er_fillin_cer",
            })
            continue
        m = min(character_error_rate(pred, c) for c in cands)
        min_cers.append(m)
        details.append({
            **_detail_head(r),
            "pred": pred,
            "gt_candidates": cands,
            "min_cer": m,
            "detail_stage": "er_fillin_cer",
        })
    return {
        "success_count": len(ok_rows),
        "mean_min_cer": (sum(min_cers) / len(min_cers)) if min_cers else 0.0,
        "details": details,
    }


def _score_tr_fillin(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ok_rows = [r for r in rows if _row_ok(r)]
    cers: list[float] = []
    details: list[dict[str, Any]] = []
    for r in ok_rows:
        pred = _pred_text(r)
        gt = r.get("correct") if r.get("correct") is not None else r.get("ground_truth")
        low = ""
        if isinstance(gt, dict):
            low = str(gt.get("lowest") or gt.get("level3") or gt.get("leaf") or "")
        elif isinstance(gt, list) and gt:
            low = str(gt[-1])
        else:
            low = str(gt or "")
        cer = character_error_rate(pred, low)
        cers.append(cer)
        details.append({
            **_detail_head(r),
            "pred": pred,
            "gt": low,
            "cer": cer,
            "detail_stage": "tr_fillin_cer",
        })
    return {
        "success_count": len(ok_rows),
        "mean_cer": (sum(cers) / len(cers)) if cers else 0.0,
        "details": details,
    }


def _extract_judge_json(text: str) -> dict[str, Any] | None:
    s = str(text or "").strip()
    if not s:
        return None
    cands = [s]
    if "{" in s and "}" in s:
        cands.append(s[s.find("{") : s.rfind("}") + 1])
    for c in cands:
        try:
            obj = json.loads(c)
            if isinstance(obj, dict):
                return obj
        except Exception:
            continue
    return None


def _judge_text_score(js: dict[str, Any]) -> float | None:
    if "total_score" in js:
        try:
            return max(0.0, min(5.0, float(js.get("total_score"))))
        except Exception:
            pass
    if (
        "information_coverage" in js
        or "detail_completeness" in js
        or "accuracy" in js
    ):
        try:
            coverage = float(js.get("information_coverage", 0.0))
            accuracy = float(js.get("accuracy", 0.0))
            detail = float(js.get("detail_completeness", 0.0))
            # Rubric total is 0~5.
            return max(0.0, min(5.0, coverage + accuracy + detail))
        except Exception:
            return None
    if "score" in js:
        try:
            v = float(js.get("score"))
            if 0.0 <= v <= 5.0:
                return v
            if 0.0 <= v <= 1.0:
                return v * 5.0
            return None
        except Exception:
            return None
    return None


def _denorm_legacy_judge_score(v: float) -> float:
    # Backward compatibility: older runs may have stored normalized 0~1 judge_score.
    if 0.0 <= v <= 1.0:
        return v * 5.0
    return max(0.0, min(5.0, v))


def _sanitize_judge_scores(js: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(js, dict):
        return None
    out = dict(js)
    out.pop("hallucination_penalty", None)
    return out


def _judge_one(
    *,
    api_base: str,
    api_key: str,
    model: str,
    prompt: str,
    timeout: int,
) -> tuple[float | None, dict[str, Any] | None, str | None]:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
    }
    req = urllib.request.Request(
        url=api_base.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
    obj = json.loads(raw)
    txt = ""
    if isinstance(obj.get("choices"), list) and obj["choices"]:
        msg = obj["choices"][0].get("message")
        if isinstance(msg, dict) and isinstance(msg.get("content"), str):
            txt = msg["content"].strip()
    if not txt:
        return None, None, "empty_judge_response"

    js = _extract_judge_json(txt)
    if isinstance(js, dict):
        score = _judge_text_score(js)
        if score is not None:
            return score, js, None

    m = re.search(r"\b([0-5](?:\.\d+)?)\b", txt)
    if m:
        try:
            v = float(m.group(1))
            if 0.0 <= v <= 5.0:
                return v, None, None
            if 0.0 <= v <= 1.0:
                return v * 5.0, None, None
        except Exception:
            pass
    return None, js, "invalid_judge_score"


def _build_judge_prompt(row: dict[str, Any], qtype: str) -> str:
    q = str(row.get("prompt") or "").strip()
    gt = str(row.get("correct") if row.get("correct") is not None else row.get("ground_truth") or "").strip()
    pred = _pred_text(row).strip()
    if qtype == "CC":
        return (
            "你是一位中国古画评测专家，请评估“画面内容客观描述”回答质量。\n"
            "评分维度（0~5）：信息覆盖度(0-2)、准确性(0-2)、细节完整性(0-1)。\n"
            "请仅输出 JSON：{\"information_coverage\":0-2,\"accuracy\":0-2,\"detail_completeness\":0-1,\"total_score\":0-5,\"comment\":\"<=120字\"}\n\n"
            f"题目:\n{q}\n\n标准答案:\n{gt}\n\n模型答案:\n{pred}\n"
        )
    if qtype == "PR":
        return (
            "你是一位中国古画评测专家，请评估“技法与风格解读”回答质量。\n"
            "评分维度（0~5）：信息覆盖度(0-2)、准确性(0-2)、细节完整性(0-1)。\n"
            "请仅输出 JSON：{\"information_coverage\":0-2,\"accuracy\":0-2,\"detail_completeness\":0-1,\"total_score\":0-5,\"comment\":\"<=120字\"}\n\n"
            f"题目:\n{q}\n\n标准答案:\n{gt}\n\n模型答案:\n{pred}\n"
        )
    if qtype == "VA":
        return (
            "你是一位中国古画评测专家，请评估“题材与图文对应解读”回答质量。\n"
            "评分维度（0~5）：信息覆盖度(0-2)、准确性(0-2)、细节完整性(0-1)。\n"
            "请仅输出 JSON：{\"information_coverage\":0-2,\"accuracy\":0-2,\"detail_completeness\":0-1,\"total_score\":0-5,\"comment\":\"<=120字\"}\n\n"
            f"题目:\n{q}\n\n标准答案:\n{gt}\n\n模型答案:\n{pred}\n"
        )
    return (
        "你是严格评分器。请根据问题、标准答案与模型答案打分。\n"
        "请仅输出 JSON：{\"total_score\":0-5,\"comment\":\"<=120字\"}\n\n"
        f"问题:\n{q}\n\n"
        f"标准答案:\n{gt}\n\n"
        f"模型答案:\n{pred}\n"
    )


def _score_llm_judge(
    rows: list[dict[str, Any]],
    *,
    qtype: str,
    judge_model: str,
    judge_api_base: str,
    judge_api_key: str,
    judge_timeout: int,
    judge_max_retries: int,
    judge_retry_sleep: float,
) -> dict[str, Any]:
    ok_rows = [r for r in rows if _row_ok(r)]
    judged_scores: list[float] = []
    judge_errors: dict[str, str] = {}
    details: list[dict[str, Any]] = []
    for r in ok_rows:
        qid = str(r.get("qid") or "")
        existing = r.get("judge_scores") if isinstance(r.get("judge_scores"), dict) else None
        if isinstance(existing, dict):
            js = _sanitize_judge_scores(existing)
            score = _judge_text_score(js)
            if score is not None:
                judged_scores.append(score)
                r["judge_score"] = score
                if isinstance(js, dict):
                    r["judge_scores"] = js
                details.append({
                    **_detail_head(r),
                    "score": score,
                    "judge_scores": js,
                    "judge_error": None,
                    "detail_stage": "llm_judge",
                })
                continue
        if isinstance(r.get("judge_score"), (int, float)):
            s = _denorm_legacy_judge_score(float(r["judge_score"]))
            r["judge_score"] = s
            judged_scores.append(s)
            details.append({
                **_detail_head(r),
                "score": s,
                "judge_scores": _sanitize_judge_scores(existing),
                "judge_error": None,
                "detail_stage": "llm_judge",
            })
            continue

        prompt = _build_judge_prompt(r, qtype)
        score: float | None = None
        js: dict[str, Any] | None = None
        err: str | None = None
        for attempt in range(max(0, judge_max_retries) + 1):
            try:
                score, js, err = _judge_one(
                    api_base=judge_api_base,
                    api_key=judge_api_key,
                    model=judge_model,
                    prompt=prompt,
                    timeout=judge_timeout,
                )
                if score is not None:
                    break
                err = err or "judge_no_score"
            except Exception as e:
                err = str(e)
            if attempt < max(0, judge_max_retries):
                time.sleep(max(0.0, judge_retry_sleep))
        if score is not None:
            judged_scores.append(score)
            r["judge_score"] = score
            js_clean = _sanitize_judge_scores(js)
            if isinstance(js_clean, dict):
                r["judge_scores"] = js_clean
            details.append({
                **_detail_head(r),
                "score": score,
                "judge_scores": js_clean,
                "judge_error": None,
                "detail_stage": "llm_judge",
            })
        elif qid:
            judge_errors[qid] = err or "unknown"
            details.append({
                **_detail_head(r),
                "score": None,
                "judge_scores": _sanitize_judge_scores(js),
                "judge_error": err or "unknown",
                "detail_stage": "filtered_error",
            })
    return {
        "success_count": len(ok_rows),
        "judge_available_count": len(judged_scores),
        "mean_judge_score": (sum(judged_scores) / len(judged_scores)) if judged_scores else None,
        "judge_model": judge_model,
        "judge_errors": judge_errors,
        "details": details,
    }


def score_rows(
    rows: list[dict[str, Any]],
    *,
    judge_model: str,
    judge_api_base: str,
    judge_api_key: str,
    judge_timeout: int,
    judge_max_retries: int,
    judge_retry_sleep: float,
) -> dict[str, Any]:
    if not rows:
        return {"error": "empty input"}

    t = str(rows[0].get("type") or "").strip()
    row_types = {str(r.get("type") or "").strip() for r in rows}
    out: dict[str, Any]
    if row_types & MHQA_FILLIN_TYPES:
        out = {"type": _infer_mhqa_summary_type(row_types, "fillin"), **_score_mhqa_fillin(rows)}
    elif row_types & MHQA_CHOICE_TYPES:
        out = {"type": _infer_mhqa_summary_type(row_types, "choice"), **_score_mhqa_choice(rows)}
    elif t in CHOICE_TYPES:
        out = {"type": t, **_score_choice(rows)}
    elif t == "IR":
        out = {"type": t, **_score_ir_or_sr(rows, iou_threshold=0.5, include_text_cer=True)}
    elif t == "SR":
        out = {"type": t, **_score_ir_or_sr(rows, iou_threshold=0.3, include_text_cer=False)}
    elif t == "ER_choice":
        out = {"type": t, **_score_er_choice(rows)}
    elif t == "ER_fillin":
        out = {"type": t, **_score_er_fillin(rows)}
    elif t == "TR_fillin":
        out = {"type": t, **_score_tr_fillin(rows)}
    elif t in {"VA", "CC", "PR"}:
        out = {
            "type": t,
            **_score_llm_judge(
                rows,
                qtype=t,
                judge_model=judge_model,
                judge_api_base=judge_api_base,
                judge_api_key=judge_api_key,
                judge_timeout=judge_timeout,
                judge_max_retries=judge_max_retries,
                judge_retry_sleep=judge_retry_sleep,
            ),
        }
    else:
        out = {"type": t, "error": "unsupported type", "details": []}

    details = out.get("details") if isinstance(out.get("details"), list) else []
    existing_qids = {str(d.get("qid") or "") for d in details if isinstance(d, dict)}
    for r in rows:
        qid = str(r.get("qid") or "")
        if qid and qid in existing_qids:
            continue
        err = r.get("error")
        details.append({
            **_detail_head(r),
            "score": None,
            "error": err,
            "skipped": bool(r.get("skipped")),
            "detail_stage": "filtered_error" if (isinstance(err, str) and err.strip()) else ("skipped" if r.get("skipped") else "unscored"),
        })
    out["details"] = details
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Score one for_hf answers.jsonl with type-specific rules.")
    parser.add_argument("--answers", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--judge-model", default=os.environ.get("JUDGE_MODEL", "qwen/qwen3.6-plus:free"))
    parser.add_argument("--judge-api-base", default=os.environ.get("API_BASE_URL", "https://openrouter.ai/api/v1"))
    parser.add_argument("--judge-api-key", default=os.environ.get("API_KEY", ""))
    parser.add_argument("--judge-timeout", type=int, default=120)
    parser.add_argument("--judge-max-retries", type=int, default=2)
    parser.add_argument("--judge-retry-sleep", type=float, default=2.0)
    args = parser.parse_args()

    rows = load_jsonl(Path(args.answers))
    summary = score_rows(
        rows,
        judge_model=args.judge_model,
        judge_api_base=args.judge_api_base,
        judge_api_key=args.judge_api_key,
        judge_timeout=args.judge_timeout,
        judge_max_retries=args.judge_max_retries,
        judge_retry_sleep=args.judge_retry_sleep,
    )
    summary["rows"] = len(rows)
    details = summary.get("details") if isinstance(summary.get("details"), list) else []
    scored_values: list[float] = []
    phase_scores: dict[str, list[float]] = defaultdict(list)
    type_scores: dict[str, list[float]] = defaultdict(list)
    stage_scores: dict[str, list[float]] = defaultdict(list)
    filtered_error_rows = 0
    skipped_rows = 0
    unsupported_rows = 0
    summary_type = str(summary.get("type") or (rows[0].get("type") if rows else "") or "")
    stage_default = _stage_for_type(summary_type)

    for d in details:
        if not isinstance(d, dict):
            continue
        stage = str(d.get("detail_stage") or stage_default)
        if stage == "filtered_error":
            filtered_error_rows += 1
        elif stage == "skipped":
            skipped_rows += 1
        elif stage == "unsupported":
            unsupported_rows += 1

        phase = str(d.get("phase") or "")
        dtype = str(d.get("type") or summary_type)

        if isinstance(d.get("score"), (int, float)):
            v = float(d.get("score"))
            scored_values.append(v)
            phase_scores[phase].append(v)
            type_scores[dtype].append(v)
            stage_scores[stage].append(v)
        elif isinstance(d.get("cer"), (int, float)):
            v = 1.0 - _clip01(float(d.get("cer")))
            scored_values.append(v)
            phase_scores[phase].append(v)
            type_scores[dtype].append(v)
            stage_scores[stage].append(v)
        elif isinstance(d.get("min_cer"), (int, float)):
            v = 1.0 - _clip01(float(d.get("min_cer")))
            scored_values.append(v)
            phase_scores[phase].append(v)
            type_scores[dtype].append(v)
            stage_scores[stage].append(v)
    summary["scored_rows"] = len(scored_values)
    summary["overall_score"] = (sum(scored_values) / len(scored_values)) if scored_values else None
    summary["filtered_error_rows"] = filtered_error_rows
    summary["skipped_rows"] = skipped_rows
    summary["unsupported_rows"] = unsupported_rows
    summary["phase_scores"] = {k: (sum(v) / len(v) if v else 0.0) for k, v in sorted(phase_scores.items())}
    summary["type_scores"] = {k: (sum(v) / len(v) if v else 0.0) for k, v in sorted(type_scores.items())}
    summary["stage_scores"] = {k: (sum(v) / len(v) if v else 0.0) for k, v in sorted(stage_scores.items())}

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    Path(args.answers).write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + ("\n" if rows else ""),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
