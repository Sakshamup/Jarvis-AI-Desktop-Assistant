"""In-memory OpenCV visual analysis paired with RapidOCR bounding boxes."""

import cv2
import numpy as np


def classify_bgr_color(bgr: np.ndarray) -> str:
    """Classify a BGR color, separating low-chroma slate-gray from saturated blue."""
    b, g, r = int(bgr[0]), int(bgr[1]), int(bgr[2])
    chroma = max(b, g, r) - min(b, g, r)
    px = np.uint8([[bgr]])
    h, s, v = cv2.cvtColor(px, cv2.COLOR_BGR2HSV)[0][0]
    h, s, v = int(h), int(s), int(v)

    if v < 42:
        return "dark"
    if chroma < 42 or s < 45:
        if v > 220:
            return "white"
        if v > 150:
            return "light-gray"
        if v > 75:
            return "slate-gray"
        return "dark-slate"
    if h < 10 or h >= 170:
        return "red"
    if 10 <= h < 25:
        return "orange"
    if 25 <= h < 38:
        return "yellow"
    if 38 <= h < 85:
        return "green"
    if 85 <= h < 130:
        return "blue"
    return "purple"


def parse_ocr_results(results) -> list[dict]:
    """Convert raw RapidOCR output into sorted bounding-box items."""
    items = []
    for row in results or []:
        if not row or len(row) < 3:
            continue
        box, text, score = row
        clean = (text or "").strip()
        if not clean:
            continue
        xs = [p[0] for p in box]
        ys = [p[1] for p in box]
        x0, y0, x1, y1 = int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))
        items.append({
            "text": clean,
            "score": float(score),
            "x0": x0, "y0": y0, "x1": x1, "y1": y1,
            "cx": (x0 + x1) / 2.0,
            "cy": (y0 + y1) / 2.0,
        })
    items.sort(key=lambda it: (round(it["y0"] / 15), it["x0"]))
    return items


def _sample_bg_color(img_bgr: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> str:
    H, W = img_bgr.shape[:2]
    px0, py0 = max(0, x0 - 6), max(0, y0 - 6)
    px1, py1 = min(W, x1 + 6), min(H, y1 + 6)
    patch = img_bgr[py0:py1, px0:px1]
    if patch.size == 0:
        return "unknown"
    strips = np.vstack([patch[:2, :].reshape(-1, 3), patch[-2:, :].reshape(-1, 3)])
    med = np.median(strips, axis=0).astype(np.uint8)
    return classify_bgr_color(med)


def _detect_layout_and_colors(img_bgr: np.ndarray, ocr_items: list[dict]) -> dict:
    H, W = img_bgr.shape[:2]
    zones = {"top_bar": [], "left_region": [], "main_area": [], "bottom_bar": []}

    for it in ocr_items:
        bg = _sample_bg_color(img_bgr, it["x0"], it["y0"], it["x1"], it["y1"])
        entry = {**it, "bg_color": bg}
        if it["cy"] < H * 0.14:
            zones["top_bar"].append(entry)
        elif it["cy"] > H * 0.84:
            zones["bottom_bar"].append(entry)
        elif it["x1"] < W * 0.24:
            zones["left_region"].append(entry)
        else:
            zones["main_area"].append(entry)

    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    hue_masks = [
        ("red", cv2.bitwise_or(
            cv2.inRange(hsv, (0, 90, 60), (10, 255, 255)),
            cv2.inRange(hsv, (170, 90, 60), (180, 255, 255)),
        )),
        ("green", cv2.inRange(hsv, (38, 80, 60), (85, 255, 255))),
        ("yellow", cv2.inRange(hsv, (20, 70, 80), (38, 255, 255))),
        ("blue", cv2.inRange(hsv, (95, 110, 80), (130, 255, 255))),
    ]
    colored_regions = []
    for cname, mask in hue_masks:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            if w < 28 or h < 16 or (w * h) > 0.5 * W * H:
                continue
            texts = [
                it["text"] for it in ocr_items
                if x - 5 <= it["cx"] <= x + w + 5 and y - 5 <= it["cy"] <= y + h + 5
            ]
            colored_regions.append({
                "color": cname,
                "rect": (x, y, w, h),
                "texts": texts,
            })

    return {"zones": zones, "colored_regions": colored_regions}


def _foreground_mask(img_bgr: np.ndarray, thresh: int = 22) -> np.ndarray:
    small = cv2.resize(img_bgr, (160, 90), interpolation=cv2.INTER_AREA)
    bg_bgr = np.median(small.reshape(-1, 3), axis=0).astype(np.int16)
    diff = np.linalg.norm(img_bgr.astype(np.int16) - bg_bgr, axis=2)
    return (diff > thresh).astype(np.uint8) * 255


def _detect_bar_chart(img_bgr: np.ndarray, ocr_items: list[dict]) -> dict | None:
    H, W = img_bgr.shape[:2]
    fg = _foreground_mask(img_bgr, thresh=25)
    opened = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    contours, _ = cv2.findContours(opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    candidates = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if y < H * 0.12:  # ignore top toolbar buttons
            continue
        if w < 18 or h < 20 or w > 0.25 * W or h > 0.85 * H:
            continue
        if cv2.contourArea(cnt) / (w * h) < 0.82:
            continue
        patch = img_bgr[y + 3:max(y + 4, y + h - 3), x + 3:max(x + 4, x + w - 3)]
        if patch.size == 0 or np.mean(np.std(patch, axis=(0, 1))) > 35:
            continue
        med = np.median(patch.reshape(-1, 3), axis=0).astype(np.uint8)
        color = classify_bgr_color(med)
        if color in ("white", "light-gray"):
            continue
        candidates.append({"x": x, "y": y, "w": w, "h": h, "y_bottom": y + h, "color": color})

    if len(candidates) < 3:
        return None

    best_group = []
    for c in candidates:
        grp = [
            o for o in candidates
            if abs(o["y_bottom"] - c["y_bottom"]) <= 10 and abs(o["w"] - c["w"]) <= 20
        ]
        if len(grp) > len(best_group):
            best_group = grp

    if len(best_group) < 3:
        return None

    best_group.sort(key=lambda b: b["x"])
    max_h = max(b["h"] for b in best_group)
    bars_out = []
    for b in best_group:
        bx_mid = b["x"] + b["w"] / 2.0
        below = [
            it for it in ocr_items
            if it["y0"] >= b["y_bottom"] - 5 and abs(it["cx"] - bx_mid) <= max(b["w"], 45)
        ]
        below.sort(key=lambda it: abs(it["cy"] - b["y_bottom"]))
        x_label = below[0]["text"] if below else "?"

        above = [
            it for it in ocr_items
            if it["y1"] <= b["y"] + 8 and b["y"] - it["y1"] <= 40 and abs(it["cx"] - bx_mid) <= max(b["w"], 45)
        ]
        above.sort(key=lambda it: abs(b["y"] - it["y1"]))
        val_label = above[0]["text"] if above else ""

        bars_out.append({
            "x_label": x_label,
            "value_label": val_label,
            "height_px": b["h"],
            "rel_pct": round(100.0 * b["h"] / max_h, 1),
            "color": b["color"],
        })
    return {"bar_count": len(bars_out), "bars": bars_out}


def _detect_diagram(img_bgr: np.ndarray, ocr_items: list[dict]) -> dict | None:
    H, W = img_bgr.shape[:2]
    fg = _foreground_mask(img_bgr, thresh=14)
    boxes_mask = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    contours, _ = cv2.findContours(boxes_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w < 50 or h < 35 or w > 0.5 * W or h > 0.5 * H:
            continue
        if cv2.contourArea(cnt) / (w * h) < 0.75:
            continue
        inside = [
            it["text"] for it in ocr_items
            if x <= it["cx"] <= x + w and y <= it["cy"] <= y + h
        ]
        if not inside:
            continue
        med = np.median(img_bgr[y + 4:y + h - 4, x + 4:x + w - 4].reshape(-1, 3), axis=0).astype(np.uint8)
        boxes.append({
            "id": len(boxes) + 1,
            "label": " ".join(inside),
            "x": x, "y": y, "w": w, "h": h,
            "color": classify_bgr_color(med),
        })

    if len(boxes) < 2:
        return None

    conn_mask = fg.copy()
    for b in boxes:
        cv2.rectangle(conn_mask, (b["x"] - 3, b["y"] - 3), (b["x"] + b["w"] + 3, b["y"] + b["h"] + 3), 0, -1)

    connections = []
    seen_pairs = set()

    def nearest_box(px, py, max_dist=35):
        best, best_d = None, max_dist
        for b in boxes:
            dx = max(b["x"] - px, 0, px - (b["x"] + b["w"]))
            dy = max(b["y"] - py, 0, py - (b["y"] + b["h"]))
            d = (dx * dx + dy * dy) ** 0.5
            if d < best_d:
                best, best_d = b, d
        return best

    lines = cv2.HoughLinesP(conn_mask, 1, np.pi / 180, threshold=20, minLineLength=18, maxLineGap=10)
    if lines is not None:
        for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
            b1 = nearest_box(x1, y1)
            b2 = nearest_box(x2, y2)
            if not b1 or not b2 or b1["id"] == b2["id"]:
                continue

            def tip_mass(px, py):
                patch = conn_mask[max(0, py - 8):min(H, py + 8), max(0, px - 8):min(W, px + 8)]
                return int(np.sum(patch > 0))

            m1, m2 = tip_mass(x1, y1), tip_mass(x2, y2)
            src, dst = (b1, b2) if m2 >= m1 else (b2, b1)
            pair = (src["id"], dst["id"])
            if pair not in seen_pairs:
                seen_pairs.add(pair)
                connections.append(f"{src['label']} -> {dst['label']}")

    return {"boxes": boxes, "connections": connections}


def analyze_visuals(img_bgr: np.ndarray, ocr_items: list[dict]) -> dict:
    """Run lightweight OpenCV layout, color, chart, and diagram heuristics in memory."""
    layout = _detect_layout_and_colors(img_bgr, ocr_items)
    chart = _detect_bar_chart(img_bgr, ocr_items)
    diagram = _detect_diagram(img_bgr, ocr_items)
    return {"layout": layout, "chart": chart, "diagram": diagram}


def _ocr_clarity(score: float) -> str:
    if score >= 0.85:
        return "clear"
    if score >= 0.70:
        return "moderate"
    return "low-confidence"


def build_structured_context(
    ocr_items: list[dict],
    visual: dict | None,
    max_chars: int,
    vlm_caption: str = "",
) -> str:
    """Format OCR coordinates, OpenCV heuristics, evidence notes, and Florence-2 caption."""
    low_conf = sum(1 for it in ocr_items if it["score"] < 0.70)
    lines = ["[EVIDENCE SUMMARY]"]
    if not ocr_items:
        lines.append("- OCR: no readable text detected.")
    else:
        lines.append(
            f"- OCR: {len(ocr_items)} text regions ({low_conf} low-confidence/blurry)."
        )

    notes = []
    if visual and visual.get("chart"):
        bars = visual["chart"].get("bars") or []
        missing_vals = sum(1 for b in bars if not b.get("value_label"))
        if missing_vals:
            notes.append(
                f"Chart has {len(bars)} bars, but {missing_vals} lack readable numeric value labels."
            )
    if visual and visual.get("diagram"):
        boxes = visual["diagram"].get("boxes") or []
        conns = visual["diagram"].get("connections") or []
        if len(boxes) >= 2 and len(conns) < len(boxes) - 1:
            notes.append(
                f"Diagram has {len(boxes)} boxes and {len(conns)} detected connectors; some arrows may be unclear."
            )
    if vlm_caption and vlm_caption.strip():
        notes.append("Florence-2 caption is model-generated and unverified; cross-check against OCR and OpenCV.")
    if notes:
        lines.append("- Source notes: " + " ".join(notes))

    lines.append("\n[OCR TEXT WITH COORDINATES (Primary for exact text)]")
    for it in ocr_items:
        clarity = _ocr_clarity(it["score"])
        lines.append(f"- ({it['x0']},{it['y0']}) \"{it['text']}\" [{clarity}]")

    if visual:
        lines.append("\n[HEURISTIC VISUAL OBSERVATIONS (OpenCV - approximate)]")
        z = visual["layout"]["zones"]
        if z["top_bar"]:
            lines.append("Top bar: " + " | ".join(f"\"{it['text']}\" [bg:{it['bg_color']}]" for it in z["top_bar"]))
        if z["left_region"]:
            lines.append("Left region: " + " | ".join(f"\"{it['text']}\" [bg:{it['bg_color']}]" for it in z["left_region"]))
        if z["main_area"]:
            lines.append("Main area: " + " | ".join(f"\"{it['text']}\" [bg:{it['bg_color']}]" for it in z["main_area"]))
        if z["bottom_bar"]:
            lines.append("Bottom bar: " + " | ".join(f"\"{it['text']}\" [bg:{it['bg_color']}]" for it in z["bottom_bar"]))

        if visual["layout"]["colored_regions"]:
            lines.append("Saturated color regions: " + "; ".join(
                f"{r['color']} rect {r['rect']} text={r['texts']}" for r in visual["layout"]["colored_regions"]
            ))

        if visual["chart"]:
            chart = visual["chart"]
            lines.append(f"Possible vertical bar chart ({chart['bar_count']} aligned bars):")
            for b in chart["bars"]:
                lines.append(
                    f"  - x_label={b['x_label']}, value_label={b['value_label'] or 'MISSING'}, "
                    f"rel_height={b['rel_pct']}% ({b['height_px']}px), color={b['color']}"
                )

        if visual["diagram"]:
            diagram = visual["diagram"]
            lines.append(
                f"Possible diagram ({len(diagram['boxes'])} boxes, "
                f"{len(diagram['connections'])} directed connectors):"
            )
            for b in diagram["boxes"]:
                lines.append(f"  - Box {b['id']}: \"{b['label']}\" [color={b['color']}]")
            for c in diagram["connections"]:
                lines.append(f"  - Connector: {c}")

    if vlm_caption and vlm_caption.strip():
        lines.append("\n[MODEL-GENERATED VISUAL OBSERVATIONS (Florence-2 - approximate, not verified facts)]")
        lines.append(vlm_caption.strip())

    return "\n".join(lines)[:max_chars]
