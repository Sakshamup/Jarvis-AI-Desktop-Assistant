"""Shared dataset (12 in-memory images), ground truth, and resource monitoring for Stage 7A-2."""

import os
import time
from pathlib import Path

import psutil
from PIL import Image, ImageDraw, ImageFont

BENCH_DIR = Path(__file__).resolve().parent
CACHE_DIR = BENCH_DIR / "model_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def get_ram_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)


def get_sys_ram() -> dict:
    vm = psutil.virtual_memory()
    return {
        "used_gb": round(vm.used / (1024**3), 2),
        "available_gb": round(vm.available / (1024**3), 2),
        "percent": round(vm.percent, 1),
    }


def check_memory_safety(min_free_gb: float = 0.6) -> None:
    vm = psutil.virtual_memory()
    avail_gb = vm.available / (1024**3)
    if avail_gb < min_free_gb:
        raise MemoryError(
            f"Aborting benchmark for system safety: only {avail_gb:.2f} GB RAM available "
            f"({vm.percent:.1f}% used)."
        )


def _font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


# ---------------- Category A: Photographs / Realistic Still-Life Scenes ----------------

def _make_desk_scene() -> Image.Image:
    img = Image.new("RGB", (640, 420), "#e2e8f0")
    d = ImageDraw.Draw(img)
    # Wall & wooden desk
    d.rectangle([0, 0, 640, 260], fill="#cbd5e1")
    d.rectangle([0, 260, 640, 420], fill="#92400e")
    # Red coffee mug on left
    d.rectangle([65, 220, 145, 310], fill="#dc2626", outline="#7f1d1d", width=3)
    d.arc([135, 235, 170, 290], start=-90, end=90, fill="#dc2626", width=6)
    d.ellipse([65, 212, 145, 228], fill="#451a03", outline="#7f1d1d", width=2)
    # Silver laptop in center
    d.polygon([(220, 140), (420, 140), (410, 270), (230, 270)], fill="#334155", outline="#94a3b8")
    d.rectangle([235, 152, 405, 255], fill="#38bdf8")
    d.polygon([(225, 270), (415, 270), (445, 330), (195, 330)], fill="#cbd5e1", outline="#64748b")
    # Green plant on right
    d.polygon([(500, 255), (565, 255), (552, 320), (513, 320)], fill="#b45309", outline="#78350f")
    for cx, cy, r in [(532, 225, 28), (510, 235, 20), (555, 235, 20), (532, 195, 22)]:
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill="#16a34a", outline="#14532d")
    return img


def _make_fruit_table() -> Image.Image:
    img = Image.new("RGB", (640, 420), "#f8fafc")
    d = ImageDraw.Draw(img)
    d.rectangle([0, 250, 640, 420], fill="#e2e8f0")
    # Yellow banana (left)
    d.arc([60, 210, 210, 330], start=20, end=170, fill="#eab308", width=24)
    # Red apple (center)
    d.ellipse([275, 210, 365, 300], fill="#ef4444", outline="#991b1b", width=3)
    d.line([(320, 210), (325, 185)], fill="#78350f", width=4)
    d.ellipse([325, 185, 350, 202], fill="#22c55e")
    # Blue bowl (right)
    d.pieslice([440, 200, 580, 320], start=0, end=180, fill="#2563eb", outline="#1e3a8a", width=3)
    d.ellipse([440, 245, 580, 275], fill="#1d4ed8", outline="#1e3a8a", width=2)
    return img


def _make_living_room() -> Image.Image:
    img = Image.new("RGB", (640, 420), "#fefce8")
    d = ImageDraw.Draw(img)
    d.rectangle([0, 300, 640, 420], fill="#d6d3d1")  # floor
    # Brown side table + yellow lamp (left)
    d.rectangle([50, 250, 140, 330], fill="#78350f")
    d.rectangle([88, 205, 102, 250], fill="#52525b")
    d.polygon([(65, 205), (125, 205), (112, 150), (78, 150)], fill="#facc15", outline="#ca8a04")
    # Blue sofa (center)
    d.rounded_rectangle([185, 190, 455, 320], radius=14, fill="#2563eb", outline="#1e40af", width=3)
    d.rectangle([185, 260, 455, 320], fill="#1d4ed8", outline="#1e3a8a", width=2)
    # Black cat (right)
    d.ellipse([505, 265, 565, 335], fill="#18181b")
    d.ellipse([515, 225, 555, 265], fill="#18181b")
    d.polygon([(517, 232), (523, 210), (532, 228)], fill="#18181b")
    d.polygon([(538, 228), (547, 210), (553, 232)], fill="#18181b")
    d.ellipse([524, 240, 530, 246], fill="#fde047")
    d.ellipse([540, 240, 546, 246], fill="#fde047")
    return img


# ---------------- Category B: Illustrations ----------------

def _make_water_cycle() -> Image.Image:
    img = Image.new("RGB", (640, 420), "#e0f2fe")
    d = ImageDraw.Draw(img)
    f = _font(16)
    # Yellow sun (top-left)
    d.ellipse([45, 35, 135, 125], fill="#facc15", outline="#eab308", width=3)
    d.text((75, 132), "Sun", fill="#0f172a", font=f)
    # Blue ocean (bottom)
    d.rectangle([0, 320, 640, 420], fill="#0284c7")
    d.text((280, 360), "Ocean", fill="#ffffff", font=f)
    # Upward evaporation arrows
    for x in (170, 220):
        d.line([(x, 310), (x, 190)], fill="#0369a1", width=4)
        d.polygon([(x, 180), (x - 8, 196), (x + 8, 196)], fill="#0369a1")
    d.text((135, 245), "Evaporation", fill="#0c4a6e", font=f)
    # Gray cloud (top-right)
    for cx, cy, r in [(430, 95, 36), (470, 80, 42), (515, 95, 34), (472, 110, 34)]:
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill="#94a3b8")
    d.text((450, 72), "Cloud", fill="#0f172a", font=f)
    # Raindrops
    for rx in (430, 465, 500):
        for ry in (165, 220, 270):
            d.ellipse([rx, ry, rx + 10, ry + 18], fill="#2563eb")
    d.text((525, 215), "Rain", fill="#1e3a8a", font=f)
    return img


def _make_bar_infographic() -> Image.Image:
    img = Image.new("RGB", (640, 420), "#ffffff")
    d = ImageDraw.Draw(img)
    f_t, f_l = _font(20), _font(15)
    d.text((210, 20), "Quarterly Users (K)", fill="#0f172a", font=f_t)
    d.line([(80, 70), (80, 350), (580, 350)], fill="#334155", width=3)
    bars = [("Q1", 25, "#2563eb"), ("Q2", 50, "#2563eb"), ("Q3", 75, "#16a34a"), ("Q4", 100, "#16a34a")]
    for i, (lbl, val, col) in enumerate(bars):
        x0 = 120 + i * 115
        y0 = 350 - int(val * 2.4)
        d.rectangle([x0, y0, x0 + 70, 350], fill=col, outline="#1e293b", width=2)
        d.text((x0 + 22, y0 - 24), str(val), fill="#0f172a", font=f_l)
        d.text((x0 + 24, 362), lbl, fill="#0f172a", font=f_l)
    return img


def _make_traffic_light() -> Image.Image:
    img = Image.new("RGB", (640, 420), "#f1f5f9")
    d = ImageDraw.Draw(img)
    f = _font(22)
    d.rounded_rectangle([250, 40, 390, 360], radius=24, fill="#1e293b", outline="#0f172a", width=4)
    d.ellipse([280, 65, 360, 145], fill="#ef4444", outline="#ffffff", width=3)   # Red ON
    d.ellipse([280, 160, 360, 240], fill="#475569")  # Yellow OFF
    d.ellipse([280, 255, 360, 335], fill="#475569")  # Green OFF
    d.text((290, 372), "STOP", fill="#dc2626", font=f)
    return img


# ---------------- Category C: Icons and UI Elements ----------------

def _make_ui_settings() -> Image.Image:
    img = Image.new("RGB", (640, 420), "#f8fafc")
    d = ImageDraw.Draw(img)
    f = _font(18)
    d.rounded_rectangle([120, 120, 520, 300], radius=18, fill="#ffffff", outline="#cbd5e1", width=3)
    # Blue gear icon on left
    cx, cy = 200, 210
    for angle_rect in [(cx - 42, cy - 8, cx + 42, cy + 8), (cx - 8, cy - 42, cx + 8, cy + 42)]:
        d.rectangle(angle_rect, fill="#2563eb")
    d.ellipse([cx - 30, cy - 30, cx + 30, cy + 30], fill="#2563eb")
    d.ellipse([cx - 14, cy - 14, cx + 14, cy + 14], fill="#ffffff")
    d.text((260, 198), "Settings", fill="#0f172a", font=f)
    # Green ON toggle switch on right
    d.rounded_rectangle([395, 190, 485, 232], radius=21, fill="#16a34a")
    d.ellipse([447, 194, 481, 228], fill="#ffffff")
    d.text((425, 242), "ON", fill="#15803d", font=_font(14))
    return img


def _make_ui_delete() -> Image.Image:
    img = Image.new("RGB", (640, 420), "#0f172a")
    d = ImageDraw.Draw(img)
    f = _font(18)
    # Red Delete button with trash can icon
    d.rounded_rectangle([130, 165, 310, 245], radius=12, fill="#dc2626")
    # Trash can icon
    d.rectangle([155, 185, 185, 225], fill="#ffffff")
    d.rectangle([150, 178, 190, 184], fill="#ffffff")
    d.rectangle([164, 173, 176, 178], fill="#ffffff")
    d.text((205, 195), "Delete", fill="#ffffff", font=f)
    # Gray disabled Cancel button
    d.rounded_rectangle([350, 165, 500, 245], radius=12, fill="#475569")
    d.text((392, 195), "Cancel", fill="#cbd5e1", font=f)
    return img


def _make_ui_browser_bar() -> Image.Image:
    img = Image.new("RGB", (640, 420), "#e2e8f0")
    d = ImageDraw.Draw(img)
    f = _font(18)
    d.rounded_rectangle([60, 165, 580, 245], radius=22, fill="#ffffff", outline="#94a3b8", width=3)
    # Green padlock icon on left
    d.rectangle([90, 198, 118, 224], fill="#16a34a")
    d.arc([94, 180, 114, 204], start=180, end=0, fill="#16a34a", width=4)
    d.text((140, 195), "https://example.com", fill="#0f172a", font=f)
    # Blue magnifying glass search icon on right
    d.ellipse([522, 184, 550, 212], outline="#2563eb", width=4)
    d.line([(546, 208), (562, 224)], fill="#2563eb", width=5)
    return img


# ---------------- Category D: Diagrams ----------------

def _arrow(d: ImageDraw.ImageDraw, x0: int, y0: int, x1: int, y1: int) -> None:
    d.line([(x0, y0), (x1, y1)], fill="#334155", width=3)
    if x1 > x0:
        d.polygon([(x1, y1), (x1 - 10, y1 - 6), (x1 - 10, y1 + 6)], fill="#334155")
    elif y1 > y0:
        d.polygon([(x1, y1), (x1 - 6, y1 - 10), (x1 + 6, y1 - 10)], fill="#334155")


def _make_diag_auth() -> Image.Image:
    img = Image.new("RGB", (640, 420), "#f8fafc")
    d = ImageDraw.Draw(img)
    f = _font(15)
    d.text((220, 35), "User Login Flowchart", fill="#0f172a", font=_font(20))
    nodes = [(35, "User"), (185, "Login"), (335, "Verify"), (485, "Dashboard")]
    for i, (x, lbl) in enumerate(nodes):
        d.rounded_rectangle([x, 175, x + 115, 235], radius=10, fill="#dbeafe", outline="#1d4ed8", width=2)
        d.text((x + 20, 196), lbl, fill="#0f172a", font=f)
        if i < len(nodes) - 1:
            _arrow(d, x + 115, 205, nodes[i + 1][0], 205)
    return img


def _make_diag_arch() -> Image.Image:
    img = Image.new("RGB", (640, 420), "#ffffff")
    d = ImageDraw.Draw(img)
    f = _font(16)
    d.text((190, 30), "Web App Architecture", fill="#0f172a", font=_font(20))
    boxes = [
        (45, 170, 185, 240, "Browser", "#dbeafe", "#1d4ed8"),
        (250, 170, 390, 240, "FastAPI", "#dcfce7", "#15803d"),
        (455, 170, 595, 240, "Database", "#fef3c7", "#b45309"),
    ]
    for x0, y0, x1, y1, lbl, fill, brd in boxes:
        d.rounded_rectangle([x0, y0, x1, y1], radius=10, fill=fill, outline=brd, width=2)
        d.text((x0 + 30, y0 + 25), lbl, fill="#0f172a", font=f)
    _arrow(d, 185, 205, 250, 205)
    _arrow(d, 390, 205, 455, 205)
    return img


def _make_diag_branch() -> Image.Image:
    img = Image.new("RGB", (640, 420), "#f8fafc")
    d = ImageDraw.Draw(img)
    f = _font(15)
    d.rounded_rectangle([250, 35, 390, 90], radius=10, fill="#dbeafe", outline="#1d4ed8", width=2)
    d.text((295, 53), "Start", fill="#0f172a", font=f)
    _arrow(d, 320, 90, 320, 145)
    d.rounded_rectangle([250, 145, 390, 205], radius=10, fill="#fef3c7", outline="#b45309", width=2)
    d.text((292, 166), "Valid?", fill="#0f172a", font=f)
    # Left branch: Yes -> Save (green)
    d.line([(250, 175), (150, 175)], fill="#334155", width=3)
    _arrow(d, 150, 175, 150, 270)
    d.text((175, 150), "Yes", fill="#15803d", font=f)
    d.rounded_rectangle([85, 270, 215, 330], radius=10, fill="#dcfce7", outline="#15803d", width=2)
    d.text((128, 290), "Save", fill="#0f172a", font=f)
    # Right branch: No -> Error (red)
    d.line([(390, 175), (490, 175)], fill="#334155", width=3)
    _arrow(d, 490, 175, 490, 270)
    d.text((425, 150), "No", fill="#dc2626", font=f)
    d.rounded_rectangle([425, 270, 555, 330], radius=10, fill="#fee2e2", outline="#dc2626", width=2)
    d.text((468, 290), "Error", fill="#0f172a", font=f)
    return img


def get_dataset() -> list[dict]:
    """Return all 12 benchmark items with generators, questions, and ground truth."""
    return [
        {
            "id": "A1_desk_scene",
            "category": "A_Photographs",
            "builder": _make_desk_scene,
            "question": "Describe what objects are visible, their colors, and where each object is located.",
            "ground_truth": "A red coffee mug on the left, a silver/blue-screen laptop in the center, and a green potted plant on the right on a brown wooden desk.",
            "expected_keywords": ["mug", "cup", "red", "laptop", "left", "center", "middle", "plant", "green", "right"],
        },
        {
            "id": "A2_fruit_table",
            "category": "A_Photographs",
            "builder": _make_fruit_table,
            "question": "Identify the objects on the table, their colors, and their left-to-right order.",
            "ground_truth": "Left to right: a yellow banana on the left, a red apple in the center, and a blue bowl on the right.",
            "expected_keywords": ["banana", "yellow", "apple", "red", "bowl", "blue", "left", "right"],
        },
        {
            "id": "A3_living_room",
            "category": "A_Photographs",
            "builder": _make_living_room,
            "question": "Describe the main objects, their colors, and their spatial relationship.",
            "ground_truth": "A blue sofa in the center, a yellow lamp on a brown side table to the left, and a black cat on the floor to the right.",
            "expected_keywords": ["sofa", "couch", "blue", "lamp", "yellow", "cat", "black", "left", "right"],
        },
        {
            "id": "B1_water_cycle",
            "category": "B_Illustrations",
            "builder": _make_water_cycle,
            "question": "Explain this illustration, including the sun, ocean, cloud, arrows, and important colors.",
            "ground_truth": "A water cycle illustration: yellow sun at top-left, blue ocean at bottom, upward evaporation arrows to a gray cloud at top-right, and blue rain falling.",
            "expected_keywords": ["sun", "yellow", "ocean", "blue", "cloud", "gray", "grey", "rain", "evaporation"],
        },
        {
            "id": "B2_bar_infographic",
            "category": "B_Illustrations",
            "builder": _make_bar_infographic,
            "question": "Explain the chart trend, which quarter is highest, which is lowest, and the bar colors.",
            "ground_truth": "Upward trend from Q1 (25, blue) to Q2 (50, blue) to Q3 (75, green) to Q4 (100, green). Q4 is highest, Q1 is lowest.",
            "expected_keywords": ["q1", "q4", "25", "100", "blue", "green", "increas", "upward", "highest"],
        },
        {
            "id": "B3_traffic_light",
            "category": "B_Illustrations",
            "builder": _make_traffic_light,
            "question": "Describe this illustration, which light is active, its color, and what it means.",
            "ground_truth": "A black traffic light with the top red light illuminated (middle and bottom lights gray/off), with the word STOP.",
            "expected_keywords": ["traffic", "red", "top", "stop"],
        },
        {
            "id": "C1_ui_settings",
            "category": "C_Icons_UI",
            "builder": _make_ui_settings,
            "question": "Identify the visible icon, its color, the toggle state, and its likely function.",
            "ground_truth": "A blue gear/cog icon next to 'Settings' and a green toggle switch set to ON.",
            "expected_keywords": ["gear", "cog", "settings", "blue", "green", "on", "toggle", "switch"],
        },
        {
            "id": "C2_ui_delete",
            "category": "C_Icons_UI",
            "builder": _make_ui_delete,
            "question": "Identify the buttons, the icon, their colors, and their likely functions.",
            "ground_truth": "A red Delete button with a white trash can icon on the left, and a gray Cancel button on the right.",
            "expected_keywords": ["delete", "red", "trash", "bin", "cancel", "gray", "grey"],
        },
        {
            "id": "C3_ui_browser_bar",
            "category": "C_Icons_UI",
            "builder": _make_ui_browser_bar,
            "question": "Identify the two icons in this UI bar, their colors, and their likely functions.",
            "ground_truth": "A green padlock icon on the left (secure HTTPS) and a blue magnifying glass icon on the right (search) around https://example.com.",
            "expected_keywords": ["lock", "padlock", "green", "search", "magnifying", "blue", "example.com"],
        },
        {
            "id": "D1_diag_auth",
            "category": "D_Diagrams",
            "builder": _make_diag_auth,
            "question": "List the diagram components and explain the arrow flow from start to end.",
            "ground_truth": "Left-to-right flowchart: User -> Login -> Verify -> Dashboard.",
            "expected_keywords": ["user", "login", "verify", "dashboard"],
        },
        {
            "id": "D2_diag_arch",
            "category": "D_Diagrams",
            "builder": _make_diag_arch,
            "question": "Explain the architecture diagram, its boxes, colors, and arrow directions.",
            "ground_truth": "Browser (blue) -> FastAPI (green) -> Database (yellow/orange).",
            "expected_keywords": ["browser", "fastapi", "database", "blue", "green"],
        },
        {
            "id": "D3_diag_branch",
            "category": "D_Diagrams",
            "builder": _make_diag_branch,
            "question": "Explain the decision flow in this diagram, including Yes and No branches and colors.",
            "ground_truth": "Start -> Valid?. If Yes -> Save (green). If No -> Error (red).",
            "expected_keywords": ["start", "valid", "yes", "save", "green", "no", "error", "red"],
        },
    ]
