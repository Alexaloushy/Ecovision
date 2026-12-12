"""Single source of truth for Ecovision waste categories, colours and confidence thresholds.

Everything that needs to know about classes (server, tracker, frontend, training and audit
scripts) imports from here, so adding or retuning a category only touches this file.
"""

from __future__ import annotations

import os

# Training class order. Class id = index. The 2-class model uses the first two (0 Plastic, 1 Paper),
# so the 5-class dataset keeps the same ids for those and adds the rest after them.
CATEGORIES: list[str] = ["Plastic", "Paper", "Glass", "Metal", "Organic"]

# Display colours (hex), shared by the frontend (via /api/config) and the OpenCV preview.
CATEGORY_COLORS: dict[str, str] = {
    "Plastic": "#eab308",  # yellow
    "Paper": "#3b82f6",    # blue
    "Glass": "#06b6d4",    # cyan
    "Metal": "#8b5cf6",    # purple
    "Organic": "#10b981",  # green
}
UNKNOWN_COLOR = "#94a3b8"

# Raw model class names (lower-case) that map onto a category. Lets third-party models such as
# yolov8-waste.pt (12 classes) report into the same 5 categories.
CLASS_ALIASES: dict[str, str] = {
    "plastic": "Plastic",
    "paper": "Paper",
    "cardboard": "Paper",
    "glass": "Glass",
    "brown-glass": "Glass",
    "green-glass": "Glass",
    "white-glass": "Glass",
    "metal": "Metal",
    "organic": "Organic",
    "biological": "Organic",
    "biodegradable": "Organic",
}

# Confidence handling: the UI slider sets one base threshold for every class, and a category listed
# here never goes below its own floor. Plastic has a floor because it false-triggers on clothing.
DEFAULT_BASE_CONF = 0.35
DEFAULT_MIN_CONF: dict[str, float] = {"Plastic": 0.42}

DEFAULT_ACTIVE = ["Paper", "Plastic"]

# Person guard (COCO yolov8n): drops Plastic boxes that sit on a person, unless a bottle/cup is there.
GUARD_WEIGHTS = "yolov8n.pt"
GUARD_IMGSZ = 320
GUARD_CATEGORIES = {"Plastic"}       # categories the guard is allowed to remove
GUARD_PERSON_CONF = 0.35             # COCO person (class 0)
GUARD_CONTAINER_CONF = 0.30          # COCO bottle (39) or cup (41)
GUARD_CONTAINER_IOU = 0.25           # box this close to a bottle/cup is kept
GUARD_PERSON_IOU = 0.20              # any of these three means "on a person"
GUARD_PERSON_INSIDE = 0.45           # fraction of the box inside the person box
                                     # (third test: box centre inside the person box)
GUARD_SAME_OBJECT_IOU = 0.70         # a "person" box this close to the Plastic box is the same object
                                     # (yolov8n at 320 calls close-up bottles "person"), so ignore it


def to_category(class_name: str) -> str | None:
    """Map a raw model class name to one of CATEGORIES, or None if it is not a waste class."""
    key = class_name.strip().lower()
    if key in CLASS_ALIASES:
        return CLASS_ALIASES[key]
    for cat in CATEGORIES:
        if cat.lower() == key:
            return cat
    return None


def hex_to_bgr(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) for i in (0, 2, 4))
    return (b, g, r)


def _env_float(name: str) -> float | None:
    raw = os.getenv(name)
    return float(raw) if raw not in (None, "") else None


def base_conf_from_env() -> float:
    """ECOVISION_PAPER_CONF (legacy name, wins as before), then ECOVISION_CONF, else the default."""
    for name in ("ECOVISION_PAPER_CONF", "ECOVISION_CONF"):
        value = _env_float(name)
        if value is not None:
            return value
    return DEFAULT_BASE_CONF


def min_conf_from_env() -> dict[str, float]:
    """Per-category floors. ECOVISION_<CATEGORY>_CONF overrides (Paper's is the base, not a floor)."""
    floors = dict(DEFAULT_MIN_CONF)
    for cat in CATEGORIES:
        if cat == "Paper":
            continue
        value = _env_float(f"ECOVISION_{cat.upper()}_CONF")
        if value is not None:
            floors[cat] = value
    return floors


def active_from_env() -> list[str]:
    raw = os.getenv("ECOVISION_CATEGORIES")
    if not raw:
        return list(DEFAULT_ACTIVE)
    if raw.strip().lower() == "all":
        return list(CATEGORIES)
    return [c.strip() for c in raw.split(",") if c.strip()]
