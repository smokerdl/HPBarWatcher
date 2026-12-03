"""Persistent user settings for HPBarWatcher."""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Region:
    x: int
    y: int
    width: int
    height: int

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "Region | None":
        if not data:
            return None
        try:
            region = cls(
                x=int(data["x"]),
                y=int(data["y"]),
                width=int(data["width"]),
                height=int(data["height"]),
            )
        except (KeyError, TypeError, ValueError):
            return None
        return region if region.width > 0 and region.height > 0 else None


@dataclass
class ResourceSettings:
    # First action keeps the original field names for settings.json compatibility.
    enabled: bool = True
    threshold: float = 30.0
    key: str = "1"
    scan_code: int = 0
    extended: bool = False
    modifier: str | None = None
    # Second action is opt-in and has its own threshold and physical key binding.
    second_enabled: bool = False
    second_threshold: float = 15.0
    second_key: str = "F1"
    second_scan_code: int = 0
    second_extended: bool = False
    second_modifier: str | None = None


@dataclass
class AppSettings:
    region: Region | None = None
    always_on_top: bool = False
    auto_actions_enabled: bool = False
    key_hold_ms: int = 50
    # Full inner width shared by HP, ES and Mana bars, in captured pixels.
    # The calibration resolution is kept separately so the width is never
    # overwritten by automatic scaling when the display resolution changes.
    bar_width_px: int = 82
    calibration_screen_width: int = 1920
    calibration_screen_height: int = 1080
    poll_interval_ms: int = 50
    hp: ResourceSettings = field(default_factory=lambda: ResourceSettings(True, 30.0, "1"))
    es: ResourceSettings = field(default_factory=lambda: ResourceSettings(True, 20.0, "3"))
    mana: ResourceSettings = field(default_factory=lambda: ResourceSettings(True, 50.0, "2"))


def settings_path() -> Path:
    base = os.environ.get("LOCALAPPDATA")
    root = Path(base) if base else Path.home() / ".config"
    return root / "HPBarWatcher" / "settings.json"


def load_settings(path: Path | None = None) -> AppSettings:
    target = path or settings_path()
    if not target.exists():
        return AppSettings()
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
        return AppSettings(
            region=Region.from_dict(data.get("region")),
            always_on_top=bool(data.get("always_on_top", False)),
            auto_actions_enabled=bool(data.get("auto_actions_enabled", False)),
            key_hold_ms=_bounded_int(data.get("key_hold_ms", 50), 20, 500, 50),
            bar_width_px=_bounded_int(data.get("bar_width_px", 82), 40, 240, 82),
            calibration_screen_width=_bounded_int(data.get("calibration_screen_width", 1920), 0, 32768, 0),
            calibration_screen_height=_bounded_int(data.get("calibration_screen_height", 1080), 0, 32768, 0),
            poll_interval_ms=_bounded_int(data.get("poll_interval_ms", 50), 33, 250, 50),
            hp=_resource_from_dict(data.get("hp"), ResourceSettings(True, 30.0, "1")),
            es=_resource_from_dict(data.get("es"), ResourceSettings(True, 20.0, "3")),
            mana=_resource_from_dict(data.get("mana"), ResourceSettings(True, 50.0, "2")),
        )
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return AppSettings()


def save_settings(settings: AppSettings, path: Path | None = None) -> Path:
    target = path or settings_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = asdict(settings)
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return target


def scaled_bar_width(base_width: int, base_screen_width: int, current_screen_width: int) -> int:
    """Scale a calibrated bar width proportionally to display width."""
    if base_screen_width <= 0 or current_screen_width <= 0:
        return max(40, min(240, int(base_width)))
    scaled = round(int(base_width) * current_screen_width / base_screen_width)
    return max(40, min(240, scaled))


def _bounded_int(value: Any, minimum: int, maximum: int, fallback: int) -> int:
    try:
        return max(minimum, min(maximum, int(value)))
    except (TypeError, ValueError):
        return fallback


def _bounded_percent(value: Any, fallback: float) -> float:
    try:
        return max(0.0, min(100.0, float(value)))
    except (TypeError, ValueError):
        return fallback


def _key_modifier(
    data: dict[str, Any], key_field: str, modifier_field: str, fallback_key: str
) -> tuple[str, str | None]:
    key = str(data.get(key_field, fallback_key)).strip()[:20] or fallback_key
    modifier_value = str(data.get(modifier_field, "")).strip().lower()
    modifier = modifier_value if modifier_value in ("ctrl", "shift") else None

    # Display labels include the modifier (for example, Shift+Q), while
    # settings persist the physical key and modifier as separate fields.
    if modifier is None and "+" in key:
        prefix, primary = key.split("+", 1)
        if prefix.strip().lower() in ("ctrl", "shift"):
            modifier = prefix.strip().lower()
            key = primary.strip() or fallback_key
    return key, modifier


def _resource_from_dict(data: Any, fallback: ResourceSettings) -> ResourceSettings:
    if not isinstance(data, dict):
        return fallback

    threshold = _bounded_percent(data.get("threshold", fallback.threshold), fallback.threshold)
    key, modifier = _key_modifier(data, "key", "modifier", fallback.key)
    scan_code = _bounded_int(data.get("scan_code", 0), 0, 0xFF, 0)

    second_threshold = _bounded_percent(
        data.get("second_threshold", 15.0), 15.0
    )
    second_key, second_modifier = _key_modifier(
        data, "second_key", "second_modifier", "F1"
    )
    second_scan_code = _bounded_int(data.get("second_scan_code", 0), 0, 0xFF, 0)

    return ResourceSettings(
        enabled=bool(data.get("enabled", fallback.enabled)),
        threshold=threshold,
        key=key,
        scan_code=scan_code,
        extended=bool(data.get("extended", False)),
        modifier=modifier,
        second_enabled=bool(data.get("second_enabled", False)),
        second_threshold=second_threshold,
        second_key=second_key,
        second_scan_code=second_scan_code,
        second_extended=bool(data.get("second_extended", False)),
        second_modifier=second_modifier,
    )
