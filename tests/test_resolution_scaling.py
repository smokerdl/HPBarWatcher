from pathlib import Path

from app.config.settings import AppSettings, load_settings, save_settings, scaled_bar_width


def test_scaled_width_matches_original_resolution():
    assert scaled_bar_width(82, 1920, 1920) == 82


def test_scaled_width_scales_down_for_lower_resolution():
    assert scaled_bar_width(82, 1920, 1600) == 68


def test_scaled_width_scales_up_and_returns_to_baseline():
    assert scaled_bar_width(82, 1600, 1920) == 98
    assert scaled_bar_width(82, 1600, 1600) == 82


def test_scaled_width_clamps_to_supported_range():
    assert scaled_bar_width(82, 1920, 320) == 40
    assert scaled_bar_width(82, 1920, 7680) == 240


def test_calibration_resolution_round_trips(tmp_path: Path):
    settings_file = tmp_path / "settings.json"
    settings = AppSettings(
        bar_width_px=82,
        calibration_screen_width=1920,
        calibration_screen_height=1080,
    )
    save_settings(settings, settings_file)
    loaded = load_settings(settings_file)

    assert loaded.bar_width_px == 82
    assert loaded.calibration_screen_width == 1920
    assert loaded.calibration_screen_height == 1080


def test_legacy_settings_use_standard_reference_resolution(tmp_path: Path):
    settings_file = tmp_path / "settings.json"
    settings_file.write_text('{"bar_width_px": 82}', encoding="utf-8")

    loaded = load_settings(settings_file)

    assert loaded.bar_width_px == 82
    assert loaded.calibration_screen_width == 1920
    assert loaded.calibration_screen_height == 1080
