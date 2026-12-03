"""Main diagnostic window."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, QTimer, QRect
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QProgressBar,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from app.automation.keyboard_input import (
    KeyBinding, KeyboardSender, default_binding_for_label, label_for_binding,
)
from app.automation.trigger_manager import DualThresholdTrigger
from app.config.settings import (
    Region, ResourceSettings, load_settings, save_settings, scaled_bar_width,
)
from app.ui.key_capture import KeyCaptureButton
from app.vision.bar_detector import BarDetector, ResourceReadout
from app.vision.screen_capture import ScreenCapture
from app.ui.region_selector import RegionSelector


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("HPBarWatcher — диагностика")
        self.setMinimumSize(720, 900)
        self.settings = load_settings()
        self.capture: ScreenCapture | None = None
        self.detector = BarDetector(self.settings.bar_width_px)
        self._selector: RegionSelector | None = None
        self.triggers = {name: DualThresholdTrigger() for name in ("hp", "es", "mana")}
        self.keyboard: KeyboardSender | None = None
        self.keyboard_error: str | None = None
        try:
            self.keyboard = KeyboardSender()
        except (OSError, AttributeError) as exc:
            self.keyboard_error = str(exc)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._poll_screen)
        self._build_ui()
        self._load_controls()
        self._set_idle_status()

    def _build_ui(self) -> None:
        root = QWidget(self)
        layout = QVBoxLayout(root)

        title = QLabel("HPBarWatcher")
        title.setStyleSheet("font-size: 22px; font-weight: 700;")
        subtitle = QLabel("Отслеживание HP, энергощита и маны · реакция на пороги")
        subtitle.setStyleSheet("color: #777;")
        layout.addWidget(title)
        layout.addWidget(subtitle)

        window_options = QHBoxLayout()
        self.always_on_top_check = QCheckBox("Поверх остальных окон")
        self.always_on_top_check.setToolTip(
            "Закрепить HPBarWatcher поверх окна игры и других приложений."
        )
        window_options.addWidget(self.always_on_top_check)
        window_options.addStretch(1)
        layout.addLayout(window_options)

        region_box = QGroupBox("Область наблюдения")
        region_layout = QHBoxLayout(region_box)
        self.region_label = QLabel("Не выбрана")
        self.region_label.setWordWrap(True)
        self.select_button = QPushButton("Выбрать область…")
        self.select_button.clicked.connect(self._select_region)
        region_layout.addWidget(self.region_label, 1)
        region_layout.addWidget(self.select_button)
        layout.addWidget(region_box)

        settings_box = QGroupBox("Настройки ресурсов")
        grid = QGridLayout(settings_box)
        grid.setContentsMargins(12, 10, 12, 10)
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(8)
        for column, width in enumerate((100, 82, 70, 110, 65, 125)):
            grid.setColumnMinimumWidth(column, width)
        grid.setColumnStretch(5, 1)
        settings_box.setMinimumWidth(690)

        ResourceControls = tuple[
            QCheckBox, QDoubleSpinBox, KeyCaptureButton,
            QCheckBox, QDoubleSpinBox, KeyCaptureButton,
        ]
        self.resource_controls: dict[str, ResourceControls] = {}
        for resource_index, (key, label, default_threshold, default_key) in enumerate((
            ("hp", "HP", 30.0, "1"),
            ("es", "Энергощит", 20.0, "3"),
            ("mana", "Мана", 50.0, "2"),
        )):
            first_row = resource_index * 2
            resource_label = QLabel(label)
            resource_label.setMinimumWidth(100)
            resource_label.setAlignment(
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
            )

            enabled = QCheckBox("Вкл.")
            enabled.setMinimumHeight(28)
            second_enabled = QCheckBox("Вкл. 2")
            second_enabled.setMinimumHeight(28)
            second_enabled.setToolTip("Разрешить второе независимое действие для этого ресурса.")

            threshold_label = QLabel("Порог 1:")
            second_threshold_label = QLabel("Порог 2:")
            for item in (threshold_label, second_threshold_label):
                item.setAlignment(
                    Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
                )

            threshold = QDoubleSpinBox()
            second_threshold = QDoubleSpinBox()
            for spin in (threshold, second_threshold):
                spin.setRange(0.0, 100.0)
                spin.setDecimals(1)
                spin.setSuffix(" %")
                spin.setFixedSize(110, 28)

            key_label = QLabel("Клав. 1:")
            second_key_label = QLabel("Клав. 2:")
            for item in (key_label, second_key_label):
                item.setAlignment(
                    Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
                )
            key_button = KeyCaptureButton(default_key)
            second_key_button = KeyCaptureButton("F1")
            key_button.setMinimumHeight(28)
            second_key_button.setMinimumHeight(28)

            grid.addWidget(resource_label, first_row, 0, 2, 1)
            grid.addWidget(enabled, first_row, 1)
            grid.addWidget(threshold_label, first_row, 2)
            grid.addWidget(threshold, first_row, 3)
            grid.addWidget(key_label, first_row, 4)
            grid.addWidget(
                key_button, first_row, 5, alignment=Qt.AlignmentFlag.AlignLeft
            )

            grid.addWidget(second_enabled, first_row + 1, 1)
            grid.addWidget(second_threshold_label, first_row + 1, 2)
            grid.addWidget(second_threshold, first_row + 1, 3)
            grid.addWidget(second_key_label, first_row + 1, 4)
            grid.addWidget(
                second_key_button, first_row + 1, 5,
                alignment=Qt.AlignmentFlag.AlignLeft,
            )
            grid.setRowMinimumHeight(first_row, 34)
            grid.setRowMinimumHeight(first_row + 1, 34)

            self.resource_controls[key] = (
                enabled, threshold, key_button,
                second_enabled, second_threshold, second_key_button,
            )
            key_button.binding_changed.connect(
                lambda label, scan, ext, modifier, resource=key: self._on_key_binding_changed(
                    resource, label, scan, ext, modifier, action=1
                )
            )
            second_key_button.binding_changed.connect(
                lambda label, scan, ext, modifier, resource=key: self._on_key_binding_changed(
                    resource, label, scan, ext, modifier, action=2
                )
            )
        layout.addWidget(settings_box)

        action_box = QGroupBox("Автоматическое нажатие")
        action_layout = QHBoxLayout(action_box)
        self.auto_actions_check = QCheckBox("Включить автонажатия")
        self.auto_actions_check.setToolTip(
            "Клавиши отправляются при обнаруженном HP-баре, если HPBarWatcher не является активным окном. Пока отдельный процесс игры не задан, держи игру на переднем плане."
        )
        self.hold_duration_spin = QSpinBox()
        self.hold_duration_spin.setRange(20, 500)
        self.hold_duration_spin.setSuffix(" мс")
        self.hold_duration_spin.setFixedWidth(100)
        action_layout.addWidget(self.auto_actions_check)
        action_layout.addStretch(1)
        action_layout.addWidget(QLabel("Длительность нажатия:"))
        action_layout.addWidget(self.hold_duration_spin)
        layout.addWidget(action_box)

        technical_box = QGroupBox("Параметры распознавания")
        technical_form = QFormLayout(technical_box)
        self.interval_spin = QSpinBox()
        self.interval_spin.setRange(33, 250)
        self.interval_spin.setSuffix(" мс")
        technical_form.addRow("Интервал проверки:", self.interval_spin)
        layout.addWidget(technical_box)

        current_box = QGroupBox("Текущие значения")
        current_layout = QFormLayout(current_box)
        self.value_bars: dict[str, QProgressBar] = {}
        self.value_labels: dict[str, QLabel] = {}
        for key, label in (("hp", "HP"), ("es", "Энергощит"), ("mana", "Мана")):
            line = QWidget()
            line_layout = QHBoxLayout(line)
            line_layout.setContentsMargins(0, 0, 0, 0)
            bar = QProgressBar()
            bar.setRange(0, 1000)
            bar.setValue(0)
            bar.setFormat("")
            value = QLabel("—")
            value.setMinimumWidth(55)
            value.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            line_layout.addWidget(bar, 1)
            line_layout.addWidget(value)
            current_layout.addRow(label, line)
            self.value_bars[key] = bar
            self.value_labels[key] = value
        layout.addWidget(current_box)

        self.preview = QLabel("Предпросмотр выбранной области появится здесь")
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setMinimumHeight(100)
        self.preview.setMaximumHeight(155)
        self.preview.setStyleSheet("background: #20242a; color: #bbb; border-radius: 5px;")
        layout.addWidget(self.preview)
        layout.addSpacing(10)

        buttons = QHBoxLayout()
        self.start_button = QPushButton("Начать мониторинг")
        self.stop_button = QPushButton("Остановить")
        self.stop_button.setEnabled(False)
        self.start_button.clicked.connect(self._start)
        self.stop_button.clicked.connect(self._stop)
        buttons.addWidget(self.start_button)
        buttons.addWidget(self.stop_button)
        layout.addLayout(buttons)

        self.status_label = QLabel("Ожидание настройки области")
        self.status_label.setWordWrap(True)
        self.status_label.setStyleSheet("padding: 3px 0;")
        layout.addWidget(self.status_label)

        self.auto_status_label = QLabel()
        self.auto_status_label.setWordWrap(True)
        self.auto_status_label.setStyleSheet("color: #777; font-size: 11px;")
        layout.addWidget(self.auto_status_label)

        self.last_action_label = QLabel("Последнее срабатывание: пока не было")
        self.last_action_label.setWordWrap(True)
        self.last_action_label.setStyleSheet("color: #777; font-size: 11px;")
        layout.addWidget(self.last_action_label)

        self.setCentralWidget(root)

    @staticmethod
    def _restore_key_button(
        button: KeyCaptureButton,
        key_label: str,
        scan_code: int,
        extended: bool,
        modifier: str | None,
    ) -> None:
        binding = (
            KeyBinding(scan_code, extended, modifier)
            if scan_code > 0
            else default_binding_for_label(key_label)
        )
        if binding is None:
            button.scan_code = 0
            button.extended = extended
            button.modifier = modifier
            button.key_label = key_label
        else:
            button.scan_code = binding.scan_code
            button.extended = binding.extended
            button.modifier = binding.modifier
            button.key_label = label_for_binding(binding)
        button._refresh_text()

    def _load_controls(self) -> None:
        if self.settings.region:
            self._set_region_label(self.settings.region)
        self.always_on_top_check.setChecked(self.settings.always_on_top)
        self.always_on_top_check.toggled.connect(self._on_always_on_top_toggled)
        self._apply_window_stacking(self.settings.always_on_top)
        for name, resource in (("hp", self.settings.hp), ("es", self.settings.es), ("mana", self.settings.mana)):
            (
                enabled, threshold, key_button,
                second_enabled, second_threshold, second_key_button,
            ) = self.resource_controls[name]
            enabled.setChecked(resource.enabled)
            threshold.setValue(resource.threshold)
            second_enabled.setChecked(resource.second_enabled)
            second_threshold.setValue(resource.second_threshold)
            self._restore_key_button(
                key_button, resource.key, resource.scan_code,
                resource.extended, resource.modifier,
            )
            self._restore_key_button(
                second_key_button, resource.second_key, resource.second_scan_code,
                resource.second_extended, resource.second_modifier,
            )
            enabled.stateChanged.connect(self._save_controls)
            threshold.valueChanged.connect(self._save_controls)
            second_enabled.stateChanged.connect(self._save_controls)
            second_threshold.valueChanged.connect(self._save_controls)
        self.auto_actions_check.setChecked(self.settings.auto_actions_enabled)
        self.auto_actions_check.toggled.connect(self._on_auto_actions_toggled)
        self.hold_duration_spin.setValue(self.settings.key_hold_ms)
        self.hold_duration_spin.valueChanged.connect(self._save_controls)
        self.interval_spin.setValue(self.settings.poll_interval_ms)
        self.interval_spin.valueChanged.connect(self._save_controls)
        if self.keyboard is None:
            self.auto_actions_check.setEnabled(False)
            self.auto_actions_check.setToolTip(f"SendInput недоступен: {self.keyboard_error}")
        self._refresh_auto_status()

    def _apply_window_stacking(self, enabled: bool) -> None:
        """Toggle always-on-top while preserving visibility and avoiding focus theft."""
        was_visible = self.isVisible()
        self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, enabled)
        if was_visible:
            self.show()
            if enabled:
                self.raise_()
            else:
                self.lower()

    def _on_always_on_top_toggled(self, enabled: bool) -> None:
        self.settings.always_on_top = enabled
        self._apply_window_stacking(enabled)
        try:
            save_settings(self.settings)
        except OSError as exc:
            self.status_label.setText(f"Не удалось сохранить настройки: {exc}")

    def _on_auto_actions_toggled(self, enabled: bool) -> None:
        self.settings.auto_actions_enabled = enabled
        for trigger in self.triggers.values():
            trigger.reset()
        self._save_controls()
        self.status_label.setText(
            "Автонажатия включены. Срабатывание — только при переходе ниже порога."
            if enabled else "Автонажатия выключены."
        )
        self._refresh_auto_status()

    def _refresh_auto_status(self, detected: bool | None = None) -> None:
        if not self.auto_actions_check.isChecked():
            message = "Автонажатия выключены."
        elif self.keyboard is None:
            message = f"Автонажатия недоступны: {self.keyboard_error or 'SendInput не инициализирован'}."
        elif not self.timer.isActive():
            message = "Автонажатия включены, но мониторинг не запущен. Нажми «Начать мониторинг»."
        elif detected is False:
            message = "Автонажатия включены. Ожидание обнаружения HP-бара."
        elif not self.keyboard.foreground_is_external():
            message = "Автонажатия включены, но приостановлены: активным окном сейчас является HPBarWatcher. Переключись в игру."
        else:
            message = "Автонажатия включены. Ожидается падение ресурса ниже порога; уже низкое значение само по себе не вызывает нажатие. Убедись, что именно игра находится на переднем плане."
        self.auto_status_label.setText(message)

    def _on_key_binding_changed(
        self,
        resource: str,
        label: str,
        scan_code: int,
        extended: bool,
        modifier: str,
        *,
        action: int = 1,
    ) -> None:
        self._save_controls()
        self.status_label.setText(
            f"{resource.upper()}, действие {action}: назначено {label}, "
            f"scan code 0x{scan_code:02X}."
        )

    def _save_controls(self, *_args) -> None:
        for name in ("hp", "es", "mana"):
            (
                enabled, threshold, key_button,
                second_enabled, second_threshold, second_key_button,
            ) = self.resource_controls[name]
            setattr(
                self.settings,
                name,
                ResourceSettings(
                    enabled=enabled.isChecked(),
                    threshold=threshold.value(),
                    key=key_button.key_label,
                    scan_code=key_button.scan_code,
                    extended=key_button.extended,
                    modifier=key_button.modifier,
                    second_enabled=second_enabled.isChecked(),
                    second_threshold=second_threshold.value(),
                    second_key=second_key_button.key_label,
                    second_scan_code=second_key_button.scan_code,
                    second_extended=second_key_button.extended,
                    second_modifier=second_key_button.modifier,
                ),
            )
        self.settings.auto_actions_enabled = self.auto_actions_check.isChecked()
        self.settings.key_hold_ms = self.hold_duration_spin.value()
        self.settings.poll_interval_ms = self.interval_spin.value()
        try:
            save_settings(self.settings)
        except OSError as exc:
            self.status_label.setText(f"Не удалось сохранить настройки: {exc}")

    def _screen_size_for_region(self) -> tuple[int, int] | None:
        """Get physical monitor dimensions using the same MSS coordinates as capture."""
        if self.settings.region is None:
            return None
        if self.capture is not None:
            return self.capture.screen_size(self.settings.region)
        temporary_capture = ScreenCapture()
        try:
            return temporary_capture.screen_size(self.settings.region)
        finally:
            temporary_capture.close()

    def _update_effective_bar_width(self) -> None:
        """Apply resolution scaling without modifying the saved calibration width."""
        base_screen_width = self.settings.calibration_screen_width
        current_size = self._screen_size_for_region()
        if base_screen_width <= 0 or current_size is None:
            return
        effective_width = scaled_bar_width(
            self.settings.bar_width_px, base_screen_width, current_size[0]
        )
        if effective_width == self.detector.bar_width_px:
            return
        self.detector.bar_width_px = effective_width
        self.detector.reset()
        for trigger in self.triggers.values():
            trigger.reset()

    def _set_region_label(self, region: Region) -> None:
        self.region_label.setText(
            f"X={region.x}, Y={region.y}, ширина={region.width}, высота={region.height}"
        )

    def _select_region(self) -> None:
        if self.timer.isActive():
            self._stop()
        screen = self.screen() or self.windowHandle().screen()
        if screen is None:
            QMessageBox.warning(self, "Выбор области", "Не удалось определить монитор.")
            return
        self.hide()
        self._selector = RegionSelector(screen.geometry())
        self._selector.region_selected.connect(self._region_selected)
        self._selector.cancelled.connect(self.show)
        self._selector.show()
        self._selector.raise_()
        self._selector.activateWindow()

    def _region_selected(self, rect: QRect) -> None:
        self.settings.region = Region(rect.x(), rect.y(), rect.width(), rect.height())
        # The base width belongs to the original calibration resolution.
        # Selecting a new ROI must not silently redefine that reference.
        if self.settings.calibration_screen_width <= 0:
            screen_size = self._screen_size_for_region()
            if screen_size is not None:
                self.settings.calibration_screen_width, self.settings.calibration_screen_height = screen_size
        self._set_region_label(self.settings.region)
        self._save_controls()
        self.show()
        self.raise_()
        self.activateWindow()
        self.status_label.setText("Область сохранена. Можно запускать мониторинг.")

    def _start(self) -> None:
        if self.settings.region is None:
            QMessageBox.information(self, "Область не выбрана", "Сначала нажми «Выбрать область…» и обведи место, где находится HP-бар.")
            return
        try:
            self.capture = ScreenCapture()
        except Exception as exc:
            QMessageBox.critical(self, "Ошибка захвата экрана", str(exc))
            return
        if self.settings.calibration_screen_width <= 0:
            screen_size = self._screen_size_for_region()
            if screen_size is not None:
                self.settings.calibration_screen_width, self.settings.calibration_screen_height = screen_size
                save_settings(self.settings)
        self.detector = BarDetector(self.settings.bar_width_px)
        self._update_effective_bar_width()
        for trigger in self.triggers.values():
            trigger.reset()
        self.timer.start(self.interval_spin.value())
        self.start_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self.select_button.setEnabled(False)
        self.status_label.setText("Мониторинг запущен. Ожидание HP-бара…")
        self._refresh_auto_status()

    def _stop(self) -> None:
        self.timer.stop()
        if self.keyboard is not None:
            self.keyboard.release_all()
        for trigger in self.triggers.values():
            trigger.reset()
        if self.capture is not None:
            self.capture.close()
            self.capture = None
        self.start_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        self.select_button.setEnabled(True)
        self.status_label.setText("Мониторинг остановлен.")
        self._refresh_auto_status()

    def _poll_screen(self) -> None:
        if self.capture is None or self.settings.region is None:
            return
        try:
            self._update_effective_bar_width()
            frame = self.capture.capture(self.settings.region)
            self._show_preview(frame)
            result = self.detector.detect(frame)
            self._show_readout(result)
        except Exception as exc:
            self.status_label.setText(f"Ошибка захвата/анализа: {exc}")

    def _process_triggers(self, result: ResourceReadout) -> list[str]:
        values = {"hp": result.hp, "es": result.es, "mana": result.mana}
        foreground_ok = (
            self.settings.auto_actions_enabled
            and self.keyboard is not None
            and self.keyboard.foreground_is_external()
        )
        pending: list[tuple[float, str, int, KeyCaptureButton]] = []

        for name, value in values.items():
            (
                enabled, threshold, key_button,
                second_enabled, second_threshold, second_key_button,
            ) = self.resource_controls[name]
            fired_actions = self.triggers[name].update(
                value,
                threshold.value(),
                second_threshold.value(),
                detected=result.detected,
                enabled=enabled.isChecked() and foreground_ok,
                second_enabled=second_enabled.isChecked(),
            )
            for action_index in fired_actions:
                if action_index == 0:
                    pending.append((threshold.value(), name, 1, key_button))
                else:
                    pending.append((second_threshold.value(), name, 2, second_key_button))

        # A large drop can cross both thresholds between two polls. Queue every
        # crossing, highest threshold first, so actions are emitted in fall order.
        pending.sort(key=lambda item: item[0], reverse=True)
        actions: list[str] = []
        queued: list[tuple[str, int, float, KeyCaptureButton, KeyBinding]] = []

        for threshold_value, name, action_index, key_button in pending:
            if self.keyboard is None or key_button.scan_code <= 0:
                actions.append(
                    f"{name.upper()}, действие {action_index}: физическая клавиша не назначена"
                )
                continue
            try:
                binding = KeyBinding(
                    key_button.scan_code, key_button.extended, key_button.modifier
                )
            except ValueError as exc:
                actions.append(
                    f"{name.upper()}, действие {action_index}: некорректная клавиша ({exc})"
                )
                continue
            queued.append((name, action_index, threshold_value, key_button, binding))

        if queued and self.keyboard is not None:
            try:
                accepted = self.keyboard.tap_sequence(
                    [item[4] for item in queued],
                    self.hold_duration_spin.value(),
                )
                if accepted:
                    for name, action_index, threshold_value, key_button, _binding in queued:
                        actions.append(
                            f"{name.upper()} · действие {action_index} ниже "
                            f"{threshold_value:g}% → {key_button.key_label} "
                            f"({self.hold_duration_spin.value()} мс)"
                        )
                else:
                    actions.extend(
                        f"{name.upper()}, действие {action_index}: нажатие не поставлено в очередь "
                        "(изменился фокус окна)"
                        for name, action_index, _threshold, _button, _binding in queued
                    )
            except (OSError, ValueError) as exc:
                actions.extend(
                    f"Ошибка отправки {name.upper()}, действие {action_index}: {exc}"
                    for name, action_index, _threshold, _button, _binding in queued
                )

        if actions:
            self.last_action_label.setText("Последние действия: " + " · ".join(actions))
        return actions

    def _show_preview(self, frame: np.ndarray) -> None:
        height, width, _ = frame.shape
        image = QImage(frame.data, width, height, frame.strides[0], QImage.Format.Format_RGB888).copy()
        pixmap = QPixmap.fromImage(image).scaled(
            self.preview.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.FastTransformation
        )
        self.preview.setPixmap(pixmap)

    def _show_readout(self, result: ResourceReadout) -> None:
        if not result.detected:
            # A single frame rejected by an established position track is
            # uncertain, not proof the HUD disappeared. Keep trigger arming
            # through the short tracking grace period; ordinary misses still reset.
            if not result.preserve_triggers:
                for trigger in self.triggers.values():
                    trigger.reset()
            for key in self.value_bars:
                self.value_bars[key].setValue(0)
                self.value_labels[key].setText("—")
            self.status_label.setText(result.message)
            self._refresh_auto_status(detected=False)
            return
        values = {"hp": result.hp, "es": result.es, "mana": result.mana}
        for key, value in values.items():
            self.value_bars[key].setValue(int(round(value * 10)))
            self.value_labels[key].setText(f"{value:.1f}%")
        actions = self._process_triggers(result)
        if actions:
            self.status_label.setText("Нажатие: " + " · ".join(actions))
        else:
            self.status_label.setText(
                f"{result.message} · X={result.bar_x}, Y(HP)={result.hp_y:.1f} · уверенность {result.confidence:.0%}"
            )
        self._refresh_auto_status(detected=True)

    def _set_idle_status(self) -> None:
        if self.settings.region is None:
            self.status_label.setText("Сначала выбери область, в которой обычно расположен HP-бар.")
        else:
            self.status_label.setText("Область загружена. Нажми «Начать мониторинг».")

    def closeEvent(self, event) -> None:  # noqa: N802
        self._stop()
        super().closeEvent(event)
