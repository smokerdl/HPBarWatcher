from app.automation.trigger_manager import ThresholdTrigger


def test_only_downward_crossing_fires_and_rearms_on_recovery():
    trigger = ThresholdTrigger()
    assert not trigger.update(100, 30, detected=True)
    assert not trigger.update(31, 30, detected=True)
    assert trigger.update(29, 30, detected=True)
    assert not trigger.update(15, 30, detected=True)
    assert not trigger.update(35, 30, detected=True)
    assert trigger.update(28, 30, detected=True)


def test_starting_below_threshold_does_not_fire():
    trigger = ThresholdTrigger()
    assert not trigger.update(10, 30, detected=True)
    assert not trigger.update(5, 30, detected=True)
    assert not trigger.update(30, 30, detected=True)
    assert trigger.update(29, 30, detected=True)


def test_missing_bar_disarms_and_prevents_false_reappearance_trigger():
    trigger = ThresholdTrigger()
    assert not trigger.update(100, 30, detected=True)
    assert not trigger.update(10, 30, detected=False)
    assert not trigger.update(5, 30, detected=True)
    assert not trigger.update(45, 30, detected=True)
    assert trigger.update(29, 30, detected=True)


def test_disabled_resource_requires_recovery_before_triggering():
    trigger = ThresholdTrigger()
    assert not trigger.update(100, 30, detected=True, enabled=False)
    assert not trigger.update(10, 30, detected=True, enabled=True)
    assert not trigger.update(40, 30, detected=True, enabled=True)
    assert trigger.update(20, 30, detected=True, enabled=True)


def test_dual_trigger_returns_both_crossings_in_descending_threshold_order():
    from app.automation.trigger_manager import DualThresholdTrigger

    trigger = DualThresholdTrigger()
    assert trigger.update(
        60, 50, 20, detected=True, enabled=True, second_enabled=True
    ) == []
    assert trigger.update(
        15, 50, 20, detected=True, enabled=True, second_enabled=True
    ) == [0, 1]


def test_dual_trigger_rearms_each_action_independently():
    from app.automation.trigger_manager import DualThresholdTrigger

    trigger = DualThresholdTrigger()
    update = lambda value: trigger.update(
        value, 50, 20, detected=True, enabled=True, second_enabled=True
    )

    assert update(100) == []
    assert update(40) == [0]
    assert update(10) == [1]
    # Recover only above the second threshold: only action 2 re-arms.
    assert update(30) == []
    assert update(10) == [1]
    assert update(60) == []
    assert update(40) == [0]


def test_dual_trigger_starting_below_thresholds_does_not_fire():
    from app.automation.trigger_manager import DualThresholdTrigger

    trigger = DualThresholdTrigger()
    assert trigger.update(
        15, 50, 20, detected=True, enabled=True, second_enabled=True
    ) == []
    assert trigger.update(
        5, 50, 20, detected=True, enabled=True, second_enabled=True
    ) == []
    assert trigger.update(
        20, 50, 20, detected=True, enabled=True, second_enabled=True
    ) == []
    assert trigger.update(
        10, 50, 20, detected=True, enabled=True, second_enabled=True
    ) == [1]


def test_disabled_second_action_must_recover_before_it_can_fire():
    from app.automation.trigger_manager import DualThresholdTrigger

    trigger = DualThresholdTrigger()
    assert trigger.update(
        100, 50, 20, detected=True, enabled=True, second_enabled=False
    ) == []
    assert trigger.update(
        10, 50, 20, detected=True, enabled=True, second_enabled=False
    ) == [0]
    assert trigger.update(
        5, 50, 20, detected=True, enabled=True, second_enabled=True
    ) == []
    assert trigger.update(
        20, 50, 20, detected=True, enabled=True, second_enabled=True
    ) == []
    assert trigger.update(
        10, 50, 20, detected=True, enabled=True, second_enabled=True
    ) == [1]


def test_missing_resource_resets_both_actions():
    from app.automation.trigger_manager import DualThresholdTrigger

    trigger = DualThresholdTrigger()
    assert trigger.update(
        100, 50, 20, detected=True, enabled=True, second_enabled=True
    ) == []
    assert trigger.update(
        10, 50, 20, detected=False, enabled=True, second_enabled=True
    ) == []
    assert trigger.update(
        5, 50, 20, detected=True, enabled=True, second_enabled=True
    ) == []


def test_dual_trigger_orders_actions_by_threshold_not_action_number():
    from app.automation.trigger_manager import DualThresholdTrigger

    trigger = DualThresholdTrigger()
    assert trigger.update(
        60, 20, 50, detected=True, enabled=True, second_enabled=True
    ) == []
    assert trigger.update(
        10, 20, 50, detected=True, enabled=True, second_enabled=True
    ) == [1, 0]


def test_main_window_preserves_trigger_arming_during_transient_tracking_miss():
    from types import SimpleNamespace

    from app.automation.trigger_manager import ThresholdTrigger
    from app.ui.main_window import MainWindow
    from app.vision.bar_detector import ResourceReadout

    class StatusLabel:
        text = ""

        def setText(self, value: str) -> None:
            self.text = value

    trigger = ThresholdTrigger()
    assert not trigger.update(100, 70, detected=True, enabled=True)
    assert trigger._armed

    window = SimpleNamespace(
        triggers={"hp": trigger},
        value_bars={},
        value_labels={},
        status_label=StatusLabel(),
        _refresh_auto_status=lambda **_kwargs: None,
    )

    MainWindow._show_readout(
        window,
        ResourceReadout(False, message="temporary tracking discontinuity", preserve_triggers=True),
    )
    assert trigger._armed

    MainWindow._show_readout(
        window,
        ResourceReadout(False, message="HUD disappeared"),
    )
    assert not trigger._armed
