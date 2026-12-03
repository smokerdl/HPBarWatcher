"""Safe threshold-crossing state for individual resource bars."""
from __future__ import annotations


class ThresholdTrigger:
    """Fire once on a downward crossing; re-arm at threshold or above.

    A missing or disabled resource disarms the trigger, so a bar that
    reappears already below threshold cannot create a synthetic crossing.
    """

    def __init__(self) -> None:
        self._armed = False

    def reset(self) -> None:
        self._armed = False

    def update(
        self,
        value: float,
        threshold: float,
        *,
        detected: bool,
        enabled: bool = True,
    ) -> bool:
        if not detected or not enabled:
            self._armed = False
            return False
        if value >= threshold:
            self._armed = True
            return False
        if self._armed:
            self._armed = False
            return True
        return False


class DualThresholdTrigger:
    """Track two independent actions and return crossings in falling order."""

    def __init__(self) -> None:
        self._triggers = (ThresholdTrigger(), ThresholdTrigger())

    def reset(self) -> None:
        for trigger in self._triggers:
            trigger.reset()

    def update(
        self,
        value: float,
        first_threshold: float,
        second_threshold: float,
        *,
        detected: bool,
        enabled: bool,
        second_enabled: bool,
    ) -> list[int]:
        """Return fired action indexes (0/1), highest crossed threshold first."""
        fired: list[tuple[float, int]] = []
        configurations = (
            (first_threshold, enabled),
            (second_threshold, enabled and second_enabled),
        )
        for index, (threshold, action_enabled) in enumerate(configurations):
            if self._triggers[index].update(
                value,
                threshold,
                detected=detected,
                enabled=action_enabled,
            ):
                fired.append((threshold, index))

        fired.sort(key=lambda item: item[0], reverse=True)
        return [index for _, index in fired]
