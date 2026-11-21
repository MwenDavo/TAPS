"""Debounced audio alert service."""

import threading
import time

try:
    import winsound

    HAS_WINSOUND = True
except ImportError:
    HAS_WINSOUND = False


class AudioAlertService:
    """Triggers non-blocking dual-tone audio alerts with a cooldown interval."""

    def __init__(self, cooldown_s: float = 2.0) -> None:
        self._cooldown_s = cooldown_s
        self._last_alert_time: float = 0.0

    def trigger_critical_alert(self) -> None:
        now = time.time()
        if not HAS_WINSOUND or (now - self._last_alert_time) < self._cooldown_s:
            return
        self._last_alert_time = now

        def _beep() -> None:
            try:
                winsound.Beep(2000, 160)
                winsound.Beep(2400, 220)
            except RuntimeError:
                pass

        threading.Thread(target=_beep, daemon=True).start()
