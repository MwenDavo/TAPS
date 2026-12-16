"""Cross-platform debounced audio alert service."""

from __future__ import annotations

import threading
import time

import numpy as np

try:
    import sounddevice as sd

    HAS_AUDIO = True
except (ImportError, OSError):
    sd = None  # type: ignore[assignment]
    HAS_AUDIO = False


class AudioAlertService:
    """Triggers non-blocking dual-tone audio alerts with a cooldown interval."""

    DEFAULT_SAMPLE_RATE = 44100
    DEFAULT_AMPLITUDE = 0.35
    FADE_DURATION_S = 0.008

    def __init__(
        self,
        cooldown_s: float = 2.0,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        amplitude: float = DEFAULT_AMPLITUDE,
    ) -> None:
        self._cooldown_s = cooldown_s
        self._sample_rate = sample_rate
        self._last_alert_time: float | None = None
        self._play_lock = threading.Lock()
        self._alert_waveform = self._build_critical_waveform(
            sample_rate=sample_rate,
            amplitude=amplitude,
        )

    @classmethod
    def _synthesize_tone(
        cls,
        frequency_hz: float,
        duration_s: float,
        sample_rate: int,
        amplitude: float,
    ) -> np.ndarray:
        num_samples = max(1, int(sample_rate * duration_s))
        t = np.arange(num_samples, dtype=np.float32) / float(sample_rate)
        wave = (amplitude * np.sin(2.0 * np.pi * frequency_hz * t)).astype(np.float32)

        fade_samples = min(int(sample_rate * cls.FADE_DURATION_S), num_samples // 2)
        if fade_samples > 0:
            envelope = np.linspace(0.0, 1.0, fade_samples, dtype=np.float32)
            wave[:fade_samples] *= envelope
            wave[-fade_samples:] *= envelope[::-1]
        return wave

    @classmethod
    def _build_critical_waveform(
        cls,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        amplitude: float = DEFAULT_AMPLITUDE,
    ) -> np.ndarray:
        tone_1 = cls._synthesize_tone(2000.0, 0.16, sample_rate, amplitude)
        gap = np.zeros(int(sample_rate * 0.02), dtype=np.float32)
        tone_2 = cls._synthesize_tone(2400.0, 0.22, sample_rate, amplitude)
        return np.concatenate((tone_1, gap, tone_2))

    def trigger_critical_alert(self) -> None:
        if not HAS_AUDIO or sd is None:
            return

        now = time.monotonic()
        if (
            self._last_alert_time is not None
            and (now - self._last_alert_time) < self._cooldown_s
        ):
            return
        self._last_alert_time = now

        def _play() -> None:
            if not self._play_lock.acquire(blocking=False):
                return
            try:
                sd.play(
                    self._alert_waveform,
                    samplerate=self._sample_rate,
                    blocking=True,
                )
            except (sd.PortAudioError, OSError, RuntimeError):
                pass
            finally:
                self._play_lock.release()

        threading.Thread(target=_play, daemon=True).start()

