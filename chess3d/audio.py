"""Procedural acoustic chess sound effects synthesized with NumPy and pygame.mixer."""

from __future__ import annotations

import numpy as np
import pygame


class SoundEngine:
    """Synthesizes wooden taps, captures, checks, and game-over chimes in memory."""

    SAMPLE_RATE = 44100

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self.available = False
        self._sounds: dict[str, pygame.mixer.Sound] = {}
        self._init_mixer()

    def _init_mixer(self) -> None:
        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init(self.SAMPLE_RATE, -16, 2, 512)
            self.available = True
            self._build_bank()
        except pygame.error:
            self.available = False

    def _to_sound(self, mono: np.ndarray) -> pygame.mixer.Sound:
        clipped = np.clip(mono, -1.0, 1.0)
        pcm = (clipped * 32767.0).astype(np.int16)
        stereo = np.column_stack((pcm, pcm))
        return pygame.sndarray.make_sound(np.ascontiguousarray(stereo))

    def _wood_tap(self, duration: float, f_body: float, f_click: float, gain: float) -> np.ndarray:
        n = int(self.SAMPLE_RATE * duration)
        t = np.linspace(0.0, duration, n, endpoint=False, dtype=np.float32)
        body = np.sin(2.0 * np.pi * f_body * t) * np.exp(-t * 48.0)
        overtone = 0.45 * np.sin(2.0 * np.pi * (f_body * 2.15) * t) * np.exp(-t * 72.0)
        click = 0.55 * np.sin(2.0 * np.pi * f_click * t) * np.exp(-t * 210.0)
        rng = np.random.default_rng(17)
        noise = rng.normal(0.0, 0.25, n).astype(np.float32) * np.exp(-t * 240.0)
        return (body + overtone + click + noise) * gain

    def _chime(self, freqs: list[float], duration: float, gain: float) -> np.ndarray:
        n = int(self.SAMPLE_RATE * duration)
        t = np.linspace(0.0, duration, n, endpoint=False, dtype=np.float32)
        wave = np.zeros(n, dtype=np.float32)
        for idx, freq in enumerate(freqs):
            delay = idx * 0.055
            local_t = np.maximum(0.0, t - delay)
            mask = (t >= delay).astype(np.float32)
            env = np.exp(-local_t * 6.5) * np.minimum(1.0, local_t / 0.008)
            wave += mask * env * (np.sin(2.0 * np.pi * freq * local_t) + 0.25 * np.sin(4.0 * np.pi * freq * local_t))
        return wave * (gain / max(1, len(freqs)))

    def _build_bank(self) -> None:
        self._sounds["move"] = self._to_sound(self._wood_tap(0.085, 205.0, 1050.0, 0.55))
        self._sounds["capture"] = self._to_sound(self._wood_tap(0.125, 148.0, 1320.0, 0.72))

        castle = np.zeros(int(self.SAMPLE_RATE * 0.19), dtype=np.float32)
        tap1 = self._wood_tap(0.08, 210.0, 1080.0, 0.52)
        tap2 = self._wood_tap(0.08, 185.0, 960.0, 0.48)
        castle[: len(tap1)] += tap1
        offset = int(self.SAMPLE_RATE * 0.09)
        castle[offset : offset + len(tap2)] += tap2
        self._sounds["castle"] = self._to_sound(castle)

        self._sounds["check"] = self._to_sound(self._chime([660.0, 988.0], 0.28, 0.48))
        self._sounds["gameover"] = self._to_sound(self._chime([523.25, 659.25, 783.99], 0.55, 0.55))
        self._sounds["select"] = self._to_sound(self._wood_tap(0.025, 420.0, 1500.0, 0.18))

    def play(self, event_name: str) -> None:
        """Play a named sound effect if audio is initialized and unmuted."""
        if not self.enabled or not self.available:
            return
        snd = self._sounds.get(event_name)
        if snd is not None:
            snd.play()

    def close(self) -> None:
        """Shut down mixer cleanly."""
        if self.available:
            try:
                pygame.mixer.quit()
            except pygame.error:
                pass
            self.available = False
