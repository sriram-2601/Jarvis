"""Windows SAPI text-to-speech backend using System.Speech."""

from __future__ import annotations

import io
import os
import shutil
import subprocess
import sys
import tempfile
import wave
from pathlib import Path
from typing import List

from openjarvis.core.registry import TTSRegistry
from openjarvis.speech.tts import TTSBackend, TTSResult

_SYNTH_SCRIPT = (
    "$ErrorActionPreference = 'Stop'; "
    "Add-Type -AssemblyName System.Speech; "
    "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
    "if ($env:OPENJARVIS_SAPI_VOICE) { "
    "try { $s.SelectVoice($env:OPENJARVIS_SAPI_VOICE) } catch {} }; "
    "$s.Rate = [int]$env:OPENJARVIS_SAPI_RATE; "
    "$s.SetOutputToWaveFile($env:OPENJARVIS_SAPI_OUT); "
    "$s.Speak($env:OPENJARVIS_SAPI_TEXT); "
    "$s.SetOutputToNull(); "
    "$s.Dispose()"
)

_VOICES_SCRIPT = (
    "$ErrorActionPreference = 'Stop'; "
    "Add-Type -AssemblyName System.Speech; "
    "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
    "$s.GetInstalledVoices() | ForEach-Object { $_.VoiceInfo.Name }; "
    "$s.Dispose()"
)


def _speed_to_sapi_rate(speed: float) -> int:
    """Map multiplier speed (1.0 = normal) to SAPI Rate (-10..10)."""
    return max(-10, min(10, int(round((speed - 1.0) * 10))))


@TTSRegistry.register("sapi")
class WindowsSAPITTSBackend(TTSBackend):
    """Built-in Windows SAPI text-to-speech fallback."""

    backend_id = "sapi"

    def health(self) -> bool:
        return sys.platform == "win32" and shutil.which("powershell") is not None

    def available_voices(self) -> List[str]:
        if not self.health():
            return []
        try:
            res = subprocess.run(
                ["powershell", "-NoProfile", "-Command", _VOICES_SCRIPT],
                capture_output=True,
                text=True,
                timeout=10,
                check=True,
            )
        except Exception:
            return []
        return [line.strip() for line in res.stdout.splitlines() if line.strip()]

    def synthesize(
        self,
        text: str,
        *,
        voice_id: str = "",
        speed: float = 1.0,
        output_format: str = "wav",
    ) -> TTSResult:
        if not self.health():
            raise RuntimeError("Windows SAPI TTS is only available on Windows.")

        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        tmp_path = Path(tmp.name)
        tmp.close()

        env = os.environ.copy()
        env["OPENJARVIS_SAPI_TEXT"] = text
        env["OPENJARVIS_SAPI_OUT"] = str(tmp_path)
        env["OPENJARVIS_SAPI_RATE"] = str(_speed_to_sapi_rate(speed))
        if voice_id:
            env["OPENJARVIS_SAPI_VOICE"] = voice_id
        else:
            env.pop("OPENJARVIS_SAPI_VOICE", None)

        try:
            subprocess.run(
                ["powershell", "-NoProfile", "-Command", _SYNTH_SCRIPT],
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
                check=True,
            )
            wav_bytes = tmp_path.read_bytes()
        finally:
            tmp_path.unlink(missing_ok=True)

        sample_rate = 22050
        duration = 0.0
        try:
            with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
                sample_rate = wf.getframerate()
                if sample_rate > 0:
                    duration = wf.getnframes() / sample_rate
        except Exception:
            pass

        return TTSResult(
            audio=wav_bytes,
            format="wav",
            voice_id=voice_id,
            sample_rate=sample_rate,
            duration_seconds=duration,
            metadata={"backend": "sapi"},
        )


__all__ = ["WindowsSAPITTSBackend"]
