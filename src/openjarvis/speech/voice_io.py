"""Microphone recording with silence detection and audio playback helpers."""

from __future__ import annotations

import io
import os
import struct
import sys
import wave
from pathlib import Path
from typing import Any, Callable

_SAMPLE_RATE = 16000
_CHANNELS = 1
_CHUNK = 1024
_SILENCE_THRESHOLD = 500  # RMS below this → silence
_SILENCE_SECONDS = 1.5  # seconds of silence before auto-stop
_STARTUP_SILENCE_SECONDS = 5.0  # give up early if speech never begins
_MAX_RECORD_SECONDS = 30  # safety ceiling
_PLAY_CHUNK_FRAMES = 2048
_DEFAULT_BARGE_IN_THRESHOLD = 1600
_BARGE_IN_CONSECUTIVE_CHUNKS = 3


class SpeechSkipped(BaseException):
    """Raised when the user interrupts current speech via keyboard or voice barge-in."""

    def __init__(self, pre_roll_frames: list[bytes] | None = None) -> None:
        super().__init__("Speech interrupted")
        self.pre_roll_frames = list(pre_roll_frames) if pre_roll_frames else []


def _audio_backend_preference() -> str:
    """Return requested audio I/O backend ('auto', 'sounddevice', or 'pyaudio')."""
    return os.environ.get("OPENJARVIS_AUDIO_BACKEND", "auto").strip().lower() or "auto"


def _is_portaudio_error(sd: Any, exc: BaseException) -> bool:
    """Return True when *exc* is a sounddevice PortAudio failure."""
    portaudio_err = getattr(sd, "PortAudioError", None)
    return isinstance(portaudio_err, type) and isinstance(exc, portaudio_err)


def _rms(data: bytes) -> float:
    """Compute RMS amplitude of 16-bit PCM bytes."""
    n = len(data) // 2
    if n == 0:
        return 0.0
    shorts = struct.unpack(f"{n}h", data[: n * 2])
    return (sum(s * s for s in shorts) / n) ** 0.5


def _collect_silence_bounded_frames(
    read_chunk: Callable[[], bytes],
    *,
    sample_rate: int,
    silence_threshold: int,
    silence_seconds: float,
    startup_silence_seconds: float,
    max_seconds: float,
    initial_frames: list[bytes] | None = None,
) -> list[bytes]:
    """Read PCM chunks from *read_chunk* until startup timeout or post-speech silence."""
    chunks_per_second = sample_rate / _CHUNK
    silence_chunks = int(silence_seconds * chunks_per_second)
    startup_silence_chunks = max(1, int(startup_silence_seconds * chunks_per_second))
    max_chunks = int(max_seconds * chunks_per_second)

    frames: list[bytes] = list(initial_frames) if initial_frames else []
    silence_count = 0
    has_speech = bool(frames)

    for _ in range(max_chunks):
        data = read_chunk()
        frames.append(data)

        amplitude = _rms(data)
        if amplitude > silence_threshold:
            has_speech = True
            silence_count = 0
        elif not has_speech and len(frames) >= startup_silence_chunks:
            break
        elif has_speech:
            silence_count += 1
            if silence_count >= silence_chunks:
                break

    return frames


def _record_with_sounddevice(
    *,
    sample_rate: int,
    silence_threshold: int,
    silence_seconds: float,
    startup_silence_seconds: float,
    max_seconds: float,
    initial_frames: list[bytes] | None = None,
) -> list[bytes]:
    import sounddevice as sd

    with sd.RawInputStream(
        samplerate=sample_rate,
        channels=_CHANNELS,
        dtype="int16",
        blocksize=_CHUNK,
    ) as stream:
        return _collect_silence_bounded_frames(
            lambda: bytes(stream.read(_CHUNK)[0]),
            sample_rate=sample_rate,
            silence_threshold=silence_threshold,
            silence_seconds=silence_seconds,
            startup_silence_seconds=startup_silence_seconds,
            max_seconds=max_seconds,
            initial_frames=initial_frames,
        )


def _record_with_pyaudio(
    *,
    sample_rate: int,
    silence_threshold: int,
    silence_seconds: float,
    startup_silence_seconds: float,
    max_seconds: float,
    initial_frames: list[bytes] | None = None,
) -> list[bytes]:
    import pyaudio

    pa = pyaudio.PyAudio()
    stream = None
    try:
        stream = pa.open(
            format=pyaudio.paInt16,
            channels=_CHANNELS,
            rate=sample_rate,
            input=True,
            frames_per_buffer=_CHUNK,
        )
        return _collect_silence_bounded_frames(
            lambda: stream.read(_CHUNK, exception_on_overflow=False),
            sample_rate=sample_rate,
            silence_threshold=silence_threshold,
            silence_seconds=silence_seconds,
            startup_silence_seconds=startup_silence_seconds,
            max_seconds=max_seconds,
            initial_frames=initial_frames,
        )
    finally:
        if stream is not None:
            try:
                stream.stop_stream()
            finally:
                stream.close()
        pa.terminate()


def record_until_silence(
    *,
    sample_rate: int = _SAMPLE_RATE,
    silence_threshold: int = _SILENCE_THRESHOLD,
    silence_seconds: float = _SILENCE_SECONDS,
    startup_silence_seconds: float = _STARTUP_SILENCE_SECONDS,
    max_seconds: float = _MAX_RECORD_SECONDS,
    initial_frames: list[bytes] | None = None,
) -> bytes:
    """Record from the default microphone until silence is detected.

    Returns raw WAV bytes (16-bit mono).
    Uses ``sounddevice`` when available, falling back to ``pyaudio``
    (PortAudio) when ``sounddevice`` is missing, fails to initialize,
    or ``OPENJARVIS_AUDIO_BACKEND=pyaudio`` is set.
    """
    preference = _audio_backend_preference()
    kwargs: dict[str, Any] = {
        "sample_rate": sample_rate,
        "silence_threshold": silence_threshold,
        "silence_seconds": silence_seconds,
        "startup_silence_seconds": startup_silence_seconds,
        "max_seconds": max_seconds,
    }
    if initial_frames:
        kwargs["initial_frames"] = initial_frames

    if preference == "pyaudio":
        try:
            frames = _record_with_pyaudio(**kwargs)
        except ImportError:
            raise RuntimeError(
                "pyaudio is required for voice input when OPENJARVIS_AUDIO_BACKEND=pyaudio. "
                "Install with: pip install pyaudio"
            ) from None
        return _frames_to_wav(frames, sample_rate)

    try:
        import sounddevice as sd
    except (ImportError, OSError):
        if preference == "sounddevice":
            raise RuntimeError(
                "sounddevice is required for voice input. "
                "Install with: pip install sounddevice"
            ) from None
        try:
            frames = _record_with_pyaudio(**kwargs)
        except ImportError:
            raise RuntimeError(
                "sounddevice or pyaudio is required for voice input. "
                "Install with: pip install pyaudio"
            ) from None
        return _frames_to_wav(frames, sample_rate)

    try:
        frames = _record_with_sounddevice(**kwargs)
    except Exception as exc:
        if preference != "sounddevice" and _is_portaudio_error(sd, exc):
            try:
                frames = _record_with_pyaudio(**kwargs)
            except ImportError:
                raise exc from None
        else:
            raise

    return _frames_to_wav(frames, sample_rate)


def _frames_to_wav(frames: list[bytes], sample_rate: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(_CHANNELS)
        wf.setsampwidth(2)  # 16-bit
        wf.setframerate(sample_rate)
        wf.writeframes(b"".join(frames))
    return buf.getvalue()


def _samples_to_pcm16_bytes(data: Any) -> tuple[bytes, int, int]:
    """Convert float32/int16 array or raw PCM bytes into (pcm_bytes, channels, sampwidth)."""
    if isinstance(data, (bytes, bytearray, memoryview)):
        return bytes(data), 1, 2

    import numpy as np

    arr = np.asarray(data)
    channels = 1 if arr.ndim <= 1 else int(arr.shape[1])
    if arr.dtype == np.int16:
        pcm = np.ascontiguousarray(arr, dtype=np.int16)
    else:
        pcm = (np.clip(arr.astype(np.float32, copy=False), -1.0, 1.0) * 32767.0).astype(
            np.int16
        )
    return pcm.tobytes(), channels, 2


def _poll_playback_action() -> str | None:
    """Check non-blockingly if the user pressed a key to skip or stop speech."""
    if sys.platform != "win32":
        return None
    try:
        if not sys.stdin or not sys.stdin.isatty():
            return None
        import msvcrt

        while msvcrt.kbhit():
            ch = msvcrt.getwch()
            if ch in ("\x00", "\xe0"):
                if msvcrt.kbhit():
                    msvcrt.getwch()
                continue
            if ch in ("\x03", "\x1b", "q", "Q"):
                return "stop"
            if ch in (" ", "\r", "\n"):
                return "interrupt"
    except Exception:
        return None
    return None


def _barge_in_threshold() -> int:
    """Return the RMS threshold for voice barge-in during speaker playback."""
    raw = os.environ.get("OPENJARVIS_BARGE_IN_THRESHOLD", "").strip()
    if raw:
        try:
            return max(100, int(raw))
        except ValueError:
            pass
    return _DEFAULT_BARGE_IN_THRESHOLD


def _poll_barge_in(
    mic_stream: Any,
    loud_frames: list[bytes],
    threshold: int,
) -> list[bytes] | None:
    """Read available mic chunks without blocking; return pre-roll if speech detected."""
    if mic_stream is None:
        return None
    try:
        avail = mic_stream.get_read_available()
        while avail >= _CHUNK:
            chunk = mic_stream.read(_CHUNK, exception_on_overflow=False)
            avail -= _CHUNK
            if _rms(chunk) > threshold:
                loud_frames.append(chunk)
                if len(loud_frames) >= _BARGE_IN_CONSECUTIVE_CHUNKS:
                    return list(loud_frames)
            else:
                loud_frames.clear()
    except Exception:
        return None
    return None


def _play_pcm_with_pyaudio(
    pcm_bytes: bytes,
    sample_rate: int,
    *,
    channels: int = 1,
    sampwidth: int = 2,
    barge_in: bool = False,
) -> None:
    """Play raw PCM bytes synchronously through PyAudio."""
    import pyaudio

    pa = pyaudio.PyAudio()
    stream = None
    mic_stream = None
    loud_frames: list[bytes] = []
    threshold = _barge_in_threshold()
    try:
        stream = pa.open(
            format=pa.get_format_from_width(sampwidth),
            channels=channels,
            rate=int(sample_rate),
            output=True,
        )
        if barge_in:
            try:
                mic_stream = pa.open(
                    format=pyaudio.paInt16,
                    channels=_CHANNELS,
                    rate=_SAMPLE_RATE,
                    input=True,
                    frames_per_buffer=_CHUNK,
                )
            except Exception:
                mic_stream = None
        frame_bytes = max(1, channels * sampwidth)
        chunk_bytes = _PLAY_CHUNK_FRAMES * frame_bytes
        for offset in range(0, len(pcm_bytes), chunk_bytes):
            action = _poll_playback_action()
            if action == "stop":
                raise KeyboardInterrupt
            if action == "interrupt":
                raise SpeechSkipped()
            pre_roll = _poll_barge_in(mic_stream, loud_frames, threshold)
            if pre_roll:
                raise SpeechSkipped(pre_roll_frames=pre_roll)
            stream.write(pcm_bytes[offset : offset + chunk_bytes])
    finally:
        if mic_stream is not None:
            try:
                mic_stream.stop_stream()
            finally:
                mic_stream.close()
        if stream is not None:
            try:
                stream.stop_stream()
            finally:
                stream.close()
        pa.terminate()


def _play_data(
    data: Any,
    sample_rate: int,
    *,
    channels: int = 1,
    sampwidth: int = 2,
    barge_in: bool = False,
) -> None:
    """Play decoded audio samples using sounddevice or PyAudio fallback."""
    preference = _audio_backend_preference()

    if preference == "pyaudio" or (barge_in and preference != "sounddevice"):
        try:
            pcm_bytes, ch, sw = (
                (bytes(data), channels, sampwidth)
                if isinstance(data, (bytes, bytearray, memoryview))
                else _samples_to_pcm16_bytes(data)
            )
            _play_pcm_with_pyaudio(
                pcm_bytes,
                sample_rate,
                channels=ch,
                sampwidth=sw,
                barge_in=barge_in,
            )
            return
        except ImportError:
            if preference == "pyaudio":
                raise RuntimeError(
                    "pyaudio is required for audio playback when OPENJARVIS_AUDIO_BACKEND=pyaudio. "
                    "Install with: pip install pyaudio"
                ) from None

    try:
        import sounddevice as sd
    except (ImportError, OSError):
        if preference == "sounddevice":
            raise RuntimeError(
                "sounddevice is required for audio playback. "
                "Install with: pip install sounddevice"
            ) from None
        try:
            pcm_bytes, ch, sw = (
                (bytes(data), channels, sampwidth)
                if isinstance(data, (bytes, bytearray, memoryview))
                else _samples_to_pcm16_bytes(data)
            )
            _play_pcm_with_pyaudio(pcm_bytes, sample_rate, channels=ch, sampwidth=sw)
        except ImportError:
            raise RuntimeError(
                "sounddevice or pyaudio is required for audio playback. "
                "Install with: pip install pyaudio"
            ) from None
        return

    try:
        try:
            sd.play(data, sample_rate)
            sd.wait()
        finally:
            sd.stop()
    except Exception as exc:
        if preference != "sounddevice" and _is_portaudio_error(sd, exc):
            try:
                pcm_bytes, ch, sw = (
                    (bytes(data), channels, sampwidth)
                    if isinstance(data, (bytes, bytearray, memoryview))
                    else _samples_to_pcm16_bytes(data)
                )
                _play_pcm_with_pyaudio(pcm_bytes, sample_rate, channels=ch, sampwidth=sw)
            except ImportError:
                raise exc from None
        else:
            raise


def _read_wav_source(source: str | Path | io.BytesIO) -> tuple[bytes, int, int, int]:
    """Decode WAV from a path or BytesIO using stdlib ``wave``."""
    with wave.open(str(source) if isinstance(source, (str, Path)) else source, "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sample_rate = wf.getframerate()
        frames = wf.readframes(wf.getnframes())
    return frames, sample_rate, channels, sampwidth


def play_audio_file(path: str | Path) -> None:
    """Decode and play an audio file using its own sample rate.

    Decode errors propagate. Encoded or corrupt file bytes must never be
    interpreted as raw PCM, unlike the raw-audio fallback in ``play_wav``.
    """
    try:
        import soundfile as sf
    except ImportError:
        sf = None

    if sf is not None:
        data, sample_rate = sf.read(str(path), dtype="float32")
        _play_data(data, sample_rate)
        return

    if str(path).lower().endswith(".wav"):
        frames, sample_rate, channels, sampwidth = _read_wav_source(path)
        if _audio_backend_preference() == "pyaudio" or sampwidth != 2:
            _play_data(frames, sample_rate, channels=channels, sampwidth=sampwidth)
            return
        try:
            import numpy as np
        except ImportError:
            _play_pcm_with_pyaudio(
                frames, sample_rate, channels=channels, sampwidth=sampwidth
            )
            return
        arr = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
        if channels > 1:
            arr = arr.reshape(-1, channels)
        _play_data(arr, sample_rate, channels=channels, sampwidth=sampwidth)
        return

    raise RuntimeError(
        "soundfile is required to decode non-WAV audio files. "
        "Install with: pip install 'openjarvis[speech]'"
    )


def play_wav(
    audio: bytes, sample_rate: int = 24000, *, barge_in: bool = False
) -> None:
    """Play raw WAV bytes through the default output device.

    If the bytes are a valid WAV file, sample rate is read from the header;
    otherwise ``sample_rate`` is used as a fallback.
    """
    try:
        import soundfile as sf
    except ImportError:
        sf = None

    if sf is not None:
        buf = io.BytesIO(audio)
        decoded: tuple[Any, int] | None = None
        try:
            decoded = sf.read(buf, dtype="float32")
        except Exception:
            decoded = None
        if decoded is not None:
            data, sr = decoded
            _play_data(data, sr, barge_in=barge_in)
            return

    wav_decoded: tuple[bytes, int, int, int] | None = None
    try:
        wav_decoded = _read_wav_source(io.BytesIO(audio))
    except Exception:
        wav_decoded = None

    if wav_decoded is not None:
        frames, sr, channels, sampwidth = wav_decoded
        if _audio_backend_preference() == "pyaudio" or barge_in or sampwidth != 2:
            _play_data(
                frames, sr, channels=channels, sampwidth=sampwidth, barge_in=barge_in
            )
            return
        try:
            import numpy as np
            import sounddevice as _sd  # noqa: F401
        except (ImportError, OSError):
            _play_pcm_with_pyaudio(
                frames, sr, channels=channels, sampwidth=sampwidth, barge_in=barge_in
            )
            return
        arr = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
        if channels > 1:
            arr = arr.reshape(-1, channels)
        _play_data(arr, sr, channels=channels, sampwidth=sampwidth, barge_in=barge_in)
        return

    # Fall back: treat as raw 16-bit mono PCM
    if _audio_backend_preference() == "pyaudio" or barge_in:
        _play_data(audio, sample_rate, channels=1, sampwidth=2, barge_in=barge_in)
        return

    try:
        import numpy as np
    except ImportError:
        _play_pcm_with_pyaudio(
            audio, sample_rate, channels=1, sampwidth=2, barge_in=barge_in
        )
        return

    n = len(audio) // 2
    data = np.array(struct.unpack(f"{n}h", audio[: n * 2]), dtype="float32") / 32768.0
    _play_data(data, sample_rate, barge_in=barge_in)


__all__ = ["SpeechSkipped", "play_audio_file", "play_wav", "record_until_silence"]
