"""Timing behavior for microphone silence detection."""

from __future__ import annotations

import struct
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from openjarvis.speech.voice_io import play_audio_file, play_wav, record_until_silence


class _FakeStream:
    def __init__(self, frames: list[bytes]) -> None:
        self.frames = iter(frames)
        self.reads = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return None

    def read(self, chunk: int):
        self.reads += 1
        return next(self.frames), False


def _install_audio(monkeypatch, stream: _FakeStream) -> None:
    fake_sd = SimpleNamespace(RawInputStream=lambda **kwargs: stream)
    monkeypatch.setitem(sys.modules, "numpy", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "sounddevice", fake_sd)


def test_initial_silence_stops_at_startup_timeout(monkeypatch) -> None:
    silence = bytes(1024 * 2)
    stream = _FakeStream([silence] * 30)
    _install_audio(monkeypatch, stream)

    record_until_silence(
        sample_rate=1024,
        startup_silence_seconds=2,
        max_seconds=30,
    )

    assert stream.reads == 2


def test_post_speech_uses_normal_silence_window(monkeypatch) -> None:
    speech = struct.pack("1024h", *([1000] * 1024))
    silence = bytes(1024 * 2)
    stream = _FakeStream([speech, silence, silence, silence])
    _install_audio(monkeypatch, stream)

    record_until_silence(
        sample_rate=1024,
        silence_seconds=2,
        startup_silence_seconds=1,
        max_seconds=30,
    )

    assert stream.reads == 3


def _install_playback(monkeypatch, read):
    device = SimpleNamespace(play=Mock(), wait=Mock(), stop=Mock())
    monkeypatch.setitem(sys.modules, "sounddevice", device)
    monkeypatch.setitem(sys.modules, "soundfile", SimpleNamespace(read=read))
    return device


def test_play_audio_file_uses_the_decoded_sample_rate(tmp_path, monkeypatch):
    samples = object()
    read = Mock(return_value=(samples, 44100))
    device = _install_playback(monkeypatch, read)
    path = tmp_path / "digest.mp3"

    play_audio_file(path)

    read.assert_called_once_with(str(path), dtype="float32")
    device.play.assert_called_once_with(samples, 44100)
    device.wait.assert_called_once()
    device.stop.assert_called_once()


def test_play_audio_file_does_not_treat_decode_failures_as_raw_pcm(monkeypatch):
    device = _install_playback(
        monkeypatch, Mock(side_effect=RuntimeError("unsupported audio"))
    )
    with pytest.raises(RuntimeError, match="unsupported audio"):
        play_audio_file("invalid.mp3")
    device.play.assert_not_called()


@pytest.mark.parametrize(
    "failure", [RuntimeError("device failed"), KeyboardInterrupt()]
)
def test_play_audio_file_stops_on_failure_or_interrupt(monkeypatch, failure):
    device = _install_playback(monkeypatch, Mock(return_value=(object(), 16000)))
    device.wait.side_effect = failure
    with pytest.raises(type(failure)):
        play_audio_file("digest.wav")
    device.stop.assert_called_once()


class _FakePyAudioStream:
    def __init__(self, frames: list[bytes] | None = None) -> None:
        self._frames = iter(frames or [])
        self.written: list[bytes] = []
        self.stopped = False
        self.closed = False

    def read(self, chunk: int, exception_on_overflow: bool = False) -> bytes:
        return next(self._frames)

    def write(self, data: bytes) -> None:
        self.written.append(data)

    def stop_stream(self) -> None:
        self.stopped = True

    def close(self) -> None:
        self.closed = True


def _install_fake_pyaudio(monkeypatch, stream: _FakePyAudioStream):
    opened: list[dict] = []
    terminated = [False]

    class _FakePyAudio:
        def open(self, **kwargs):
            opened.append(kwargs)
            return stream

        def get_format_from_width(self, width: int) -> int:
            return width

        def terminate(self) -> None:
            terminated[0] = True

    fake_pa = SimpleNamespace(paInt16=8, PyAudio=_FakePyAudio)
    monkeypatch.setitem(sys.modules, "pyaudio", fake_pa)
    return opened, terminated


def test_record_falls_back_to_pyaudio_when_sounddevice_missing(monkeypatch) -> None:
    silence = bytes(1024 * 2)
    stream = _FakePyAudioStream([silence] * 5)
    opened, terminated = _install_fake_pyaudio(monkeypatch, stream)
    monkeypatch.setitem(sys.modules, "sounddevice", None)

    wav_bytes = record_until_silence(
        sample_rate=1024,
        startup_silence_seconds=2,
        max_seconds=30,
    )

    assert wav_bytes[:4] == b"RIFF"
    assert opened and opened[0]["input"] is True
    assert stream.stopped is True
    assert stream.closed is True
    assert terminated[0] is True


def test_record_falls_back_to_pyaudio_on_portaudio_error(monkeypatch) -> None:
    class _FakePortAudioError(Exception):
        pass

    def _fail_stream(**kwargs):
        raise _FakePortAudioError("no default device")

    fake_sd = SimpleNamespace(
        PortAudioError=_FakePortAudioError,
        RawInputStream=_fail_stream,
    )
    monkeypatch.setitem(sys.modules, "sounddevice", fake_sd)

    speech = struct.pack("1024h", *([1000] * 1024))
    silence = bytes(1024 * 2)
    stream = _FakePyAudioStream([speech, silence, silence])
    opened, terminated = _install_fake_pyaudio(monkeypatch, stream)

    wav_bytes = record_until_silence(
        sample_rate=1024,
        silence_seconds=2,
        startup_silence_seconds=1,
        max_seconds=30,
    )

    assert wav_bytes[:4] == b"RIFF"
    assert len(opened) == 1
    assert stream.closed is True
    assert terminated[0] is True


def test_play_wav_with_pyaudio_backend_env(monkeypatch) -> None:
    import io
    import wave

    monkeypatch.setenv("OPENJARVIS_AUDIO_BACKEND", "pyaudio")
    monkeypatch.setitem(sys.modules, "soundfile", None)
    stream = _FakePyAudioStream()
    opened, terminated = _install_fake_pyaudio(monkeypatch, stream)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x01\x00" * 16)

    play_wav(buf.getvalue())

    assert opened and opened[0]["output"] is True
    assert opened[0]["rate"] == 16000
    assert b"".join(stream.written) == b"\x01\x00" * 16
    assert stream.stopped is True
    assert stream.closed is True
    assert terminated[0] is True


def test_play_audio_file_wav_via_pyaudio_without_soundfile(tmp_path, monkeypatch) -> None:
    import wave

    monkeypatch.setenv("OPENJARVIS_AUDIO_BACKEND", "pyaudio")
    monkeypatch.setitem(sys.modules, "soundfile", None)
    stream = _FakePyAudioStream()
    opened, terminated = _install_fake_pyaudio(monkeypatch, stream)

    wav_path = tmp_path / "test.wav"
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(22050)
        wf.writeframes(b"\x02\x00" * 8)

    play_audio_file(wav_path)

    assert opened and opened[0]["rate"] == 22050
    assert b"".join(stream.written) == b"\x02\x00" * 8
    assert stream.closed is True
    assert terminated[0] is True


def test_pyaudio_playback_stops_on_stop_or_interrupt(monkeypatch) -> None:
    from openjarvis.speech.voice_io import SpeechSkipped, _play_pcm_with_pyaudio

    stream = _FakePyAudioStream()
    _, terminated = _install_fake_pyaudio(monkeypatch, stream)

    monkeypatch.setattr(
        "openjarvis.speech.voice_io._poll_playback_action", lambda: "stop"
    )
    with pytest.raises(KeyboardInterrupt):
        _play_pcm_with_pyaudio(b"\x01\x00" * 100, 16000)
    assert stream.written == []
    assert stream.closed is True
    assert terminated[0] is True

    stream2 = _FakePyAudioStream()
    _, terminated2 = _install_fake_pyaudio(monkeypatch, stream2)
    monkeypatch.setattr(
        "openjarvis.speech.voice_io._poll_playback_action", lambda: "interrupt"
    )
    with pytest.raises(SpeechSkipped):
        _play_pcm_with_pyaudio(b"\x01\x00" * 100, 16000)
    assert stream2.written == []
    assert stream2.closed is True
    assert terminated2[0] is True


def test_barge_in_cuts_off_playback_with_preroll_and_passes_to_record(monkeypatch) -> None:
    from openjarvis.speech.voice_io import SpeechSkipped, _play_pcm_with_pyaudio

    loud = struct.pack("1024h", *([3000] * 1024))
    quiet = struct.pack("1024h", *([400] * 1024))

    class _BargeStream:
        def __init__(self, chunks: list[bytes]) -> None:
            self._chunks = chunks
            self.written: list[bytes] = []
            self.stopped = False
            self.closed = False

        def get_read_available(self) -> int:
            return len(self._chunks) * 1024

        def read(self, n: int, exception_on_overflow: bool = False) -> bytes:
            return self._chunks.pop(0)

        def write(self, data: bytes) -> None:
            self.written.append(data)

        def stop_stream(self) -> None:
            self.stopped = True

        def close(self) -> None:
            self.closed = True

    out_stream = _BargeStream([])
    in_stream = _BargeStream([quiet, loud, loud, loud])

    class _FakePA:
        def open(self, **kwargs):
            return in_stream if kwargs.get("input") else out_stream

        def get_format_from_width(self, width: int) -> int:
            return width

        def terminate(self) -> None:
            pass

    monkeypatch.setitem(sys.modules, "pyaudio", SimpleNamespace(paInt16=8, PyAudio=_FakePA))
    monkeypatch.setattr("openjarvis.speech.voice_io._poll_playback_action", lambda: None)

    with pytest.raises(SpeechSkipped) as exc_info:
        _play_pcm_with_pyaudio(b"\x01\x00" * 4096, 16000, barge_in=True)

    assert len(exc_info.value.pre_roll_frames) == 3
    assert out_stream.written == []
    assert in_stream.closed is True
    assert out_stream.closed is True

    # Verify initial_frames are preserved in record_until_silence
    silence = bytes(1024 * 2)
    fake_sd = SimpleNamespace(RawInputStream=lambda **kwargs: _FakeStream([silence, silence]))
    monkeypatch.setitem(sys.modules, "sounddevice", fake_sd)
    wav_bytes = record_until_silence(
        sample_rate=1024,
        silence_seconds=2,
        startup_silence_seconds=1,
        max_seconds=30,
        initial_frames=exc_info.value.pre_roll_frames,
    )
    assert wav_bytes[:4] == b"RIFF"
    assert len(wav_bytes) > len(loud) * 3
