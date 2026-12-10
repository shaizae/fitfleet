"""The end-of-run sound (fitfleet/utils/sound.py, BaseML.play_sound): rendered and triggered, never played."""
import io
import wave

import pandas as pd
import pytest
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression

import fitfleet.base as base
from fitfleet.base import BaseML
from fitfleet.classification import Classification
from fitfleet.utils.sound import Sound


@pytest.mark.parametrize("sound", [s for s in Sound if s.notes])
def test_wav_bytes_is_a_16_bit_mono_wav(sound):
    with wave.open(io.BytesIO(sound.wav_bytes(rate=8000))) as f:
        assert (f.getnchannels(), f.getsampwidth(), f.getframerate()) == (1, 2, 8000)
        last_note_end = max(start + length for _, start, length in sound.notes)
        assert f.getnframes() == int((last_note_end + 0.05) * 8000)


def test_none_and_bell_have_no_wav():
    assert Sound.none.wav_bytes() == Sound.bell.wav_bytes() == b""


def test_play_sound_plays_the_wav_or_rings_the_bell(monkeypatch, capsys):
    played = []
    monkeypatch.setattr(base, "play_wav", lambda data: played.append(data) or True)
    BaseML.play_sound("ping")
    assert len(played) == 1 and played[0].startswith(b"RIFF") and capsys.readouterr().out == ""
    monkeypatch.setattr(base, "play_wav", lambda data: False)  # no player: the terminal bell
    BaseML.play_sound(Sound.chime)
    BaseML.play_sound(Sound.bell)
    BaseML.play_sound(Sound.none)
    assert capsys.readouterr().out == "\a\a"
    monkeypatch.setattr(base, "play_wav", lambda data: 1 / 0)
    BaseML.play_sound("ping")  # never raises
    BaseML.play_sound("no such sound")


def test_finished_runs_play_the_sound_once_at_exit(monkeypatch):
    heard = []
    monkeypatch.setattr(BaseML, "play_sound", staticmethod(heard.append))
    data = load_iris()
    with Classification(sound="ping") as run:
        run.set(pd.DataFrame(data.data), data.target, [LogisticRegression(max_iter=500)])
        run.train_test_split()
        run.train_test_split()  # a second run re-arms the same sound
        assert heard == []
    assert heard == [Sound.ping]
