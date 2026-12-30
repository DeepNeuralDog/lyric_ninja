from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from mutagen.id3 import USLT
from mutagen.mp3 import MP3

from lyric_ninja import LyricAligner
from lyric_ninja.aligner import (
    TimedLine,
    build_alignment_grid,
    group_into_characters,
    group_into_words,
    trace_alignment_path,
)


def make_aligner() -> LyricAligner:
    """Create an aligner without loading the speech recognition model."""
    aligner = object.__new__(LyricAligner)
    labels = ("-", "|", *"ABCDEFGHIJKLMNOPQRSTUVWXYZ", "'")
    aligner._labels = labels
    aligner._blank_token_id = 0
    aligner._char_to_token = {char: idx for idx, char in enumerate(labels) if idx != 0}
    return aligner


def make_logits(frames: list[int], num_classes: int = 4) -> np.ndarray:
    """One-hot logits with a high score at each frame's target class."""
    logits = np.full((1, len(frames), num_classes), -10.0, dtype=np.float32)
    for t, cls in enumerate(frames):
        logits[0, t, cls] = 10.0
    return logits


def test_alignment_grid_and_grouping():
    # Vocab: 0 = blank, 1 = "|", 2 = "A", 3 = "B"
    transcript = "|A|B|"
    tokens = [1, 2, 1, 3, 1]
    # Frames: blank, A, blank, "|", blank, B, blank
    emission = np.full((7, 4), -10.0, dtype=np.float32)
    for t, cls in enumerate([0, 2, 0, 1, 0, 3, 0]):
        emission[t, cls] = 0.0

    grid = build_alignment_grid(emission, tokens, blank_id=0)
    path = trace_alignment_path(grid, emission, tokens, blank_id=0)

    # Path is chronological and covers every frame
    assert len(path) == 7
    assert [p.time_index for p in path] == list(range(7))
    assert all(
        path[i].token_index <= path[i + 1].token_index for i in range(len(path) - 1)
    )

    characters = group_into_characters(path, transcript)
    words = group_into_words(characters)

    assert [(w.text, w.start_frame, w.end_frame) for w in words] == [
        ("A", 1, 3),
        ("B", 5, 6),
    ]


def test_prepare_transcript_filters_invalid_characters():
    aligner = make_aligner()

    transcript, metadata = aligner._prepare_transcript(
        [
            "Hello, world! (yeah)",
            "Don't stop | now",
            "!!! (ooh)",
        ]
    )

    assert transcript == "|HELLO|WORLD|DON'T|STOP|NOW|"
    assert metadata == [
        {"original_text": "Hello, world! (yeah)", "words": ["HELLO", "WORLD"]},
        {"original_text": "Don't stop | now", "words": ["DON'T", "STOP", "NOW"]},
    ]


def test_create_lrc_content_and_rounding():
    aligner = make_aligner()
    content = aligner._create_lrc_content(
        [
            TimedLine("First line", 65.5, 70.0),
            TimedLine("Second line", 59.999, 61.0),
        ],
        title="Song",
        artist="Artist",
        album="Album",
    )

    lines = content.split("\n")
    assert lines[:5] == [
        "[ar:Artist]",
        "[ti:Song]",
        "[al:Album]",
        "[by:LyricNinja]",
        "[offset:0]",
    ]
    assert "[01:05.50]First line" in lines
    # Rounds up to a valid 01:00.00 instead of producing 00:60.00
    assert "[01:00.00]Second line" in lines


def test_align_lyrics_to_audio_converts_frames_to_seconds():
    aligner = make_aligner()
    # 7 frames with 10 ms each at 16 kHz
    aligner._get_speech_probabilities = lambda audio, sample_rate: (
        make_logits([0, 2, 0, 1, 0, 3, 0]),
        160.0,
    )

    timed_words = aligner._align_lyrics_to_audio(
        np.zeros(16000, dtype=np.float32), "|A|B|", 16000
    )

    assert timed_words == [
        {"text": "A", "start": 0.01, "end": 0.03},
        {"text": "B", "start": 0.05, "end": 0.06},
    ]


def test_process_song_maps_words_back_to_lines(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    aligner = make_aligner()
    aligner._separator_model = "htdemucs"
    aligner._separator_device = "cpu"
    aligner._lrc_dir = str(tmp_path / "lrc")
    aligner._synced_audio_dir = str(tmp_path / "synced")
    Path(aligner._lrc_dir).mkdir()
    Path(aligner._synced_audio_dir).mkdir()

    class FakeSeparator:
        samplerate = 44100

        def __init__(self, model=None):
            self.model = model

        def update_parameter(self, **kwargs):
            pass

        def separate_tensor(self, waveform):
            return None, {"vocals": torch.zeros(2, 44100)}

    monkeypatch.setattr("lyric_ninja.aligner.Separator", FakeSeparator)
    monkeypatch.setattr(
        "lyric_ninja.aligner.torchaudio.load",
        lambda path: (torch.zeros(2, 44100), 44100),
    )

    lyrics_path = tmp_path / "lyrics.txt"
    lyrics_path.write_text("Hello world\nSecond line\n", encoding="utf-8")

    # Build synthetic emissions where each transcript token is emitted on
    # its own frame, with a blank frame between tokens.
    transcript = "|HELLO|WORLD|SECOND|LINE|"
    tokens = [aligner._char_to_token[c] for c in transcript]
    tokens_without_first = len(tokens) - 1
    num_frames = 2 * tokens_without_first
    num_classes = len(aligner._labels)
    logits = np.full((1, num_frames, num_classes), -10.0, dtype=np.float32)
    logits[0, 0, aligner._blank_token_id] = 10.0
    for j in range(1, len(tokens)):
        frame = 2 * j - 1
        logits[0, frame, tokens[j]] = 10.0
        if frame + 1 < num_frames:
            logits[0, frame + 1, aligner._blank_token_id] = 10.0

    aligner._get_speech_probabilities = lambda audio, sample_rate: (logits, 160.0)

    result = aligner.process_song(
        audio_path="fake.mp3",
        lyrics_path=str(lyrics_path),
        song_name="test",
        title="Test Song",
        artist="Test Artist",
        album="Test Album",
        create_lrc=True,
    )

    assert result is not None
    assert [line["text"] for line in result["timed_lines"]] == [
        "Hello world",
        "Second line",
    ]
    first, second = result["timed_lines"]
    assert 0 < first["start"] < first["end"] <= second["start"] < second["end"]
    assert result["lrc_file"] == str(tmp_path / "lrc" / "test.lrc")
    lrc_text = Path(result["lrc_file"]).read_text(encoding="utf-8")
    assert "[ti:Test Song]" in lrc_text
    assert "Hello world" in lrc_text
    assert "Second line" in lrc_text


def test_embed_lyrics_in_mp3(tmp_path: Path):
    aligner = make_aligner()
    aligner._synced_audio_dir = str(tmp_path)
    source = Path(__file__).parents[1] / "data" / "songs" / "Papercut.mp3"
    if not source.exists():
        pytest.skip("sample audio file is not available")

    output = aligner._embed_lyrics_in_audio(
        str(source),
        [TimedLine("Hello", 1.0, 2.0)],
        song_name="song",
        title="Title",
        artist="Artist",
        album="Album",
    )

    assert output == str(tmp_path / "song_synced.mp3")
    tags = MP3(output).tags
    assert tags is not None
    lyrics_tags = [tag for tag in tags.values() if isinstance(tag, USLT)]
    assert lyrics_tags
    assert "[00:01.00]Hello" in str(lyrics_tags[0])


def test_get_speech_probabilities_downmixes_and_resamples():
    aligner = object.__new__(LyricAligner)
    seen_inputs = []

    class FakeModel:
        def __call__(self, audio):
            seen_inputs.append(audio)
            return torch.zeros(1, 10, 4), None

    aligner._speech_bundle = SimpleNamespace(sample_rate=16000)
    aligner._speech_device = "cpu"
    aligner._speech_model = FakeModel()

    audio = torch.zeros(2, 4410)  # stereo, 0.1 s at 44.1 kHz
    probabilities, frame_ratio = aligner._get_speech_probabilities(audio, 44100)

    assert probabilities.shape == (1, 10, 4)
    assert frame_ratio == pytest.approx(4410 / 10)
    assert len(seen_inputs) == 1
    assert seen_inputs[0].shape == (1, 1600)
