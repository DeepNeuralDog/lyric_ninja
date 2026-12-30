# AGENTS.md - Lyric Ninja

> Quick-start guide for AI agents and developers.

## What This Does

Lyric Ninja aligns lyrics to audio. Give it a song and lyrics text, get back time-synchronized lyrics.

```
Audio + Lyrics → Vocal Separation → Speech Recognition → Alignment → Synced Output
```

## Project Structure

```
lyric_ninja/
├── __init__.py    # Package exports (just LyricAligner)
├── aligner.py     # Core alignment logic
└── cli.py         # Command-line interface
tests/
└── test_aligner.py  # Unit and mocked pipeline tests
data/
├── songs/Papercut.mp3
└── raw_lyrics/Papercut.txt  # Sample input pair for end-to-end testing
```

Three package modules plus tests. `pyproject.toml` defines dependencies and the `lyric-ninja` console script.

## How It Works

### Step 1: Vocal Separation
Uses **Demucs** (`htdemucs` by default) to isolate vocals from the audio track.
Audio is resampled to the separator's sample rate and converted to stereo if needed.

### Step 2: Speech Recognition
Uses **Wav2Vec2** (`WAV2VEC2_ASR_BASE_960H`) to get character-level probabilities from the vocals.
Stereo audio is downmixed to mono and resampled to 16 kHz before inference.

Important label details from `bundle.get_labels()`:

- Index `0` (`"-"`) is the **CTC blank token** — use `blank_id=0`.
- `"|"` is the **word separator**, not the blank token.
- Only letters (`A-Z`) and apostrophe (`'`) are valid lyric characters.

### Step 3: Alignment (Dynamic Programming)
Lyrics are cleaned and aligned to the audio:

1. Parenthetical/bracketed text is removed and text is uppercased.
2. Words are filtered to valid characters (the `|` separator is excluded from words).
3. The transcript is joined with `|` separators (`"|WORD|WORD|..."`).
4. A trellis/monotonic DP finds the best token-to-frame path.

```python
# Build a grid of scores
grid = build_alignment_grid(probabilities, tokens, blank_id)

# Trace the best path through the grid
path = trace_alignment_path(grid, probabilities, tokens, blank_id)

# Group into characters, then words
characters = group_into_characters(path, transcript)
words = group_into_words(characters)
```

Frame indices are converted to seconds using the ratio between the original audio length and the number of speech-model frames.

### Step 4: Output
Creates `.lrc` files and/or embeds lyrics in audio metadata:

- LRC file: `output/lrc/<song_name>.lrc` (timestamps rounded to centiseconds)
- Synced audio: `output/synced/<song_name>_synced.<ext>`
  - MP3: ID3 `USLT` tag
  - M4A/MP4/AAC: `©lyr` atom
  - Other formats: embedding is skipped with a message

## Key Functions in `aligner.py`

| Function | Purpose |
|----------|---------|
| `build_alignment_grid()` | Creates the dynamic programming grid |
| `trace_alignment_path()` | Finds the best alignment path |
| `group_into_characters()` | Combines frames into character segments |
| `group_into_words()` | Combines characters into words |
| `LyricAligner._prepare_transcript()` | Cleans lyrics and builds transcript + line metadata |
| `LyricAligner._get_speech_probabilities()` | Runs Wav2Vec2 and returns probabilities + frame ratio |
| `LyricAligner._align_lyrics_to_audio()` | Aligns transcript and returns timed words |
| `LyricAligner._create_lrc_content()` | Formats timed lines as LRC text |
| `LyricAligner._embed_lyrics_in_audio()` | Embeds LRC content into MP3/M4A metadata |
| `LyricAligner.process_song()` | Main entry point - does everything |

## Data Structures

```python
@dataclass
class AlignmentPoint:
    token_index: int   # Position in transcript
    time_index: int    # Position in audio
    score: float       # Confidence

@dataclass
class TextSegment:
    text: str          # Character or word
    start_frame: int   # Start position
    end_frame: int     # End position
    score: float       # Confidence

@dataclass
class TimedLine:
    text: str          # Full lyric line
    start_time: float  # Start in seconds
    end_time: float    # End in seconds
```

## CLI Usage

From the repo root (using `.venv/bin/lyric-ninja` if the venv is not activated):

```bash
# Create LRC file
lyric-ninja song.mp3 lyrics.txt --create_lrc

# Embed in audio + create LRC
lyric-ninja song.mp3 lyrics.txt --create_lrc --embed_lyrics

# With metadata and custom output directory
lyric-ninja song.mp3 lyrics.txt --create_lrc --embed_lyrics \
    --artist "Artist" --title "Song" --album "Album" \
    --output_dir output

# Sample data
lyric-ninja data/songs/Papercut.mp3 data/raw_lyrics/Papercut.txt \
    --create_lrc --embed_lyrics \
    --artist "Linkin Park" --title "Papercut" --album "Hybrid Theory"
```

Options:

| Option | Description | Default |
|--------|-------------|---------|
| `--output_dir` | Output directory | `output` |
| `--create_lrc` | Create LRC file | Off |
| `--embed_lyrics` | Embed lyrics in audio | Off |
| `--title` | Song title | Filename |
| `--artist` | Artist name | Unknown Artist |
| `--album` | Album name | Unknown Album |
| `--separator_model` | Demucs model | `htdemucs` |

## Library Usage

```python
from lyric_ninja import LyricAligner

aligner = LyricAligner()

result = aligner.process_song(
    audio_path="song.mp3",
    lyrics_path="lyrics.txt",
    create_lrc=True,
)

print(result["lrc_file"])          # Path to .lrc file
print(result["synced_audio_file"]) # Path to synced audio or None
print(result["timed_lines"])       # List of {text, start, end}
```

`process_song()` returns `None` on failure.

## Device Selection

Automatic:
- **CUDA GPU**: Both separation and recognition on GPU
- **Apple Silicon**: Separation on MPS, recognition on CPU
- **CPU only**: Everything on CPU

## Dependencies

Core:
- `torch` / `torchaudio` - Models and audio
- `soundfile` - TorchAudio audio I/O backend (required to load MP3/audio files)
- `demucs` - Vocal separation
- `numba` - JIT compilation for speed
- `mutagen` - Audio metadata
- `scipy` - Math functions

Dev extras (`uv sync --extra dev`):
- `pytest`, `ruff`, `mypy`

## Common Issues

### `No audio I/O backend is available`
`torchaudio` 2.1 needs `soundfile` installed to load audio. Run `uv sync` so the
dependency from `pyproject.toml` is installed; do not remove `soundfile` from
dependencies.

### Missing dev tools after `uv sync`
Plain `uv sync` installs only runtime dependencies. Use `uv sync --extra dev`
before running tests/lint/type checks.

### Memory
Demucs uses a lot of memory. The aligner calls `_free_memory()` after separation.

### Empty Results
- Check lyrics have valid characters (`A-Z`, apostrophe)
- Check audio has clear vocals
- Try a different separator model

### First Run Slow
- Normal - Wav2Vec2 (~360 MB) and Demucs (~80 MB) weights download to
  `~/.cache/torch/hub/checkpoints/` on first run.
- Numba compiles the alignment functions on first use (~5 seconds).
- On Apple Silicon, vocal separation on MPS takes roughly 2 minutes for a 3-minute song.

### Known Limitation
The first lyric line can occasionally latch onto noise in a long instrumental intro;
subsequent lines typically align accurately.

## Development

```bash
# Install (with dev tools)
uv sync --extra dev
# or
pip install -e ".[dev]"

# Test
uv run pytest

# Lint / format
uv run ruff check .
uv run ruff format --check lyric_ninja tests

# Type check
uv run mypy lyric_ninja

# Validate lockfile
uv lock --check
```

Tests are offline and use synthetic emissions/mocks, apart from the MP3 embedding test which reuses the sample file in `data/songs/Papercut.mp3`.

## Files

| File | Lines | Purpose |
|------|-------|---------|
| `aligner.py` | ~790 | All alignment logic |
| `cli.py` | ~160 | Command-line interface |
| `__init__.py` | ~25 | Package exports |
| `tests/test_aligner.py` | ~240 | Automated tests |
