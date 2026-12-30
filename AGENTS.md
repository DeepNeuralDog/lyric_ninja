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
```

That's it. Three package modules plus tests.

## How It Works

### Step 1: Vocal Separation
Uses **Demucs** to isolate vocals from the audio track.

### Step 2: Speech Recognition
Uses **Wav2Vec2** to get character-level probabilities from the vocals.

### Step 3: Alignment (Dynamic Programming)
Uses a trellis-based algorithm to find the best match between lyrics and audio:

```python
# Build a grid of scores
grid = build_alignment_grid(probabilities, tokens)

# Trace the best path through the grid
path = trace_alignment_path(grid, probabilities, tokens)

# Group into characters, then words
characters = group_into_characters(path, transcript)
words = group_into_words(characters)
```

### Step 4: Output
Creates `.lrc` files or embeds lyrics in audio metadata.

## Key Functions in `aligner.py`

| Function | Purpose |
|----------|---------|
| `build_alignment_grid()` | Creates the dynamic programming grid |
| `trace_alignment_path()` | Finds the best alignment path |
| `group_into_characters()` | Combines frames into character segments |
| `group_into_words()` | Combines characters into words |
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

```bash
# Create LRC file
lyric-ninja song.mp3 lyrics.txt --create_lrc

# Embed in audio + create LRC
lyric-ninja song.mp3 lyrics.txt --create_lrc --embed_lyrics

# With metadata
lyric-ninja song.mp3 lyrics.txt --create_lrc \
    --artist "Artist" --title "Song" --album "Album"
```

## Library Usage

```python
from lyric_ninja import LyricAligner

aligner = LyricAligner()

result = aligner.process_song(
    audio_path="song.mp3",
    lyrics_path="lyrics.txt",
    create_lrc=True,
)

print(result["lrc_file"])        # Path to .lrc file
print(result["timed_lines"])     # List of {text, start, end}
```

## Device Selection

Automatic:
- **CUDA GPU**: Both separation and recognition on GPU
- **Apple Silicon**: Separation on MPS, recognition on CPU
- **CPU only**: Everything on CPU

## Dependencies

Core:
- `torch` / `torchaudio` - Models and audio
- `demucs` - Vocal separation
- `numba` - JIT compilation for speed
- `mutagen` - Audio metadata
- `scipy` - Math functions

## Common Issues

### Memory
Demucs uses a lot of memory. The aligner calls `_free_memory()` after separation.

### Empty Results
- Check lyrics have valid characters (A-Z, spaces)
- Check audio has clear vocals
- Try a different separator model

### First Run Slow
Normal - Numba compiles the alignment functions (~5 seconds).

## Development

```bash
# Install
uv sync --extra dev
# or
pip install -e ".[dev]"

# Test
pytest

# Lint
ruff check .

# Type check
mypy lyric_ninja
```

## Files

| File | Lines | Purpose |
|------|-------|---------|
| `aligner.py` | ~760 | All alignment logic |
| `cli.py` | ~160 | Command-line interface |
| `__init__.py` | ~25 | Package exports |
| `tests/test_aligner.py` | ~230 | Automated tests |
