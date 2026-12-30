# Lyric Ninja

Automatic lyric-to-audio alignment using machine learning.

Give it a song and lyrics, get back perfectly synchronized `.lrc` files.

## How It Works

```
Audio + Lyrics → Vocal Separation → Speech Recognition → Alignment → Synced Lyrics
```

1. **Demucs** separates vocals from the music
2. **Wav2Vec2** converts vocals to character probabilities  
3. **Dynamic programming** aligns lyrics to the audio
4. Output as `.lrc` file or embedded in audio metadata

## Installation

```bash
pip install git+https://github.com/DeepNeuralDog/lyric_ninja.git
```

Or with uv:
```bash
uv add git+https://github.com/DeepNeuralDog/lyric_ninja.git
```

**Requires:** Python 3.10+

## Quick Start

### Command Line

```bash
# Create an LRC file
lyric-ninja song.mp3 lyrics.txt --create_lrc

# Create LRC and embed in audio
lyric-ninja song.mp3 lyrics.txt --create_lrc --embed_lyrics

# With metadata
lyric-ninja song.mp3 lyrics.txt --create_lrc \
    --artist "Artist Name" \
    --title "Song Title" \
    --album "Album Name"
```

### Python

```python
from lyric_ninja import LyricAligner

aligner = LyricAligner()

result = aligner.process_song(
    audio_path="song.mp3",
    lyrics_path="lyrics.txt",
    create_lrc=True,
)

print(result["lrc_file"])  # output/lrc/song.lrc
```

## CLI Options

| Option | Description | Default |
|--------|-------------|---------|
| `--output_dir` | Output directory | `output` |
| `--create_lrc` | Create LRC file | Off |
| `--embed_lyrics` | Embed in audio | Off |
| `--artist` | Artist name | Unknown Artist |
| `--title` | Song title | Filename |
| `--album` | Album name | Unknown Album |
| `--separator_model` | Demucs model | htdemucs |

## Output Format

### LRC File
```
[ar:Artist Name]
[ti:Song Title]  
[al:Album Name]
[by:LyricNinja]

[00:18.45]First line of lyrics
[00:21.32]Second line of lyrics
```

### Embedded Lyrics
- **MP3**: ID3 USLT tag
- **M4A/MP4**: `©lyr` atom

## Project Structure

```
lyric_ninja/
├── __init__.py    # Exports LyricAligner
├── aligner.py     # Core alignment logic
└── cli.py         # Command-line interface
```

## Requirements

- `torch` / `torchaudio` - Neural network models
- `demucs` - Vocal separation
- `numba` - Fast alignment
- `mutagen` - Audio metadata
- `soundfile` - Audio I/O backend for torchaudio
- `scipy` - Math functions

## Hardware

| Device | Vocal Separation | Speech Recognition |
|--------|------------------|-------------------|
| NVIDIA GPU | CUDA | CUDA |
| Apple Silicon | MPS | CPU |
| CPU | CPU | CPU |

## Troubleshooting

**Empty output?**
- Check lyrics contain letters (A-Z)
- Ensure audio has clear vocals

**Slow first run?**
- Normal - Numba compiles on first use (~5 seconds)

**Out of memory?**
- Demucs needs ~4GB RAM
- Process one song at a time

## Development

```bash
git clone https://github.com/DeepNeuralDog/lyric_ninja.git
cd lyric_ninja
uv sync --extra dev  # or: pip install -e ".[dev]"

# Run tests
pytest

# Lint
ruff check .
```

## License

MIT
