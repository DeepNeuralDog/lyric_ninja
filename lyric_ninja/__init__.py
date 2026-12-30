"""
Lyric Ninja - Automatic lyric-to-audio alignment.

This library aligns lyrics to audio using machine learning.
It separates vocals, runs speech recognition, and uses dynamic
programming to find the best alignment.

Quick Start:
    from lyric_ninja import LyricAligner

    aligner = LyricAligner()
    result = aligner.process_song(
        audio_path="song.mp3",
        lyrics_path="lyrics.txt",
        create_lrc=True,
    )

    print(result["lrc_file"])
"""

__version__ = "0.1.0"
__author__ = "Md. Hasibul Hasan"

from .aligner import LyricAligner

__all__ = ["LyricAligner"]
