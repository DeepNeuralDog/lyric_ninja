"""
Command-line interface for Lyric Ninja.

Usage:
    lyric-ninja song.mp3 lyrics.txt --create_lrc
    lyric-ninja song.mp3 lyrics.txt --create_lrc --embed_lyrics --artist "Artist"
"""

import argparse
import os
import sys
from time import time

from .aligner import LyricAligner


def main() -> None:
    """Main entry point for the CLI."""
    parser = argparse.ArgumentParser(
        description="Align lyrics with audio using machine learning",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  lyric-ninja song.mp3 lyrics.txt --create_lrc
  lyric-ninja song.mp3 lyrics.txt --create_lrc --embed_lyrics
  lyric-ninja song.mp3 lyrics.txt --create_lrc --artist "Artist" --title "Song"
        """,
    )

    # Required arguments
    parser.add_argument(
        "audio_file",
        type=str,
        help="Path to the audio file (mp3, m4a, wav, etc.)",
    )
    parser.add_argument(
        "lyrics_file",
        type=str,
        help="Path to the lyrics text file",
    )

    # Output options
    parser.add_argument(
        "--output_dir",
        type=str,
        default="output",
        help="Directory for output files (default: output)",
    )
    parser.add_argument(
        "--create_lrc",
        action="store_true",
        help="Create an LRC lyrics file",
    )
    parser.add_argument(
        "--embed_lyrics",
        action="store_true",
        help="Embed lyrics into the audio file",
    )

    # Metadata options
    parser.add_argument(
        "--title",
        type=str,
        help="Song title (default: filename)",
    )
    parser.add_argument(
        "--artist",
        type=str,
        default="Unknown Artist",
        help="Artist name (default: Unknown Artist)",
    )
    parser.add_argument(
        "--album",
        type=str,
        default="Unknown Album",
        help="Album name (default: Unknown Album)",
    )

    # Processing options
    parser.add_argument(
        "--separator_model",
        type=str,
        default="htdemucs",
        help="Demucs model for vocal separation (default: htdemucs)",
    )

    args = parser.parse_args()

    # Validate inputs
    if not os.path.isfile(args.audio_file):
        print(f"Error: Audio file not found: {args.audio_file}", file=sys.stderr)
        sys.exit(1)

    if not os.path.isfile(args.lyrics_file):
        print(f"Error: Lyrics file not found: {args.lyrics_file}", file=sys.stderr)
        sys.exit(1)

    if not args.create_lrc and not args.embed_lyrics:
        print("Warning: No output selected. Use --create_lrc and/or --embed_lyrics")
        print("Running alignment anyway...")

    # Determine song name and title
    song_name = os.path.splitext(os.path.basename(args.audio_file))[0]
    title = args.title or song_name

    # Create output directory
    try:
        os.makedirs(args.output_dir, exist_ok=True)
    except OSError as e:
        print(f"Error: Cannot create output directory: {e}", file=sys.stderr)
        sys.exit(1)

    # Initialize aligner
    print(f"Processing: {title}")
    print("-" * 40)

    try:
        aligner = LyricAligner(
            output_dir=args.output_dir,
            vocal_separator_model=args.separator_model,
        )
    except Exception as e:
        print(f"Error initializing aligner: {e}", file=sys.stderr)
        sys.exit(1)

    # Process the song
    start_time = time()

    result = aligner.process_song(
        audio_path=args.audio_file,
        lyrics_path=args.lyrics_file,
        song_name=song_name,
        title=title,
        artist=args.artist,
        album=args.album,
        create_lrc=args.create_lrc,
        embed_lyrics=args.embed_lyrics,
    )

    elapsed = time() - start_time

    # Report results
    print("-" * 40)

    if result is None:
        print(f"Failed to process {title}", file=sys.stderr)
        sys.exit(1)

    print(f"Completed in {elapsed:.1f} seconds")

    if result.get("lrc_file"):
        print(f"LRC file: {result['lrc_file']}")

    if result.get("synced_audio_file"):
        print(f"Synced audio: {result['synced_audio_file']}")

    print(f"Aligned {len(result.get('timed_lines', []))} lines")


if __name__ == "__main__":
    main()
