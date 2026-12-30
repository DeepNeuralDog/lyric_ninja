"""
Lyric Aligner - Aligns lyrics to audio using speech recognition.

This module takes an audio file and lyrics text, then produces
time-synchronized lyrics by:
1. Separating vocals from the audio
2. Running speech recognition on the vocals
3. Aligning the lyrics to the recognized speech

Example:
    aligner = LyricAligner()
    result = aligner.process_song("song.mp3", "lyrics.txt")
"""

import gc
import os
import re
import shutil
from dataclasses import dataclass
from typing import Optional, cast

import numpy as np
import torch
import torchaudio
from demucs.api import Separator
from mutagen.id3 import ID3, USLT, Encoding
from mutagen.mp3 import MP3
from mutagen.mp4 import MP4
from numba import njit
from scipy.special import log_softmax

# =============================================================================
# DATA STRUCTURES
# =============================================================================


@dataclass
class AlignmentPoint:
    """A single point in the alignment path."""

    token_index: int  # Position in the transcript
    time_index: int  # Position in the audio frames
    score: float  # Confidence score


@dataclass
class TextSegment:
    """A segment of text with timing information."""

    text: str  # The character or word
    start_frame: int  # Starting frame number
    end_frame: int  # Ending frame number
    score: float  # Confidence score

    @property
    def duration(self) -> int:
        """Number of frames this segment spans."""
        return self.end_frame - self.start_frame


@dataclass
class TimedLine:
    """A lyric line with its timing."""

    text: str  # The lyric line
    start_time: float  # Start time in seconds
    end_time: float  # End time in seconds


# =============================================================================
# ALIGNMENT ALGORITHM (Dynamic Programming)
# =============================================================================


@njit
def _build_alignment_grid(
    emission: np.ndarray,
    tokens: list[int],
    blank_id: int,
) -> np.ndarray:
    """
    Build a trellis (grid) for finding the best alignment path.

    This uses dynamic programming to find how well the audio matches
    each position in the transcript.

    Args:
        emission: Speech recognition output probabilities (frames x vocab)
        tokens: The transcript converted to token IDs
        blank_id: ID of the blank/silence token

    Returns:
        A 2D grid where grid[time][token] = best score to reach that point
    """
    num_frames = emission.shape[0]
    num_tokens = len(tokens)

    # Initialize grid with negative infinity (impossible to reach)
    grid = np.full((num_frames, num_tokens), -np.inf, dtype=np.float32)

    # Handle edge cases
    if num_tokens < 2:
        if num_tokens > 0:
            grid[0, 0] = emission[0, blank_id]
        return grid

    # Starting positions
    grid[0, 0] = emission[0, blank_id]
    grid[0, 1] = emission[0, tokens[1]]

    # Fill the grid
    for time in range(1, num_frames):
        # First token can only come from staying in place
        grid[time, 0] = grid[time - 1, 0] + emission[time, blank_id]

        # Other tokens can come from staying or moving forward
        for token_pos in range(1, num_tokens):
            # Option 1: Stay at current token (emit blank)
            stay_score = grid[time - 1, token_pos] + emission[time, blank_id]

            # Option 2: Move from previous token
            move_score = (
                grid[time - 1, token_pos - 1] + emission[time, tokens[token_pos]]
            )

            # Take the better option
            grid[time, token_pos] = max(stay_score, move_score)

    return grid


@njit
def _trace_alignment_path(
    grid: np.ndarray,
    emission: np.ndarray,
    tokens: list[int],
    blank_id: int,
) -> list[tuple[int, int, float]]:
    """
    Trace back through the grid to find the best alignment path.

    Starts at the end and works backwards, choosing the best
    predecessor at each step.

    Args:
        grid: The alignment grid from _build_alignment_grid
        emission: Speech recognition output probabilities
        tokens: The transcript token IDs
        blank_id: ID of the blank token

    Returns:
        List of (token_index, time_index, score) tuples
    """
    # Start at the end
    time = grid.shape[0] - 1
    token_pos = grid.shape[1] - 1

    path: list[tuple[int, int, float]] = []
    path.append((token_pos, time, grid[time, token_pos]))

    # Trace back to the start
    while token_pos > 0 and time > 0:
        stay_score = grid[time - 1, token_pos] + emission[time, blank_id]
        move_score = grid[time - 1, token_pos - 1] + emission[time, tokens[token_pos]]

        time -= 1
        if move_score > stay_score:
            token_pos -= 1

        score = move_score if move_score > stay_score else stay_score
        path.append((token_pos, time, float(score)))

    # Handle remaining time at the start
    while time > 0:
        time -= 1
        path.append((0, time, float(grid[time, 0])))

    # Reverse to get chronological order
    return path[::-1]


def build_alignment_grid(
    emission: np.ndarray,
    tokens: list[int],
    blank_id: int = 0,
) -> np.ndarray:
    """Build the alignment grid (wrapper for JIT-compiled function)."""
    token_array = np.asarray(tokens, dtype=np.int64)
    return cast(
        np.ndarray,
        _build_alignment_grid(emission.astype(np.float32), token_array, blank_id),
    )


def trace_alignment_path(
    grid: np.ndarray,
    emission: np.ndarray,
    tokens: list[int],
    blank_id: int = 0,
) -> list[AlignmentPoint]:
    """Trace the best path through the alignment grid."""
    token_array = np.asarray(tokens, dtype=np.int64)
    raw_path = _trace_alignment_path(
        grid.astype(np.float32),
        emission.astype(np.float32),
        token_array,
        blank_id,
    )
    return [
        AlignmentPoint(token_idx, time_idx, score)
        for token_idx, time_idx, score in raw_path
    ]


def group_into_characters(
    path: list[AlignmentPoint],
    transcript: str,
) -> list[TextSegment]:
    """
    Group consecutive alignment points into character segments.

    Multiple frames often map to the same character. This function
    combines them into single segments with start/end times.

    Args:
        path: The alignment path from trace_alignment_path
        transcript: The original transcript string

    Returns:
        List of TextSegments, one per character
    """
    segments: list[TextSegment] = []
    i = 0

    while i < len(path):
        # Find all consecutive points with the same token
        start_idx = i
        while i < len(path) and path[start_idx].token_index == path[i].token_index:
            i += 1

        # Calculate average score for this segment
        total_score = sum(path[k].score for k in range(start_idx, i))
        avg_score = total_score / (i - start_idx)

        # Create the segment
        character = transcript[path[start_idx].token_index]
        segments.append(
            TextSegment(
                text=character,
                start_frame=path[start_idx].time_index,
                end_frame=path[i - 1].time_index + 1,
                score=avg_score,
            )
        )

    return segments


def group_into_words(
    character_segments: list[TextSegment],
    word_separator: str = "|",
) -> list[TextSegment]:
    """
    Combine character segments into word segments.

    Args:
        character_segments: List of single-character segments
        word_separator: Character used to separate words (default: "|")

    Returns:
        List of TextSegments, one per word
    """
    words: list[TextSegment] = []
    i = 0

    while i < len(character_segments):
        # Find the end of this word
        word_start = i
        while (
            i < len(character_segments) and character_segments[i].text != word_separator
        ):
            i += 1

        # Create word segment if we have characters
        if word_start != i:
            word_chars = character_segments[word_start:i]
            word_text = "".join(seg.text for seg in word_chars)

            # Weighted average score based on duration
            total_weighted = sum(seg.score * seg.duration for seg in word_chars)
            total_duration = sum(seg.duration for seg in word_chars)
            avg_score = total_weighted / total_duration

            words.append(
                TextSegment(
                    text=word_text,
                    start_frame=word_chars[0].start_frame,
                    end_frame=word_chars[-1].end_frame,
                    score=avg_score,
                )
            )

        # Skip the separator
        i += 1

    return words


# =============================================================================
# MAIN ALIGNER CLASS
# =============================================================================


class LyricAligner:
    """
    Aligns lyrics to audio using machine learning.

    This class handles the complete pipeline:
    1. Load and separate vocals from the audio
    2. Run speech recognition on the vocals
    3. Align the lyrics text to the speech
    4. Output synchronized lyrics (LRC file or embedded metadata)

    Example:
        aligner = LyricAligner()

        result = aligner.process_song(
            audio_path="song.mp3",
            lyrics_path="lyrics.txt",
            song_name="My Song",
            artist="Artist Name",
        )

        print(f"LRC file: {result['lrc_file']}")
    """

    # Characters that can be aligned (uppercase letters + separator)
    VALID_CHARACTERS = set("ABCDEFGHIJKLMNOPQRSTUVWXYZ'| ")

    def __init__(
        self,
        output_dir: str = "output",
        vocal_separator_model: str = "htdemucs",
    ) -> None:
        """
        Initialize the aligner.

        Args:
            output_dir: Directory for output files
            vocal_separator_model: Demucs model name for vocal separation
        """
        # Detect best available device
        if torch.cuda.is_available():
            self._separator_device = "cuda"
            self._speech_device = "cuda"
        elif torch.backends.mps.is_available():
            self._separator_device = "mps"
            self._speech_device = "cpu"  # MPS has issues with Wav2Vec2
        else:
            self._separator_device = "cpu"
            self._speech_device = "cpu"

        # Load speech recognition model
        self._speech_bundle = torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H
        self._speech_model = self._speech_bundle.get_model().to(self._speech_device)

        # Build character-to-token mapping. The first label returned by
        # get_labels() is the CTC blank token ("-" by default), not a
        # character that can appear in the transcript.
        self._labels = self._speech_bundle.get_labels()
        self._blank_token_id = self._labels.index("-")
        self._char_to_token = {
            char: idx
            for idx, char in enumerate(self._labels)
            if idx != self._blank_token_id
        }

        # Setup output directories
        self._output_dir = output_dir
        self._lrc_dir = os.path.join(output_dir, "lrc")
        self._synced_audio_dir = os.path.join(output_dir, "synced")
        os.makedirs(self._lrc_dir, exist_ok=True)
        os.makedirs(self._synced_audio_dir, exist_ok=True)

        # Store separator model name
        self._separator_model = vocal_separator_model

    def _free_memory(self) -> None:
        """Release GPU memory."""
        if self._separator_device == "mps":
            torch.mps.empty_cache()
        elif self._separator_device == "cuda":
            torch.cuda.empty_cache()
        gc.collect()

    def _get_speech_probabilities(
        self,
        audio: torch.Tensor | np.ndarray,
        sample_rate: int,
    ) -> tuple[np.ndarray, float]:
        """
        Run speech recognition to get character probabilities.

        Args:
            audio: Audio waveform
            sample_rate: Audio sample rate

        Returns:
            Tuple of (probabilities array, frame ratio)
        """
        original_length = audio.shape[-1]
        target_sample_rate = self._speech_bundle.sample_rate

        # Convert numpy to a float32 tensor if needed
        waveform = torch.as_tensor(audio, dtype=torch.float32)

        # Convert stereo to mono
        if waveform.ndim == 2 and waveform.shape[0] == 2:
            waveform = waveform.mean(dim=0, keepdim=True)

        # Resample if needed
        if sample_rate != target_sample_rate:
            resampler = torchaudio.transforms.Resample(sample_rate, target_sample_rate)
            waveform = resampler(waveform)

        # Run speech recognition
        waveform = waveform.to(self._speech_device)
        with torch.no_grad():
            emissions, _ = self._speech_model(waveform)

        probabilities = emissions.cpu().numpy()

        # Calculate how many audio samples per frame
        frame_ratio = original_length / probabilities.shape[1]

        return probabilities, frame_ratio

    def _align_lyrics_to_audio(
        self,
        audio: torch.Tensor | np.ndarray,
        transcript: str,
        sample_rate: int,
    ) -> list[dict]:
        """
        Align a transcript to audio and return word timings.

        Args:
            audio: Audio waveform (vocals only)
            transcript: Prepared transcript with word separators
            sample_rate: Audio sample rate

        Returns:
            List of dicts with 'text', 'start', 'end' for each word
        """
        try:
            # Get speech recognition output
            probabilities, frame_ratio = self._get_speech_probabilities(
                audio, sample_rate
            )

            # Convert to log probabilities
            log_probs = log_softmax(probabilities, axis=-1)[0]

            # Convert transcript to token IDs
            tokens = [self._char_to_token[char] for char in transcript]

            # Build alignment grid
            grid = build_alignment_grid(log_probs, tokens, self._blank_token_id)

            # Trace best path
            path = trace_alignment_path(grid, log_probs, tokens, self._blank_token_id)

            # Group into characters, then words
            characters = group_into_characters(path, transcript)
            words = group_into_words(characters)

            # Convert frames to seconds
            timed_words = [
                {
                    "text": word.text,
                    "start": (word.start_frame * frame_ratio) / sample_rate,
                    "end": (word.end_frame * frame_ratio) / sample_rate,
                }
                for word in words
            ]

            return timed_words

        except Exception as e:
            print(f"Error during alignment: {e}")
            return []

    def _prepare_transcript(self, lyrics_lines: list[str]) -> tuple[str, list[dict]]:
        """
        Convert lyrics to a format suitable for alignment.

        Args:
            lyrics_lines: List of lyric lines

        Returns:
            Tuple of (transcript string, line metadata)
        """
        all_words: list[str] = []
        line_metadata: list[dict] = []

        for line in lyrics_lines:
            # Remove parenthetical content and convert to uppercase
            clean_text = re.sub(r"\(.*?\)|\[.*?\]", " ", line).upper()

            # Extract words
            words = clean_text.split()

            # Keep only valid characters. "|" is reserved as the word
            # separator in the alignment transcript.
            clean_words = []
            for word in words:
                clean_word = "".join(
                    c for c in word if c in self._char_to_token and c != "|"
                )
                if clean_word:
                    clean_words.append(clean_word)

            if clean_words:
                line_metadata.append(
                    {
                        "original_text": line,
                        "words": clean_words,
                    }
                )
                all_words.extend(clean_words)

        # Join with separator
        transcript = "|" + "|".join(all_words) + "|"
        return transcript, line_metadata

    def _create_lrc_content(
        self,
        timed_lines: list[TimedLine],
        title: str,
        artist: str,
        album: str,
    ) -> str:
        """Create LRC format string."""
        lines = [
            f"[ar:{artist}]",
            f"[ti:{title}]",
            f"[al:{album}]",
            "[by:LyricNinja]",
            "[offset:0]",
            "",
        ]

        for timed_line in timed_lines:
            total_centiseconds = max(0, round(timed_line.start_time * 100))
            minutes, remainder = divmod(total_centiseconds, 6000)
            seconds, centiseconds = divmod(remainder, 100)
            timestamp = f"[{minutes:02d}:{seconds:02d}.{centiseconds:02d}]"
            lines.append(f"{timestamp}{timed_line.text}")

        return "\n".join(lines)

    def _save_lrc_file(
        self,
        timed_lines: list[TimedLine],
        song_name: str,
        title: str,
        artist: str,
        album: str,
    ) -> str:
        """Save lyrics to an LRC file."""
        lrc_content = self._create_lrc_content(timed_lines, title, artist, album)
        file_path = os.path.join(self._lrc_dir, f"{song_name}.lrc")

        with open(file_path, "w", encoding="utf-8") as f:
            f.write(lrc_content)

        return file_path

    def _embed_lyrics_in_audio(
        self,
        audio_path: str,
        timed_lines: list[TimedLine],
        song_name: str,
        title: str,
        artist: str,
        album: str,
    ) -> Optional[str]:
        """Embed synchronized lyrics into audio file metadata."""
        # Determine output path
        _, extension = os.path.splitext(audio_path)
        output_path = os.path.join(
            self._synced_audio_dir,
            f"{song_name}_synced{extension}",
        )

        # Copy original file
        shutil.copy2(audio_path, output_path)

        # Create LRC content
        lrc_content = self._create_lrc_content(timed_lines, title, artist, album)

        try:
            if extension.lower() == ".mp3":
                mp3_file = MP3(output_path, ID3=ID3)
                if mp3_file.tags is None:
                    mp3_file.add_tags()
                if mp3_file.tags is not None:
                    mp3_file.tags.add(
                        USLT(
                            encoding=Encoding.UTF8,
                            lang="eng",
                            desc="",
                            text=lrc_content,
                        )
                    )
                mp3_file.save()

            elif extension.lower() in [".m4a", ".mp4", ".aac"]:
                mp4_file = MP4(output_path)
                mp4_file["\xa9lyr"] = lrc_content
                mp4_file.save()

            else:
                print(f"Unsupported format for embedding: {extension}")
                return None

            return output_path

        except Exception as e:
            print(f"Error embedding lyrics: {e}")
            return None

    def process_song(
        self,
        audio_path: str,
        lyrics_path: str,
        song_name: Optional[str] = None,
        title: Optional[str] = None,
        artist: str = "Unknown Artist",
        album: str = "Unknown Album",
        create_lrc: bool = True,
        embed_lyrics: bool = False,
    ) -> Optional[dict]:
        """
        Process a song and generate synchronized lyrics.

        Args:
            audio_path: Path to the audio file
            lyrics_path: Path to the lyrics text file
            song_name: Name for output files (default: audio filename)
            title: Song title for metadata (default: song_name)
            artist: Artist name for metadata
            album: Album name for metadata
            create_lrc: Whether to create an LRC file
            embed_lyrics: Whether to embed lyrics in the audio file

        Returns:
            Dict with 'timed_lines', 'lrc_file', 'synced_audio_file'
            or None if processing failed
        """
        # Default song name from filename
        if song_name is None:
            song_name = os.path.splitext(os.path.basename(audio_path))[0]
        if title is None:
            title = song_name

        separator = None
        audio_waveform = None
        vocals = None

        try:
            # --- Load and prepare lyrics ---
            with open(lyrics_path, "r", encoding="utf-8") as f:
                lyrics_text = f.read().strip()

            if not lyrics_text:
                print(f"No lyrics found in {lyrics_path}")
                return None

            lyrics_lines = [
                line.strip() for line in lyrics_text.split("\n") if line.strip()
            ]
            transcript, line_metadata = self._prepare_transcript(lyrics_lines)

            if not transcript or transcript == "||":
                print(f"No valid characters for alignment in {lyrics_path}")
                return None

            # --- Separate vocals ---
            print("Separating vocals from audio...")
            separator = Separator(model=self._separator_model)
            separator.update_parameter(device=self._separator_device)

            audio_waveform, sample_rate = torchaudio.load(audio_path)

            # Resample if needed
            if sample_rate != separator.samplerate:
                resampler = torchaudio.transforms.Resample(
                    sample_rate, separator.samplerate
                )
                audio_waveform = resampler(audio_waveform)
                sample_rate = separator.samplerate

            # Convert mono to stereo if needed
            if audio_waveform.shape[0] == 1:
                audio_waveform = torch.cat([audio_waveform, audio_waveform], dim=0)

            # Separate
            audio_waveform = audio_waveform.to(self._separator_device)
            _, separated = separator.separate_tensor(audio_waveform)
            vocals = separated["vocals"].cpu()

            # Free memory
            del separator, audio_waveform, separated
            separator = None
            audio_waveform = None
            self._free_memory()
            print("Vocals separated. Starting alignment...")

            # --- Align lyrics ---
            word_timings = self._align_lyrics_to_audio(vocals, transcript, sample_rate)

            if not word_timings:
                print("Alignment failed - no word timings generated")
                return None

            # --- Map words back to lines ---
            timed_lines: list[TimedLine] = []
            word_cursor = 0

            for line_info in line_metadata:
                num_words = len(line_info["words"])

                if word_cursor + num_words > len(word_timings):
                    print(
                        f"Warning: Not enough words for line: {line_info['original_text']}"
                    )
                    break

                start_time = word_timings[word_cursor]["start"]
                end_time = word_timings[word_cursor + num_words - 1]["end"]

                timed_lines.append(
                    TimedLine(
                        text=line_info["original_text"],
                        start_time=start_time,
                        end_time=end_time,
                    )
                )

                word_cursor += num_words

            # --- Generate outputs ---
            lrc_file = None
            synced_audio = None

            if create_lrc:
                lrc_file = self._save_lrc_file(
                    timed_lines, song_name, title, artist, album
                )
                print(f"Created LRC file: {lrc_file}")

            if embed_lyrics:
                synced_audio = self._embed_lyrics_in_audio(
                    audio_path, timed_lines, song_name, title, artist, album
                )
                if synced_audio:
                    print(f"Created synced audio: {synced_audio}")

            return {
                "timed_lines": [
                    {"text": tl.text, "start": tl.start_time, "end": tl.end_time}
                    for tl in timed_lines
                ],
                "lrc_file": lrc_file,
                "synced_audio_file": synced_audio,
            }

        except Exception as e:
            print(f"Error processing {song_name}: {e}")
            return None

        finally:
            # Cleanup
            del separator, audio_waveform, vocals
            self._free_memory()
