"""Word-level merge antara STT dan speaker diarization."""

from dataclasses import dataclass

@dataclass(frozen=True)
class SpeakerTurn:
    """Satu segmen bicara dari seorang speaker."""
    speaker: str
    start: float
    end: float

MAX_SEGMENT_DURATION = 30.0  # detik, split jika segment terlalu panjang
MAX_GAP_SECONDS = 1.0  # detik, split jika ada jeda antar kata
SENTENCE_END_PUNCTUATION = (".", "!", "?")


@dataclass(frozen=True)
class LabeledWord:
    """Satu kata dari STT yang sudah diberi label speaker."""

    word: str
    start: float
    end: float
    speaker: str


@dataclass(frozen=True)
class MergedSegment:
    """Satu segmen transkrip dengan label speaker."""

    speaker: str
    start: float
    end: float
    text: str


def merge_transcript_and_diarization(
    stt_result: dict,
    diarization_turns: list[SpeakerTurn],
) -> list[MergedSegment]:
    """
    Merge word-level STT timestamps dengan speaker diarization turns.

    Strategi:
    1. Flatten semua words dari STT segments
    2. Assign speaker ke tiap word berdasarkan midpoint timestamp
    3. Jika word jatuh di gap antar turn, assign ke turn terdekat
    4. Group consecutive words dari speaker yang sama menjadi 1 segment
    """
    all_words = _flatten_words(stt_result)

    if not all_words:
        return _fallback_segment_level(stt_result, diarization_turns)

    labeled_words = _assign_speakers_to_words(all_words, diarization_turns)
    return _group_by_speaker(labeled_words)


def _flatten_words(stt_result: dict) -> list[dict]:
    """Flatten semua words dari STT segments ke satu list."""
    return [
        word
        for segment in stt_result["segments"]
        for word in segment.get("words", [])
    ]


def _fallback_segment_level(
    stt_result: dict, turns: list[SpeakerTurn]
) -> list[MergedSegment]:
    """Fallback jika tidak ada word-level timestamps: assign per segment."""
    return [
        MergedSegment(
            speaker=_find_speaker_by_overlap(seg["start"], seg["end"], turns),
            start=seg["start"],
            end=seg["end"],
            text=seg["text"],
        )
        for seg in stt_result["segments"]
    ]


def _assign_speakers_to_words(
    words: list[dict], turns: list[SpeakerTurn]
) -> list[LabeledWord]:
    """Assign speaker ke setiap word berdasarkan maximum overlap."""
    return [
        LabeledWord(
            word=word["word"],
            start=word["start"],
            end=word["end"],
            speaker=_find_speaker_by_overlap(
                start=word["start"],
                end=word["end"],
                turns=turns,
            ),
        )
        for word in words
    ]


def _find_speaker_at_time(time_point: float, turns: list[SpeakerTurn]) -> str:
    """
    Cari speaker yang aktif pada time_point tertentu.

    Jika word jatuh di gap antar turn, assign ke turn terdekat.
    """
    for turn in turns:
        if turn.start <= time_point <= turn.end:
            return turn.speaker

    return _find_nearest_speaker(time_point, turns)


def _find_nearest_speaker(time_point: float, turns: list[SpeakerTurn]) -> str:
    """Cari speaker dari turn dengan jarak waktu terkecil ke time_point."""
    if not turns:
        return "SPEAKER_00"
    return min(
        turns,
        key=lambda turn: min(
            abs(time_point - turn.start),
            abs(time_point - turn.end),
        ),
    ).speaker


def _find_speaker_by_overlap(
    start: float, end: float, turns: list[SpeakerTurn]
) -> str:
    """Cari speaker dengan overlap terbesar untuk range start-end.
    
    Jika overlap dengan seluruh turn adalah 0 (word di gap), 
    maka fall back ke speaker terdekat dengan midpoint word tersebut.
    """
    if not turns:
        return "SPEAKER_00"
        
    overlaps = [
        (turn, max(0.0, min(end, turn.end) - max(start, turn.start)))
        for turn in turns
    ]
    best_turn, max_overlap = max(overlaps, key=lambda x: x[1])
    if max_overlap > 0.0:
        return best_turn.speaker

    midpoint = (start + end) / 2.0
    return _find_nearest_speaker(midpoint, turns)


def _group_by_speaker(labeled_words: list[LabeledWord]) -> list[MergedSegment]:
    """
    Group consecutive words dari speaker yang sama jadi 1 segment.

    Smart grouping rules (selain speaker change):
    - Split jika segment melebihi MAX_SEGMENT_DURATION
    - Split jika gap antar words melebihi MAX_GAP_SECONDS
    """
    if not labeled_words:
        return []

    raw_segments = _split_into_raw_groups(labeled_words)
    return _refine_segments(raw_segments)


def _split_into_raw_groups(labeled_words: list[LabeledWord]) -> list[MergedSegment]:
    """Split words ke segments berdasarkan speaker change dan smart rules."""
    segments: list[MergedSegment] = []
    group_start = 0

    for i in range(1, len(labeled_words)):
        should_split = _should_split_group(
            current_word=labeled_words[i],
            previous_word=labeled_words[i - 1],
            group_start_time=labeled_words[group_start].start,
        )
        if should_split:
            segments.append(_build_segment(labeled_words[group_start:i]))
            group_start = i

    segments.append(_build_segment(labeled_words[group_start:]))
    return segments


def _should_split_group(
    current_word: LabeledWord,
    previous_word: LabeledWord,
    group_start_time: float,
) -> bool:
    """Tentukan apakah perlu split group baru di posisi ini."""
    if current_word.speaker != previous_word.speaker:
        return True

    current_duration = current_word.end - group_start_time
    if current_duration > MAX_SEGMENT_DURATION:
        return True

    gap = current_word.start - previous_word.end
    if gap > MAX_GAP_SECONDS:
        return True

    # Split sentences if speaker is still the same but punctuation indicates end
    if _ends_with_sentence_punctuation(previous_word.word):
        return True

    return False


def _ends_with_sentence_punctuation(text: str) -> bool:
    """Cek apakah text diakhiri tanda baca penutup kalimat."""
    return text.rstrip().endswith(SENTENCE_END_PUNCTUATION)


def _build_segment(words: list[LabeledWord]) -> MergedSegment:
    """Buat MergedSegment dari group of LabeledWords."""
    combined_text = "".join(w.word for w in words).strip()
    return MergedSegment(
        speaker=words[0].speaker,
        start=words[0].start,
        end=words[-1].end,
        text=combined_text,
    )


def _refine_segments(segments: list[MergedSegment]) -> list[MergedSegment]:
    """Post-processing: normalisasi whitespace dan filter segment kosong."""
    refined = []
    for seg in segments:
        cleaned_text = " ".join(seg.text.split())
        if cleaned_text:
            refined.append(MergedSegment(
                speaker=seg.speaker,
                start=seg.start,
                end=seg.end,
                text=cleaned_text,
            ))
    return refined
