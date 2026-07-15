"""
Script untuk menjalankan Custom Pipeline ASR + Diarization.
Model ASR: Faster-Whisper large-v3 (int8)
Diarization: pyannote/speaker-diarization-community-1

Pipeline Flow:
1. Diarize audio menggunakan Pyannote -> daftar speaker segments
2. Transcribe per-segment menggunakan Faster-Whisper
"""

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
import sys
import time
import json
import wave
from pathlib import Path
import torch
import pynvml
from dotenv import load_dotenv

# Load env variables untuk HF_TOKEN
load_dotenv()
HF_TOKEN = os.getenv("HF_TOKEN")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
AUDIO_DIR = PROJECT_ROOT / "data" / "audio"
RESULTS_DIR = PROJECT_ROOT / "results" / "custom_pipeline"

def get_physical_gpu_index():
    if not torch.cuda.is_available():
        return 0
    current_device = torch.cuda.current_device()
    cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cuda_visible is not None:
        try:
            indices = [int(x.strip()) for x in cuda_visible.split(",") if x.strip().isdigit()]
            if current_device < len(indices):
                return indices[current_device]
        except Exception:
            pass
    return current_device

def get_gpu_memory_used():
    if not torch.cuda.is_available():
        return 0.0
    try:
        pynvml.nvmlInit()
        physical_idx = get_physical_gpu_index()
        handle = pynvml.nvmlDeviceGetHandleByIndex(physical_idx)
        info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        pynvml.nvmlShutdown()
        return info.used / (1024 * 1024)
    except Exception:
        return 0.0

def get_audio_files():
    audio_files = sorted(AUDIO_DIR.glob("*.wav"))
    if not audio_files:
        print(f"[ERROR] Tidak ada file .wav di {AUDIO_DIR}")
        sys.exit(1)
    return audio_files

def get_audio_duration(audio_path):
    try:
        with wave.open(str(audio_path), "rb") as wav_f:
            frames = wav_f.getnframes()
            rate = wav_f.getframerate()
            return frames / float(rate)
    except Exception:
        return 0.0

from scripts.merger_service import SpeakerTurn, merge_transcript_and_diarization

def run_custom_pipeline(audio_files):
    from pyannote.audio import Pipeline
    from faster_whisper import WhisperModel
    import gc
    import torchaudio
    import torchaudio.transforms as T
    
    if not HF_TOKEN:
        print("[ERROR] HF_TOKEN tidak ditemukan di .env")
        sys.exit(1)

    print("=" * 60)
    print("  Custom Pipeline (Word-Level Merging Architecture)")
    print("=" * 60)
    
    overall_peak_vram = 0.0
    results = []

    for i, audio_path in enumerate(audio_files, 1):
        audio_name = audio_path.name
        file_size_mb = audio_path.stat().st_size / (1024 * 1024)
        duration_sec = get_audio_duration(audio_path)
        
        print(f"\n[Audio {i}/{len(audio_files)}] Processing: {audio_name} ({duration_sec:.1f}s)")
        
        # === FASE 1: PREPROCESSING AUDIO ===
        print("  [Stage 1] Preprocessing Audio (torchaudio)...")
        waveform, sample_rate = torchaudio.load(str(audio_path))
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)
        if sample_rate != 16000:
            resampler = T.Resample(sample_rate, 16000)
            waveform = resampler(waveform)
            sample_rate = 16000
            
        audio_np = waveform.squeeze().numpy()
        audio_dict = {"waveform": waveform, "sample_rate": sample_rate}
        
        # === FASE 2: STT (Faster-Whisper) ===
        print("  [Stage 2] Speech-to-Text (Faster-Whisper)...")
        t_transcribe_start = time.time()
        
        from faster_whisper import WhisperModel, BatchedInferencePipeline
        model = WhisperModel("large-v3", device="cuda", compute_type="int8")
        batched_model = BatchedInferencePipeline(model=model)
        overall_peak_vram = max(overall_peak_vram, get_gpu_memory_used())
        
        segments, _ = batched_model.transcribe(
            audio_np,
            batch_size=1,
            word_timestamps=True,
            vad_filter=True
        )
        
        stt_results = []
        for segment in segments:
            words = []
            for w in segment.words:
                words.append({
                    "word": w.word,
                    "start": float(w.start),
                    "end": float(w.end),
                    "probability": float(w.probability)
                })
            stt_results.append({
                "start": float(segment.start),
                "end": float(segment.end),
                "text": segment.text,
                "words": words
            })
            
        t_transcribe = time.time() - t_transcribe_start
        print(f"    Selesai dalam {t_transcribe:.1f}s.")
        
        del model
        gc.collect()
        torch.cuda.empty_cache()
        
        # === FASE 3: DIARIZATION (Pyannote) ===
        print("  [Stage 3] Speaker Diarization (Pyannote)...")
        t_diarize_start = time.time()
        
        diarization_pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-community-1",
            token=HF_TOKEN
        )
        diarization_pipeline.to(torch.device("cuda"))
        overall_peak_vram = max(overall_peak_vram, get_gpu_memory_used())
        
        diarize_output = diarization_pipeline(audio_dict)
        diarization = diarize_output.speaker_diarization
        
        speaker_turns = []
        for turn, _, speaker in diarization.itertracks(yield_label=True):
            speaker_turns.append(SpeakerTurn(
                speaker=speaker,
                start=turn.start,
                end=turn.end
            ))
            
        t_diarize = time.time() - t_diarize_start
        print(f"    Selesai dalam {t_diarize:.1f}s. Terdeteksi {len(set(s.speaker for s in speaker_turns))} speaker.")
        
        del diarization_pipeline
        gc.collect()
        torch.cuda.empty_cache()
        
        # === FASE 4: WORD-LEVEL MERGING ===
        print("  [Stage 4] Word-Level Merging...")
        
        final_segments_raw = merge_transcript_and_diarization({"segments": stt_results}, speaker_turns)
        
        final_segments = []
        for seg in final_segments_raw:
            final_segments.append({
                "speaker": seg.speaker,
                "start": seg.start,
                "end": seg.end,
                "text": seg.text
            })
            
        diarized_text_lines = []
        rttm_lines = []
        plain_text_segments = []
        
        for seg in final_segments:
            diarized_text_lines.append(f"[{seg['speaker']}] ({int(seg['start']//60):02d}:{int(seg['start']%60):02d} - {int(seg['end']//60):02d}:{int(seg['end']%60):02d})")
            diarized_text_lines.append(seg["text"])
            diarized_text_lines.append("")
            
            plain_text_segments.append(seg["text"])
            
            duration = seg["end"] - seg["start"]
            file_id = audio_path.stem.replace(" ", "_")
            rttm_lines.append(f"SPEAKER {file_id} 1 {seg['start']:.3f} {duration:.3f} <NA> <NA> {seg['speaker']} <NA> <NA>")
            
        t_total = t_transcribe + t_diarize
        rtf = t_total / duration_sec if duration_sec > 0 else 0
        
        results.append({
            "audio_file": audio_name,
            "file_size_mb": round(file_size_mb, 1),
            "audio_duration_sec": round(duration_sec, 1),
            "diarization_time_sec": round(t_diarize, 1),
            "transcription_time_sec": round(t_transcribe, 1),
            "inference_time_sec": round(t_total, 1),
            "rtf": round(rtf, 4),
            "vram_allocated_mb": round(overall_peak_vram, 1),
            "vram_reserved_mb": round(overall_peak_vram, 1),
            "detected_language": "id",
            "speaker_count": len(set(s['speaker'] for s in final_segments)),
            "diarized_text": "\n".join(diarized_text_lines),
            "transcription": " ".join(plain_text_segments),
            "rttm_content": "\n".join(rttm_lines) + "\n"
        })
        
    return results

def save_results(results):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"\n[3/3] Menyimpan hasil ke {RESULTS_DIR}/")

    for result in results:
        audio_stem = Path(result["audio_file"]).stem
        
        # Simpan plain text
        txt_path = RESULTS_DIR / f"transcription_{audio_stem}.txt"
        txt_path.write_text(result["transcription"], encoding="utf-8")
        
        # Simpan diarized text
        diarized_path = RESULTS_DIR / f"diarized_{audio_stem}.txt"
        diarized_path.write_text(result["diarized_text"], encoding="utf-8")
        
        # Simpan RTTM
        rttm_path = RESULTS_DIR / f"hypothesis_{audio_stem}.rttm"
        rttm_path.write_text(result["rttm_content"], encoding="utf-8")
        
        print(f"      Saved: {audio_stem} files")

    # Metadata
    metadata = {
        "model": "faster-whisper-large-v3-custom-pyannote",
        "results": [
            {
                "audio_file": r["audio_file"],
                "file_size_mb": r["file_size_mb"],
                "audio_duration_sec": r.get("audio_duration_sec", 0.0),
                "diarization_time_sec": r["diarization_time_sec"],
                "transcription_time_sec": r["transcription_time_sec"],
                "inference_time_sec": r["inference_time_sec"],
                "rtf": r.get("rtf", 0.0),
                "vram_allocated_mb": r.get("vram_allocated_mb", 0.0),
                "vram_reserved_mb": r.get("vram_reserved_mb", 0.0),
                "speaker_count": r.get("speaker_count", 0),
                "transcription_length_chars": len(r["transcription"]),
            }
            for r in results
        ],
    }
    meta_path = RESULTS_DIR / "inference_metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"      Saved: {meta_path.name}")

def main():
    audio_files = get_audio_files()
    results = run_custom_pipeline(audio_files)
    save_results(results)
    print("\n✅ Custom Pipeline selesai!")

if __name__ == "__main__":
    main()
