"""
Script untuk menjalankan WhisperX Pipeline ASR + Diarization.
Model ASR: Faster-Whisper large-v3 (int8) via WhisperX
Alignment: wav2vec2
Diarization: pyannote/speaker-diarization-community-1

Pipeline Flow:
1. Transcribe audio -> segments (with Faster-Whisper)
2. Align segments -> word-level timestamps (wav2vec2)
3. Diarize audio -> speaker segments (Pyannote)
4. Assign word-level speakers -> final output
"""

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import sys
import time
import json
import gc
import wave
from pathlib import Path
import torch
import pynvml
import whisperx
from dotenv import load_dotenv

load_dotenv()
HF_TOKEN = os.getenv("HF_TOKEN")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
AUDIO_DIR = PROJECT_ROOT / "data" / "audio"
RESULTS_DIR = PROJECT_ROOT / "results" / "whisperx"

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

def run_whisperx(audio_files):
    if not HF_TOKEN:
        print("[ERROR] HF_TOKEN tidak ditemukan di .env")
        sys.exit(1)

    print("=" * 60)
    print("  WhisperX Pipeline")
    print("=" * 60)
    
    device = "cuda"
    batch_size = 8 # lowered to prevent OOM
    compute_type = "int8" # align with custom pipeline
    
    overall_peak_vram = 0.0
    results = []

    for i, audio_path in enumerate(audio_files, 1):
        audio_name = audio_path.name
        file_size_mb = audio_path.stat().st_size / (1024 * 1024)
        duration_sec = get_audio_duration(audio_path)
        
        print(f"\n[Audio {i}/{len(audio_files)}] Processing: {audio_name} ({duration_sec:.1f}s)")
        
        # Load audio into memory using torchaudio to avoid ffmpeg dependency
        import torchaudio
        import torchaudio.transforms as T
        waveform, sample_rate = torchaudio.load(str(audio_path))
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)
        if sample_rate != 16000:
            resampler = T.Resample(sample_rate, 16000)
            waveform = resampler(waveform)
        audio = waveform.squeeze().numpy()
        
        # === STAGE 1: TRANSCRIPTION ===
        print("  [Stage 1] Transcription (large-v3)...")
        t_transcribe_start = time.time()
        
        model = whisperx.load_model("large-v3", device, compute_type=compute_type, language="id")
        overall_peak_vram = max(overall_peak_vram, get_gpu_memory_used())
        
        transcription_result = model.transcribe(audio, batch_size=batch_size)
        
        t_transcribe = time.time() - t_transcribe_start
        print(f"    Selesai dalam {t_transcribe:.1f}s.")
        
        del model
        gc.collect()
        torch.cuda.empty_cache()
        
        # === STAGE 2: ALIGNMENT ===
        print("  [Stage 2] Word-level Alignment...")
        t_align_start = time.time()
        
        model_a, metadata = whisperx.load_align_model(language_code=transcription_result["language"], device=device)
        overall_peak_vram = max(overall_peak_vram, get_gpu_memory_used())
        
        aligned_result = whisperx.align(transcription_result["segments"], model_a, metadata, audio, device, return_char_alignments=False)
        
        t_align = time.time() - t_align_start
        print(f"    Selesai dalam {t_align:.1f}s.")
        
        del model_a
        gc.collect()
        torch.cuda.empty_cache()
        
        # === STAGE 3: DIARIZATION ===
        print("  [Stage 3] Pyannote Diarization...")
        t_diarize_start = time.time()
        
        from whisperx.diarize import DiarizationPipeline
        # Using specific model community-1 as requested
        diarize_model = DiarizationPipeline(model_name="pyannote/speaker-diarization-community-1", token=HF_TOKEN, device=device)
        overall_peak_vram = max(overall_peak_vram, get_gpu_memory_used())
        
        diarize_segments = diarize_model(audio)
        
        t_diarize = time.time() - t_diarize_start
        print(f"    Selesai dalam {t_diarize:.1f}s.")
        
        # === STAGE 4: ASSIGN SPEAKERS ===
        print("  [Stage 4] Assign Speakers...")
        t_assign_start = time.time()
        
        final_result = whisperx.assign_word_speakers(diarize_segments, aligned_result)
        
        t_assign = time.time() - t_assign_start
        print(f"    Selesai dalam {t_assign:.1f}s.")
        
        # Clear VRAM
        del diarize_model
        gc.collect()
        torch.cuda.empty_cache()
        
        # Process Output
        diarized_text_lines = []
        rttm_lines = []
        plain_text_segments = []
        
        speakers_detected = set()
        
        for seg in final_result["segments"]:
            speaker = seg.get("speaker", "UNKNOWN")
            speakers_detected.add(speaker)
            
            start = seg.get("start", 0)
            end = seg.get("end", 0)
            text = seg.get("text", "").strip()
            
            if text:
                diarized_text_lines.append(f"[{speaker}] ({int(start//60):02d}:{int(start%60):02d} - {int(end//60):02d}:{int(end%60):02d})")
                diarized_text_lines.append(text)
                diarized_text_lines.append("")
                
                plain_text_segments.append(text)
        
        # Format RTTM from diarize_segments DataFrame
        if diarize_segments is not None:
            for idx, row in diarize_segments.iterrows():
                speaker = row['speaker']
                start = row['start']
                end = row['end']
                duration = end - start
                file_id = audio_path.stem.replace(" ", "_")
                rttm_lines.append(f"SPEAKER {file_id} 1 {start:.3f} {duration:.3f} <NA> <NA> {speaker} <NA> <NA>")
                
        t_total = t_transcribe + t_align + t_diarize + t_assign
        rtf = t_total / duration_sec if duration_sec > 0 else 0
        
        results.append({
            "audio_file": audio_name,
            "file_size_mb": round(file_size_mb, 1),
            "audio_duration_sec": round(duration_sec, 1),
            "diarization_time_sec": round(t_diarize, 1),
            "transcription_time_sec": round(t_transcribe, 1),
            "alignment_time_sec": round(t_align, 1),
            "inference_time_sec": round(t_total, 1),
            "rtf": round(rtf, 4),
            "vram_allocated_mb": round(overall_peak_vram, 1),
            "vram_reserved_mb": round(overall_peak_vram, 1),
            "detected_language": "id",
            "speaker_count": len(speakers_detected),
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
        
        txt_path = RESULTS_DIR / f"transcription_{audio_stem}.txt"
        txt_path.write_text(result["transcription"], encoding="utf-8")
        
        diarized_path = RESULTS_DIR / f"diarized_{audio_stem}.txt"
        diarized_path.write_text(result["diarized_text"], encoding="utf-8")
        
        rttm_path = RESULTS_DIR / f"hypothesis_{audio_stem}.rttm"
        rttm_path.write_text(result["rttm_content"], encoding="utf-8")
        
        print(f"      Saved: {audio_stem} files")

    metadata = {
        "model": "whisperx-large-v3-community-1",
        "results": [
            {
                "audio_file": r["audio_file"],
                "file_size_mb": r["file_size_mb"],
                "audio_duration_sec": r.get("audio_duration_sec", 0.0),
                "diarization_time_sec": r["diarization_time_sec"],
                "transcription_time_sec": r["transcription_time_sec"],
                "alignment_time_sec": r["alignment_time_sec"],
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
    results = run_whisperx(audio_files)
    save_results(results)
    print("\n✅ WhisperX Pipeline selesai!")

if __name__ == "__main__":
    main()
