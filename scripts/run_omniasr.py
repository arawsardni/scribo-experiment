"""
Script untuk menjalankan inference Omnilingual ASR
Model: omniASR_LLM_Unlimited_1B_v2
Mode: Auto-detect bahasa (tanpa lang parameter) — multilingual
"""

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
import sys
import time
import json
import wave
from pathlib import Path
import torch



# Path konfigurasi
PROJECT_ROOT = Path(__file__).resolve().parent.parent
AUDIO_DIR = PROJECT_ROOT / "data" / "audio"
RESULTS_DIR = PROJECT_ROOT / "results" / "omniasr"


def get_audio_files():
    """Ambil semua file .wav dari direktori audio."""
    audio_files = sorted(AUDIO_DIR.glob("*.wav"))
    if not audio_files:
        print(f"[ERROR] Tidak ada file .wav ditemukan di {AUDIO_DIR}")
        sys.exit(1)
    return audio_files


def run_inference(audio_files):
    """
    Jalankan inference menggunakan omniASR_LLM_Unlimited_1B_v2.
    Tanpa parameter lang agar model auto-detect bahasa (multilingual).
    """
    from omnilingual_asr.models.inference.pipeline import ASRInferencePipeline

    model_card = "omniASR_LLM_Unlimited_1B_v2"

    print("=" * 60)
    print(f"  Omnilingual ASR Inference")
    print(f"  Model: {model_card}")
    print(f"  Mode: Auto-detect (multilingual, tanpa lang)")
    print(f"  Jumlah audio: {len(audio_files)}")
    print("=" * 60)

    # Load model
    print(f"\n[1/3] Loading model '{model_card}'...")
    print("      (Download otomatis jika pertama kali)")
    
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        
    t_load_start = time.time()
    pipeline = ASRInferencePipeline(model_card=model_card)
    t_load = time.time() - t_load_start
    print(f"      Model loaded dalam {t_load:.1f} detik")
    
    if torch.cuda.is_available():
        model_vram_allocated = torch.cuda.max_memory_allocated() / (1024 * 1024)
        model_vram_reserved = torch.cuda.max_memory_reserved() / (1024 * 1024)
        print(f"      Model VRAM (Allocated): {model_vram_allocated:.1f} MB")
        print(f"      Model VRAM (Reserved): {model_vram_reserved:.1f} MB")
    else:
        model_vram_allocated = 0.0
        model_vram_reserved = 0.0

    # Inference per audio (batch_size=1 karena audio panjang)
    results = []

    for i, audio_path in enumerate(audio_files, 1):
        audio_name = audio_path.name
        file_size_mb = audio_path.stat().st_size / (1024 * 1024)

        # Dapatkan durasi audio menggunakan module wave
        duration_sec = 0.0
        try:
            with wave.open(str(audio_path), "rb") as wav_f:
                frames = wav_f.getnframes()
                rate = wav_f.getframerate()
                duration_sec = frames / float(rate)
        except Exception as e:
            print(f"      [WARNING] Gagal membaca durasi audio: {e}")

        print(f"\n[2/3] Transcribing audio {i}/{len(audio_files)}: {audio_name}")
        print(f"      Ukuran: {file_size_mb:.1f} MB | Durasi: {duration_sec:.1f} detik")

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        t_infer_start = time.time()

        # Gunakan VAD dari faster-whisper secara lokal untuk memotong keheningan
        from faster_whisper.audio import decode_audio
        from faster_whisper.vad import get_speech_timestamps, collect_chunks

        try:
            print("      [VAD] Menerapkan Voice Activity Detection & Segment-wise Batching...")
            audio_np = decode_audio(str(audio_path), sampling_rate=16000)
            
            # Dapatkan timestamp segmen suara (maksimal 29 detik per segmen)
            speech_timestamps = get_speech_timestamps(
                audio_np,
                threshold=0.5,
                min_speech_duration_ms=250,
                max_speech_duration_s=29.0,
                min_silence_duration_ms=500
            )
            
            # Siapkan daftar segmen audio
            segments_to_transcribe = []
            total_clean_samples = 0
            for ts in speech_timestamps:
                chunk_audio = audio_np[ts['start'] : ts['end']]
                total_clean_samples += len(chunk_audio)
                segments_to_transcribe.append({
                    "waveform": chunk_audio,
                    "sample_rate": 16000
                })
                
            clean_duration_sec = total_clean_samples / 16000
            print(f"      [VAD] Audio dipecah menjadi {len(segments_to_transcribe)} segmen.")
            print(f"      [VAD] Durasi dibersihkan: {duration_sec:.1f}s -> {clean_duration_sec:.1f}s")
            
            if not segments_to_transcribe:
                transcription_text = ""
            else:
                # Transkripsi segment-wise menggunakan batching (batch_size=4)
                batch_size = 4
                transcribed_texts = []
                for idx in range(0, len(segments_to_transcribe), batch_size):
                    batch_chunks = segments_to_transcribe[idx : idx + batch_size]
                    batch_results = pipeline.transcribe(
                        batch_chunks,
                        batch_size=len(batch_chunks)
                    )
                    transcribed_texts.extend(batch_results)
                
                transcription_text = " ".join([t.strip() for t in transcribed_texts if t.strip()])
        except Exception as e:
            print(f"      [WARNING] Gagal menerapkan VAD: {e}. Menggunakan audio asli.")
            transcriptions = pipeline.transcribe(
                [str(audio_path)],
                batch_size=1,
            )
            transcription_text = transcriptions[0] if transcriptions else ""

        t_infer = time.time() - t_infer_start

        if torch.cuda.is_available():
            infer_vram_allocated = torch.cuda.max_memory_allocated() / (1024 * 1024)
            infer_vram_reserved = torch.cuda.max_memory_reserved() / (1024 * 1024)
        else:
            infer_vram_allocated = 0.0
            infer_vram_reserved = 0.0

        rtf = t_infer / duration_sec if duration_sec > 0 else 0.0

        print(f"      Selesai dalam {t_infer:.1f} detik (RTF: {rtf:.4f})")
        if torch.cuda.is_available():
            print(f"      Peak VRAM: {infer_vram_allocated:.1f} MB (Allocated), {infer_vram_reserved:.1f} MB (Reserved)")
        print(f"      Panjang transkripsi: {len(transcription_text)} karakter")
        print(f"      Preview: {transcription_text[:200]}...")

        results.append({
            "audio_file": audio_name,
            "audio_path": str(audio_path),
            "file_size_mb": round(file_size_mb, 1),
            "audio_duration_sec": round(duration_sec, 1),
            "model": model_card,
            "lang_config": "auto (tanpa lang)",
            "inference_time_sec": round(t_infer, 1),
            "rtf": round(rtf, 4),
            "vram_allocated_mb": round(infer_vram_allocated, 1),
            "vram_reserved_mb": round(infer_vram_reserved, 1),
            "transcription": transcription_text,
        })

    return results, t_load, model_vram_allocated, model_vram_reserved


def save_results(results, model_load_time, model_vram_allocated=0.0, model_vram_reserved=0.0):
    """Simpan hasil transkripsi ke results/."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\n[3/3] Menyimpan hasil ke {RESULTS_DIR}/")

    for result in results:
        # Simpan transkripsi sebagai .txt
        audio_stem = Path(result["audio_file"]).stem
        txt_path = RESULTS_DIR / f"transcription_{audio_stem}.txt"
        txt_path.write_text(result["transcription"], encoding="utf-8")
        print(f"      Saved: {txt_path.name}")

    # Simpan metadata lengkap sebagai JSON
    metadata = {
        "model": results[0]["model"] if results else "N/A",
        "lang_config": "auto (tanpa lang)",
        "model_load_time_sec": round(model_load_time, 1),
        "model_vram_allocated_mb": round(model_vram_allocated, 1),
        "model_vram_reserved_mb": round(model_vram_reserved, 1),
        "results": [
            {
                "audio_file": r["audio_file"],
                "file_size_mb": r["file_size_mb"],
                "audio_duration_sec": r.get("audio_duration_sec", 0.0),
                "inference_time_sec": r["inference_time_sec"],
                "rtf": r.get("rtf", 0.0),
                "vram_allocated_mb": r.get("vram_allocated_mb", 0.0),
                "vram_reserved_mb": r.get("vram_reserved_mb", 0.0),
                "transcription_length_chars": len(r["transcription"]),
            }
            for r in results
        ],
    }

    meta_path = RESULTS_DIR / "inference_metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"      Saved: {meta_path.name}")

    return [RESULTS_DIR / f"transcription_{Path(r['audio_file']).stem}.txt" for r in results]


def main():
    print("\n🎙️  Omnilingual ASR Experiment\n")

    # Cek audio files
    audio_files = get_audio_files()
    for af in audio_files:
        print(f"  📁 {af.name} ({af.stat().st_size / (1024*1024):.1f} MB)")

    print()

    # Jalankan inference
    results, model_load_time, model_vram_allocated, model_vram_reserved = run_inference(audio_files)

    # Simpan hasil
    save_results(results, model_load_time, model_vram_allocated, model_vram_reserved)

    print("\n✅ Inference selesai!")
    print(f"   Hasil tersimpan di: {RESULTS_DIR}/")

    return results


if __name__ == "__main__":
    main()
