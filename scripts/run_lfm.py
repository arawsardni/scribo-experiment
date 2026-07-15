"""
Script untuk menjalankan inference LFM2.5-Audio-1.5B
Model: 1.5B parameter (Liquid AI)
"""

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
import sys
import time
import json
import wave
import subprocess
from pathlib import Path
import torch
import numpy as np
import pynvml

# Path konfigurasi
PROJECT_ROOT = Path(__file__).resolve().parent.parent
AUDIO_DIR = PROJECT_ROOT / "data" / "audio"
RESULTS_DIR = PROJECT_ROOT / "results" / "lfm"


def get_physical_gpu_index():
    """Dapatkan index physical GPU berdasarkan device aktif PyTorch dan CUDA_VISIBLE_DEVICES."""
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
    """
    Dapatkan penggunaan VRAM (dalam MB) untuk GPU yang aktif menggunakan NVML.
    Mencoba mengambil memory spesifik proses ini terlebih dahulu.
    Jika gagal, mengambil total memory terpakai di GPU tersebut.
    """
    if not torch.cuda.is_available():
        return 0.0

    try:
        pynvml.nvmlInit()
        physical_idx = get_physical_gpu_index()
        handle = pynvml.nvmlDeviceGetHandleByIndex(physical_idx)
        
        # 1. Coba deteksi memory per PID (proses saat ini)
        pid = os.getpid()
        try:
            processes = pynvml.nvmlDeviceGetComputeRunningProcesses(handle)
            for p in processes:
                if p.pid == pid:
                    mem_used = p.usedGpuMemory / (1024 * 1024)  # Konversi bytes ke MB
                    pynvml.nvmlShutdown()
                    return mem_used
        except Exception:
            pass

        # 2. Fallback: Ambil total memory yang digunakan pada physical GPU tersebut
        info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        mem_used = info.used / (1024 * 1024)  # Konversi bytes ke MB
        pynvml.nvmlShutdown()
        return mem_used
    except Exception:
        # Jika NVML gagal total, lakukan fallback ke subprocess nvidia-smi
        try:
            # 1. Coba deteksi memory per PID via nvidia-smi
            pid = os.getpid()
            cmd = ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"]
            output = subprocess.check_output(cmd, stderr=subprocess.DEVNULL).decode("utf-8").strip()
            for line in output.split("\n"):
                line = line.strip()
                if not line:
                    continue
                parts = line.split(",")
                if len(parts) == 2:
                    line_pid = int(parts[0].strip())
                    if line_pid == pid:
                        return float(parts[1].strip())
        except Exception:
            pass

        # 2. Fallback terakhir: total memory terpakai via nvidia-smi
        try:
            physical_idx = get_physical_gpu_index()
            cmd = ["nvidia-smi", f"--id={physical_idx}", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
            output = subprocess.check_output(cmd, stderr=subprocess.DEVNULL).decode("utf-8").strip()
            return float(output)
        except Exception:
            pass
            
        return 0.0


def get_audio_files():
    """Ambil semua file .wav dari direktori audio."""
    audio_files = sorted(AUDIO_DIR.glob("*.wav"))
    if not audio_files:
        print(f"[ERROR] Tidak ada file .wav ditemukan di {AUDIO_DIR}")
        sys.exit(1)
    return audio_files


def get_audio_duration(audio_path):
    """Dapatkan durasi audio dalam detik menggunakan module wave."""
    try:
        with wave.open(str(audio_path), "rb") as wav_f:
            frames = wav_f.getnframes()
            rate = wav_f.getframerate()
            return frames / float(rate)
    except Exception as e:
        print(f"      [WARNING] Gagal membaca durasi audio: {e}")
        return 0.0


def run_inference(audio_files):
    """Jalankan inference menggunakan LFM2.5-Audio-1.5B."""
    from liquid_audio import LFM2AudioModel, LFM2AudioProcessor, ChatState

    model_id = "LiquidAI/LFM2.5-Audio-1.5B"
    compute_type = "bf16"

    print("=" * 60)
    print(f"  LFM 2.5 Audio Inference")
    print(f"  Model: {model_id}")
    print(f"  Mode: {compute_type}")
    print(f"  Jumlah audio: {len(audio_files)}")
    print("=" * 60)

    # Load processor dan model
    print(f"\n[1/3] Loading model '{model_id}'...")
    print("      (Mengunduh otomatis jika pertama kali)")

    t_load_start = time.time()
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = LFM2AudioProcessor.from_pretrained(model_id).eval()
    model = LFM2AudioModel.from_pretrained(model_id, dtype=torch.bfloat16).eval()
    
    t_load = time.time() - t_load_start
    print(f"      Model loaded dalam {t_load:.1f} detik")

    if torch.cuda.is_available():
        model_vram = get_gpu_memory_used()
        model_vram_allocated = model_vram
        model_vram_reserved = model_vram
        print(f"      Model VRAM (Allocated): {model_vram_allocated:.1f} MB")
        print(f"      Model VRAM (Reserved): {model_vram_reserved:.1f} MB")
    else:
        model_vram_allocated = 0.0
        model_vram_reserved = 0.0

    # Inference per audio
    results = []

    # VAD utilities dari faster_whisper
    from faster_whisper.audio import decode_audio
    from faster_whisper.vad import get_speech_timestamps, collect_chunks

    for i, audio_path in enumerate(audio_files, 1):
        audio_name = audio_path.name
        file_size_mb = audio_path.stat().st_size / (1024 * 1024)
        duration_sec = get_audio_duration(audio_path)

        print(f"\n[2/3] Transcribing audio {i}/{len(audio_files)}: {audio_name}")
        print(f"      Ukuran: {file_size_mb:.1f} MB | Durasi: {duration_sec:.1f} detik")

        t_infer_start = time.time()
        
        # Terapkan VAD
        try:
            print("      [VAD] Menerapkan Voice Activity Detection...")
            audio_np = decode_audio(str(audio_path), sampling_rate=16000)
            speech_timestamps = get_speech_timestamps(
                audio_np,
                threshold=0.5,
                min_speech_duration_ms=250,
                max_speech_duration_s=29.0,
                min_silence_duration_ms=500
            )
            clean_duration_sec = sum((ts['end'] - ts['start']) for ts in speech_timestamps) / 16000
            print(f"      [VAD] Audio dipecah menjadi {len(speech_timestamps)} segmen.")
            print(f"      [VAD] Durasi dibersihkan: {duration_sec:.1f}s -> {clean_duration_sec:.1f}s")
            
            if not speech_timestamps:
                transcription_text = ""
            else:
                segment_texts = []
                print(f"      [ASR] Memulai transkripsi segment-wise untuk {len(speech_timestamps)} segmen...")
                for idx, ts in enumerate(speech_timestamps, 1):
                    chunk_audio_np = audio_np[ts['start'] : ts['end']]
                    if len(chunk_audio_np) == 0:
                        continue
                    
                    # Siapkan ChatState
                    chat = ChatState(processor)
                    
                    # LFM2.5 sering kali bingung dengan system prompt yang panjang/konteks
                    chat.new_turn("user")
                    system_prompt = "Transcribe the following audio accurately in Indonesian."
                    chat.add_text(system_prompt)
                    clean_waveform = torch.from_numpy(chunk_audio_np).unsqueeze(0)
                    chat.add_audio(clean_waveform, 16000)
                    chat.end_turn()

                    # Generate transkripsi
                    chat.new_turn("assistant")
                    
                    transcription_parts = []
                    # Pindahkan ChatState ke device jika diperlukan oleh model.generate_sequential
                    with torch.inference_mode():
                        for t in model.generate_sequential(**chat, max_new_tokens=448, temperature=0.0, do_sample=False):
                            if t.numel() == 1:
                                raw_token = processor.text.decode(t)
                                decoded_token = processor.text.decode(t, skip_special_tokens=True)
                                
                                # Hentikan iterasi jika menemukan tanda batas (EOS) agar tidak meracau (hallucinate)
                                if "<|im_end|>" in raw_token or "<|text_end|>" in raw_token:
                                    break
                                    
                                transcription_parts.append(decoded_token)
                    
                    segment_text = "".join(transcription_parts).strip()

                    if segment_text:
                        segment_texts.append(segment_text)
                    
                    if idx % 20 == 0 or idx == len(speech_timestamps):
                        print(f"            Progres: {idx}/{len(speech_timestamps)} segmen selesai...")
                
                transcription_text = " ".join(segment_texts).strip()
        except Exception as e:
            print(f"      [WARNING] Gagal memproses dengan VAD/LFM: {e}. Menggunakan transkripsi kosong.")
            transcription_text = ""

        t_infer = time.time() - t_infer_start

        if torch.cuda.is_available():
            infer_vram = get_gpu_memory_used()
            infer_vram_allocated = infer_vram
            infer_vram_reserved = infer_vram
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
            "model": model_id,
            "compute_type": compute_type,
            "lang_config": "indonesian",
            "inference_time_sec": round(t_infer, 1),
            "rtf": round(rtf, 4),
            "vram_allocated_mb": round(infer_vram_allocated, 1),
            "vram_reserved_mb": round(infer_vram_reserved, 1),
            "transcription": transcription_text,
        })

    return results, t_load, model_vram_allocated, model_vram_reserved


def save_results(results, model_load_time, model_vram_allocated=0.0, model_vram_reserved=0.0):
    """Simpan hasil transkripsi ke results/lfm/."""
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
        "compute_type": results[0].get("compute_type", "N/A") if results else "N/A",
        "lang_config": "indonesian",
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
    print("\n🎙️  LFM 2.5 Audio ASR Experiment\n")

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
