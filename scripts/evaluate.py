"""
Script untuk evaluasi hasil transkripsi ASR vs Ground Truth.
Menghitung WER (Word Error Rate) dan CER (Character Error Rate).

Mendukung evaluasi per-model (subdirektori results/<model_name>/)
atau evaluasi semua model sekaligus.
"""

import re
import sys
import json
import csv
from pathlib import Path

from jiwer import wer, cer

try:
    from pyannote.metrics.diarization import DiarizationErrorRate
    from pyannote.database.util import load_rttm
    HAS_PYANNOTE_METRICS = True
except ImportError:
    HAS_PYANNOTE_METRICS = False


# Path konfigurasi
PROJECT_ROOT = Path(__file__).resolve().parent.parent
TRANSCRIPTS_DIR = PROJECT_ROOT / "data" / "transcripts"
RESULTS_BASE_DIR = PROJECT_ROOT / "results"


# Mapping: audio filename stem → ground truth filename
AUDIO_GT_MAPPING = {
    "(Jalin-AFO) 32.33-Meeting-ID": "GT 32.33 (Cleaned).txt",
    "(Jalin-ITO) 1.30.37-Meeting-ID": "GT 1.30.37 (Cleaned).txt",
}


def parse_ground_truth(gt_path):
    """
    Parse file ground truth dan extract teks saja.
    Format ground truth:
        [SPEAKER_00] (00:00 - 00:04)
        Teks transkripsi di sini.

    Returns:
        segments: list of dict {speaker, start, end, text}
        full_text: semua teks digabung jadi satu string
    """
    content = gt_path.read_text(encoding="utf-8")
    lines = content.strip().split("\n")

    segments = []
    current_speaker = None
    current_start = None
    current_end = None
    current_text_lines = []

    # Pattern untuk header segment: [SPEAKER_XX] (MM:SS - MM:SS)
    header_pattern = re.compile(
        r"\[(\w+)\]\s*\((\d+:\d+)\s*-\s*(\d+:\d+)\)"
    )

    for line in lines:
        line = line.strip()
        if not line:
            # Baris kosong = akhir segment sebelumnya
            if current_speaker and current_text_lines:
                segments.append({
                    "speaker": current_speaker,
                    "start": current_start,
                    "end": current_end,
                    "text": " ".join(current_text_lines).strip(),
                })
                current_text_lines = []
                current_speaker = None
            continue

        match = header_pattern.match(line)
        if match:
            # Simpan segment sebelumnya jika ada
            if current_speaker and current_text_lines:
                segments.append({
                    "speaker": current_speaker,
                    "start": current_start,
                    "end": current_end,
                    "text": " ".join(current_text_lines).strip(),
                })
                current_text_lines = []

            current_speaker = match.group(1)
            current_start = match.group(2)
            current_end = match.group(3)
        else:
            # Ini adalah baris teks transkripsi
            current_text_lines.append(line)

    # Simpan segment terakhir
    if current_speaker and current_text_lines:
        segments.append({
            "speaker": current_speaker,
            "start": current_start,
            "end": current_end,
            "text": " ".join(current_text_lines).strip(),
        })

    # Gabung semua teks
    full_text = " ".join(seg["text"] for seg in segments)

    return segments, full_text


def normalize_text(text):
    """
    Normalisasi teks untuk evaluasi yang fair.
    - Lowercase
    - Hapus punctuation
    - Normalize whitespace
    """
    text = text.lower()
    # Hapus punctuation kecuali apostrof
    text = re.sub(r"[^\w\s']", " ", text)
    # Normalize whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text


def evaluate_audio(audio_stem, transcription_path, gt_path):
    """Evaluasi satu pasang transkripsi vs ground truth."""
    print(f"\n  📊 Evaluasi: {audio_stem}")

    # Parse ground truth
    segments, gt_full_text = parse_ground_truth(gt_path)
    print(f"     Ground truth: {len(segments)} segments, {len(gt_full_text)} chars")

    # Baca transkripsi model
    hyp_text = transcription_path.read_text(encoding="utf-8").strip()
    print(f"     Transkripsi:  {len(hyp_text)} chars")

    # Normalisasi
    gt_normalized = normalize_text(gt_full_text)
    hyp_normalized = normalize_text(hyp_text)

    # Hitung WER dan CER
    if not gt_normalized:
        print("     [WARNING] Ground truth kosong, skip evaluasi")
        return None

    word_error_rate = wer(gt_normalized, hyp_normalized)
    char_error_rate = cer(gt_normalized, hyp_normalized)

    # Hitung statistik tambahan
    gt_words = gt_normalized.split()
    hyp_words = hyp_normalized.split()

    # Hitung DER jika file RTTM tersedia
    der_value = 0.0
    der_available = False
    
    if HAS_PYANNOTE_METRICS:
        gt_rttm_path = gt_path.parent / gt_path.name.replace(".txt", ".rttm")
        hyp_rttm_path = transcription_path.parent / f"hypothesis_{audio_stem}.rttm"
        
        if gt_rttm_path.exists() and hyp_rttm_path.exists():
            try:
                reference = load_rttm(str(gt_rttm_path))
                hypothesis = load_rttm(str(hyp_rttm_path))
                
                if reference and hypothesis:
                    ref_file = list(reference.values())[0]
                    hyp_file = list(hypothesis.values())[0]
                    
                    # Pastikan URI sama agar pyannote.metrics tidak menganggap ini file yang berbeda
                    ref_file.uri = audio_stem
                    hyp_file.uri = audio_stem
                    
                    try:
                        metric = DiarizationErrorRate(collar=0.250) # 250ms forgiveness collar
                        der = metric(ref_file, hyp_file)
                        der_value = round(der * 100, 2)
                        der_available = True
                    except Exception as metric_err:
                        print(f"     [WARNING] metric() error: {metric_err}")
                else:
                    print(f"     [WARNING] reference atau hypothesis kosong! reference: {list(reference.keys()) if reference else None}, hypothesis: {list(hypothesis.keys()) if hypothesis else None}")
            except Exception as e:
                print(f"     [WARNING] Gagal menghitung DER: {e}")

    result = {
        "audio_file": audio_stem,
        "gt_segments": len(segments),
        "gt_chars": len(gt_full_text),
        "gt_words": len(gt_words),
        "hyp_chars": len(hyp_text),
        "hyp_words": len(hyp_words),
        "wer": round(word_error_rate * 100, 2),  # dalam persen
        "cer": round(char_error_rate * 100, 2),  # dalam persen
    }
    
    if der_available:
        result["der"] = der_value

    print(f"     WER: {result['wer']}%")
    print(f"     CER: {result['cer']}%")
    if der_available:
        print(f"     DER: {result['der']}%")
    print(f"     GT words: {result['gt_words']}, HYP words: {result['hyp_words']}")

    return result


def generate_report(eval_results, results_dir):
    """Generate laporan evaluasi lengkap ke direktori model tertentu."""
    results_dir.mkdir(parents=True, exist_ok=True)

    # 1. CSV summary
    csv_path = results_dir / "evaluation_summary.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=eval_results[0].keys())
        writer.writeheader()
        writer.writerows(eval_results)
    print(f"\n  💾 Saved: {csv_path.name}")

    # 2. Text report
    # Ambil metadata umum dari file JSON jika ada
    model_name = "Unknown"
    model_load_time = 0.0
    model_vram_allocated_mb = 0.0
    model_vram_reserved_mb = 0.0
    lang_config = "N/A"
    compute_type = ""
    meta_path = results_dir / "inference_metadata.json"
    if meta_path.exists():
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta_data = json.load(f)
                model_name = meta_data.get("model", "Unknown")
                model_load_time = meta_data.get("model_load_time_sec", 0.0)
                model_vram_allocated_mb = meta_data.get("model_vram_allocated_mb", 0.0)
                model_vram_reserved_mb = meta_data.get("model_vram_reserved_mb", 0.0)
                lang_config = meta_data.get("lang_config", "N/A")
                compute_type = meta_data.get("compute_type", "")
        except Exception:
            pass

    report_lines = [
        "=" * 60,
        f"  EVALUATION REPORT",
        f"  Model: {model_name}",
    ]
    if compute_type:
        report_lines.append(f"  Compute Type: {compute_type}")
    report_lines.extend([
        f"  Lang config: {lang_config}",
        f"  Model Load Time : {model_load_time:.1f} sec",
    ])
    if model_vram_allocated_mb > 0:
        report_lines.append(
            f"  Model VRAM Base : {model_vram_allocated_mb:.1f} MB (Allocated), {model_vram_reserved_mb:.1f} MB (Reserved)"
        )
    report_lines.extend([
        "=" * 60,
        "",
    ])

    for r in eval_results:
        report_lines.extend([
            f"📁 {r['audio_file']}",
            f"   Ground Truth : {r['gt_words']} words, {r['gt_chars']} chars, {r['gt_segments']} segments",
            f"   Hypothesis   : {r['hyp_words']} words, {r['hyp_chars']} chars",
            f"   WER          : {r['wer']}%",
            f"   CER          : {r['cer']}%",
        ])
        if "der" in r:
            report_lines.append(f"   DER          : {r['der']}%")
        if r.get("audio_duration_sec", 0.0) > 0:
            report_lines.extend([
                f"   Duration     : {r['audio_duration_sec']:.1f}s ({int(r['audio_duration_sec']//60)}m {int(r['audio_duration_sec']%60)}s)",
                f"   Inference    : {r['inference_time_sec']:.1f}s",
                f"   RTF          : {r['rtf']:.4f}",
                f"   Peak VRAM    : {r['vram_allocated_mb']:.1f} MB (Allocated), {r['vram_reserved_mb']:.1f} MB (Reserved)",
            ])
        report_lines.append("")

    # Overall average
    avg_wer = sum(r["wer"] for r in eval_results) / len(eval_results)
    avg_cer = sum(r["cer"] for r in eval_results) / len(eval_results)
    
    der_list = [r["der"] for r in eval_results if "der" in r]
    
    report_lines.extend([
        "-" * 60,
        f"  AVERAGE WER: {avg_wer:.2f}%",
        f"  AVERAGE CER: {avg_cer:.2f}%",
    ])
    
    if der_list:
        avg_der = sum(der_list) / len(der_list)
        report_lines.append(f"  AVERAGE DER: {avg_der:.2f}%")

    # Hitung average RTF dan Peak VRAM jika tersedia
    valid_rtf = [r["rtf"] for r in eval_results if r.get("rtf", 0.0) > 0]
    valid_vram = [r["vram_allocated_mb"] for r in eval_results if r.get("vram_allocated_mb", 0.0) > 0]

    if valid_rtf:
        avg_rtf = sum(valid_rtf) / len(valid_rtf)
        report_lines.append(f"  AVERAGE RTF: {avg_rtf:.4f}")
    if valid_vram:
        avg_vram = sum(valid_vram) / len(valid_vram)
        report_lines.append(f"  AVERAGE PEAK VRAM: {avg_vram:.1f} MB")

    report_lines.extend([
        "-" * 60,
    ])

    report_text = "\n".join(report_lines)
    report_path = results_dir / "evaluation_report.txt"
    report_path.write_text(report_text, encoding="utf-8")
    print(f"  💾 Saved: {report_path.name}")

    # Print ke console juga
    print(f"\n{report_text}")


def evaluate_model(results_dir):
    """
    Evaluasi hasil transkripsi dari satu model (satu subdirektori results).
    Returns list of evaluation results.
    """
    model_dir_name = results_dir.name
    print(f"\n{'─' * 60}")
    print(f"  📊 Evaluasi model: {model_dir_name}")
    print(f"     Direktori: {results_dir}")
    print(f"{'─' * 60}")

    # Load metadata inference jika tersedia untuk mendapatkan info RTF dan VRAM
    meta_path = results_dir / "inference_metadata.json"
    metadata_map = {}
    if meta_path.exists():
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta_data = json.load(f)
                for r in meta_data.get("results", []):
                    stem = Path(r["audio_file"]).stem
                    metadata_map[stem] = r
        except Exception as e:
            print(f"⚠️ Gagal membaca metadata inference: {e}")

    eval_results = []

    # Cari semua file transkripsi di subdirektori model
    transcription_files = sorted(results_dir.glob("transcription_*.txt"))

    if not transcription_files:
        print(f"  [WARNING] Tidak ada file transkripsi ditemukan di {results_dir}/")
        return []

    for trans_path in transcription_files:
        audio_stem = trans_path.stem.replace("transcription_", "", 1)

        gt_filename = AUDIO_GT_MAPPING.get(audio_stem)
        if not gt_filename:
            print(f"\n  ⚠️  Tidak ada ground truth mapping untuk: {audio_stem}")
            print(f"      Mapping yang tersedia: {list(AUDIO_GT_MAPPING.keys())}")
            continue

        gt_path = TRANSCRIPTS_DIR / gt_filename
        if not gt_path.exists():
            print(f"\n  ⚠️  File ground truth tidak ditemukan: {gt_path}")
            continue

        result = evaluate_audio(audio_stem, trans_path, gt_path)
        if result:
            # Gabungkan metadata inference
            meta = metadata_map.get(audio_stem, {})
            result["audio_duration_sec"] = meta.get("audio_duration_sec", 0.0)
            result["inference_time_sec"] = meta.get("inference_time_sec", 0.0)
            result["rtf"] = meta.get("rtf", 0.0)
            result["vram_allocated_mb"] = meta.get("vram_allocated_mb", 0.0)
            result["vram_reserved_mb"] = meta.get("vram_reserved_mb", 0.0)
            eval_results.append(result)

    if eval_results:
        generate_report(eval_results, results_dir)

    return eval_results


def main(model_name=None):
    """
    Evaluasi hasil transkripsi ASR vs Ground Truth.

    Args:
        model_name: Nama model spesifik (misal "omniasr", "faster_whisper").
                    Jika None, evaluasi semua model yang ditemukan di results/.
    """
    print("\n📊 Evaluasi Hasil Transkripsi ASR vs Ground Truth\n")

    if model_name:
        # Evaluasi satu model spesifik
        results_dir = RESULTS_BASE_DIR / model_name
        if not results_dir.exists():
            print(f"[ERROR] Direktori hasil tidak ditemukan: {results_dir}")
            sys.exit(1)
        eval_results = evaluate_model(results_dir)
        if eval_results:
            print(f"\n✅ Evaluasi model '{model_name}' selesai!")
        else:
            print(f"\n❌ Tidak ada evaluasi yang berhasil untuk model '{model_name}'.")
    else:
        # Auto-detect: evaluasi semua subdirektori di results/
        if not RESULTS_BASE_DIR.exists():
            print(f"[ERROR] Direktori results tidak ditemukan: {RESULTS_BASE_DIR}")
            sys.exit(1)

        model_dirs = sorted([
            d for d in RESULTS_BASE_DIR.iterdir()
            if d.is_dir() and any(d.glob("transcription_*.txt"))
        ])

        if not model_dirs:
            print(f"[ERROR] Tidak ada hasil transkripsi ditemukan di {RESULTS_BASE_DIR}/")
            print("        Jalankan inference terlebih dahulu.")
            sys.exit(1)

        print(f"  Ditemukan {len(model_dirs)} model untuk dievaluasi:")
        for d in model_dirs:
            print(f"    📁 {d.name}")

        all_results = {}
        for model_dir in model_dirs:
            eval_results = evaluate_model(model_dir)
            if eval_results:
                all_results[model_dir.name] = eval_results

        if all_results:
            print(f"\n{'=' * 60}")
            print(f"  🏆 RINGKASAN PERBANDINGAN SEMUA MODEL")
            print(f"{'=' * 60}")
            for model, results in all_results.items():
                avg_wer = sum(r["wer"] for r in results) / len(results)
                avg_cer = sum(r["cer"] for r in results) / len(results)
                valid_rtf = [r["rtf"] for r in results if r.get("rtf", 0.0) > 0]
                avg_rtf = sum(valid_rtf) / len(valid_rtf) if valid_rtf else 0.0
                
                der_list = [r["der"] for r in results if "der" in r]
                der_str = f" | AVG DER: {sum(der_list)/len(der_list):.2f}%" if der_list else ""
                
                print(f"\n  📌 {model}")
                print(f"     AVG WER: {avg_wer:.2f}%  |  AVG CER: {avg_cer:.2f}%{der_str}  |  AVG RTF: {avg_rtf:.4f}")
            print(f"\n{'=' * 60}")
            print("\n✅ Evaluasi semua model selesai!")
        else:
            print("\n❌ Tidak ada evaluasi yang berhasil dilakukan.")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Evaluasi ASR vs Ground Truth")
    parser.add_argument("--model", type=str, default=None,
                        help="Nama model spesifik (misal: omniasr, faster_whisper). Kosongkan untuk evaluasi semua.")
    args = parser.parse_args()
    main(model_name=args.model)
