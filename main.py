"""
ASR Experiment — Main Orchestrator

Pipeline modular:
1. Inference: Transcribe audio menggunakan model yang dipilih
2. Evaluasi: Hitung WER/CER vs ground truth

Usage:
    uv run python main.py                         # Jalankan semua model
    uv run python main.py --model omniasr          # Hanya OmniASR
    uv run python main.py --model faster_whisper   # Hanya Faster-Whisper
    uv run python main.py --eval-only              # Hanya evaluasi (tanpa inference)
    uv run python main.py --eval-only --model omniasr  # Evaluasi hanya model tertentu
"""

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
import sys
import argparse
from pathlib import Path

# Tambahkan project root ke path
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))


AVAILABLE_MODELS = {
    "omniasr": {
        "name": "omniASR_LLM_Unlimited_1B_v2",
        "module": "scripts.run_omniasr",
    },
    "faster_whisper": {
        "name": "Faster-Whisper large-v3 (int8)",
        "module": "scripts.run_faster_whisper",
    },
    "custom_pipeline": {
        "name": "Faster-Whisper large-v3 + Pyannote (Custom Pipeline)",
        "module": "scripts.run_custom_pipeline",
    },
    "whisperx": {
        "name": "WhisperX (large-v3 + Pyannote + wav2vec2 Alignment)",
        "module": "scripts.run_whisperx",
    },
    "voxtral": {
        "name": "Voxtral-Small-24B-2507 (4-bit + CPU Offload)",
        "module": "scripts.run_voxtral",
    },
    "lfm": {
        "name": "LFM2.5-Audio-1.5B",
        "module": "scripts.run_lfm",
    },
    "qwen_asr": {
        "name": "Qwen3-ASR-1.7B",
        "module": "scripts.run_qwen_asr",
    },
}


def run_model(model_key):
    """Jalankan inference untuk satu model."""
    model_info = AVAILABLE_MODELS[model_key]

    print("\n" + "─" * 60)
    print(f"  INFERENCE: {model_info['name']}")
    print("─" * 60)

    import importlib
    mod = importlib.import_module(model_info["module"])
    mod.main()


def run_evaluation(model_name=None):
    """Jalankan evaluasi WER/CER."""
    print("\n" + "─" * 60)
    if model_name:
        print(f"  EVALUASI (WER / CER) — Model: {model_name}")
    else:
        print(f"  EVALUASI (WER / CER) — Semua model")
    print("─" * 60)

    from scripts.evaluate import main as evaluate_main
    evaluate_main(model_name=model_name)


def main():
    parser = argparse.ArgumentParser(
        description="ASR Experiment — Orchestrator untuk berbagai model ASR",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Contoh penggunaan:
  uv run python main.py                          # Jalankan semua model + evaluasi
  uv run python main.py --model omniasr           # Hanya OmniASR
  uv run python main.py --model faster_whisper    # Hanya Faster-Whisper
  uv run python main.py --eval-only               # Evaluasi semua model (tanpa inference)
  uv run python main.py --eval-only --model omniasr  # Evaluasi model tertentu saja
        """,
    )
    parser.add_argument(
        "--model",
        type=str,
        choices=list(AVAILABLE_MODELS.keys()) + ["all"],
        default="all",
        help="Model yang akan dijalankan (default: all)",
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Hanya jalankan evaluasi (skip inference)",
    )

    args = parser.parse_args()

    # Tentukan model yang akan diproses
    if args.model == "all":
        models_to_run = list(AVAILABLE_MODELS.keys())
    else:
        models_to_run = [args.model]

    print("=" * 60)
    print("  🎙️  ASR Experiment")
    if args.model == "all":
        print(f"  Models: {', '.join(AVAILABLE_MODELS[m]['name'] for m in models_to_run)}")
    else:
        print(f"  Model: {AVAILABLE_MODELS[args.model]['name']}")
    print(f"  Mode: {'Evaluasi saja' if args.eval_only else 'Inference + Evaluasi'}")
    print("=" * 60)

    # ── Step 1: Inference ──
    if not args.eval_only:
        for model_key in models_to_run:
            run_model(model_key)

    # ── Step 2: Evaluasi ──
    if args.model == "all":
        run_evaluation(model_name=None)  # Evaluasi semua model
    else:
        run_evaluation(model_name=args.model)

    print("\n" + "=" * 60)
    print("  🎉 Experiment selesai!")
    print("  📂 Hasil di: results/")
    print("=" * 60)


if __name__ == "__main__":
    main()
