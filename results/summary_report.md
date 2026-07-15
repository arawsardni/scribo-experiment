# Ringkasan Evaluasi Model ASR

Berdasarkan hasil pengujian dari berbagai model ASR (Automatic Speech Recognition) yang dilakukan, berikut adalah tabel perbandingan performa yang mencakup Word Error Rate (WER), Character Error Rate (CER), rata-rata penggunaan Peak VRAM, dan Real-Time Factor (RTF).

## Tabel Ringkasan Hasil

> [!NOTE]
> **Disclaimer:** Eksperimen ini sudah menggunakan perlakuan yang sama kepada semua model yaitu metode **VAD + Batch Processing** dan dilakukan kuantisasi agar mencapai resource usage mendekati `faster-whisper`.

| Model | Rata-rata WER | Rata-rata CER | Rata-rata Peak VRAM | Rata-rata RTF | Karakteristik & Catatan |
|---|---|---|---|---|---|
| **faster-whisper-large-v3** | **26.50%** | **17.32%** | ~2970.0 MB | 0.0684 | **Baseline** |
| **Qwen3-ASR-1.7B** | 50.53% | 34.33% | **~2354.0 MB** | 0.1263 | VRAM terendah, namun akurasi kurang. |
| **omniASR_LLM_Unlimited_1B_v2** | 69.03% | 38.92% | ~5723.9 MB | 0.2494 | Bagsu dalam bahasa spesifik, kurang excel menghadapi multilingual |
| **LFM2.5-Audio-1.5B** | 201.56% | 126.93% | ~6245.0 MB | **0.0590** | Eng Only |
| **Voxtral-Small-24B** | 100.00% | 100.00% | ~8757.0 MB | 0.0054 | OOM / Bad at Indonesian |

> [!NOTE]
> **Resource Penggunaan:** 
> - GPU: NVIDIA RTX 3060 12GB 
> - CPU: AMD Ryzen 5 5600 6-Core Processor
> - RAM: 32GB

### Spesifikasi & Konfigurasi Eksperimen
- **Hardware Asumsi**: GPU NVIDIA dengan VRAM 12GB (seperti RTX 3060/4070) dan RAM Sistem minimal 32GB.
- **Konfigurasi Khusus Model**:
  - **Voxtral-Small-24B (24 Miliar Parameter)**: Dijalankan dengan metode kuantisasi **4-bit (NF4)** dan fitur *CPU Offload*. Penggunaan VRAM GPU dibatasi maksimal 4.5 GB, sementara sisa memori diletakkan pada RAM Sistem (dibatasi hingga 32 GB) agar model raksasa ini dapat masuk ke hardware lokal.
  - **Model Lainnya (Qwen, LFM, OmniASR, Whisper)**: Berjalan tanpa kuantisasi tambahan (secara default menggunakan tipe data *bfloat16* / *float16*) sesuai ketersediaan VRAM.
- **Prapemrosesan (Preprocessing)**: Seluruh audio diproses menggunakan *Voice Activity Detection* (VAD) untuk mendeteksi segmen bersuara, dan membuang bagian hening yang terlalu panjang sebelum masuk ke model *Automatic Speech Recognition* (ASR).

## Alasan Mengapa Tetap Menggunakan Faster-Whisper

Setelah membandingkan berbagai model alternatif terbaru (termasuk beberapa model berbasis LLM seperti OmniASR, Qwen ASR, LFM, dan Voxtral), kita tetap merekomendasikan dan menggunakan **faster-whisper-large-v3** karena alasan-alasan krusial berikut:

1. **Akurasi yang Tak Tertandingi (Reliability)**: Faster-whisper memiliki Word Error Rate (WER) dan Character Error Rate (CER) yang secara signifikan lebih rendah dibandingkan model-model lainnya (26.50% vs >50%). Model-model berbasis LLM untuk ASR yang diuji saat ini menunjukkan kecenderungan halusinasi, pengulangan teks, atau bahkan gagal total (seperti pada Voxtral dan LFM).
2. **Efisiensi Komputasi (Resource Friendly)**: Berkat dukungan kuantisasi `int8` melalui mesin CTranslate2, faster-whisper mampu berjalan hanya dengan Peak VRAM sekitar 2.9 GB tanpa mengorbankan performa kecepatan. Sementara banyak model LLM ASR lainnya membutuhkan VRAM antara 6 GB hingga belasan GB untuk memproses durasi audio yang panjang. Walaupun Qwen sedikit lebih hemat VRAM dengan CPU offload, hasil transkripsinya masih kurang memuaskan.
3. **Kecepatan Optimal (Speed)**: Faster-whisper mencatatkan nilai RTF rata-rata di angka 0.0684, yang membuktikan bahwa model ini sangat mumpuni untuk kebutuhan pemrosesan data berjumlah besar maupun transkripsi mendekati *real-time*. Inferensinya lebih cepat dari Qwen ASR maupun seri OmniASR.
4. **Stabilitas Ekosistem (Production Ready)**: Faster-whisper dirancang secara spesifik untuk tugas ASR dan sangat teruji di *production pipeline*. Dukungan VAD (Voice Activity Detection) bawaan membuat model ini andal menghindari halusinasi saat menghadapi segmen audio senyap (silence), hal yang masih sering menjadi kendala utama pada arsitektur ASR generasi baru berbasis Decoder-only LLM.
