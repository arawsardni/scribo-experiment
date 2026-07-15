# 🧪 Laporan Komprehensif Eksperimen ASR (Automatic Speech Recognition)

Dokumen ini merangkum seluruh eksperimen yang telah dilakukan secara mendalam dalam proyek ini. Tujuan utama dari rentetan eksperimen ini adalah untuk menemukan dan merancang *pipeline* ASR terbaik yang menyeimbangkan **akurasi (baik transkripsi teks maupun *speaker diarization*)**, **efisiensi komputasi (VRAM & waktu proses/RTF)**, dan **keandalan** untuk beroperasi pada lingkungan perangkat keras lokal tingkat konsumen (khususnya GPU NVIDIA RTX 3060 12GB).

Secara garis besar, eksperimen telah dieksekusi dalam tiga fase utama:
1. **Benchmarking Model ASR Utama**: Mengadu performa model *Encoder-Decoder* tradisional (Faster-Whisper) melawan gelombang baru model ASR berbasis *Decoder-only Large Language Model* (LLM).
2. **Studi Ablasi (Ablation Study) pada Model LLM**: Menginvestigasi dan membedah dampak dari prapemrosesan *Voice Activity Detection* (VAD) serta mekanisme *Batch Processing* pada model autoregresif (Studi Kasus: OmniASR).
3. **Optimasi Pipeline & Diarization**: Mengomparasi *Custom Pipeline* (arsitektur pemrosesan sekuensial Pyannote + Faster-Whisper dengan algoritma penggabungan kustom tingkat kata) melawan *pipeline* populer **WhisperX**.

---

## 1. Eksperimen Benchmarking Model (LLM ASR vs Dedicated ASR)

### 🎯 Tujuan
Eksperimen ini dirancang untuk menjawab hipotesis: *Apakah model ASR generasi baru berbasis LLM (seperti Qwen ASR, OmniASR, LFM, dan Voxtral) yang sedang tren saat ini mampu memberikan akurasi bahasa dan efisiensi yang lebih baik daripada model STT (Speech-to-Text) terdedikasi (Whisper)?*

### 🔬 Metodologi Spesifik
- **Dataset Evaluasi**: Menggunakan 2 sampel audio *meeting* nyata berbahasa Indonesia dengan tantangan berbeda:
  - **AFO (32.33 menit)**: Audio yang relatif lebih bersih dan stabil.
  - **ITO (90.37 menit)**: Audio percakapan panjang, dinamis, dengan kebisingan latar.
- **Hardware**: GPU NVIDIA RTX 3060 (12GB VRAM), RAM 32GB, CPU AMD Ryzen 5.
- **Parameter Uji & Perlakuan Khusus**:
  1. **faster-whisper-large-v3**: Berjalan sebagai *baseline* pada kuantisasi `int8`, dengan `beam_size=5`. Memanfaatkan filter VAD bawaan (`min_silence_duration_ms=500`).
  2. **Qwen3-ASR-1.7B**: Dijalankan dengan kuantisasi 4-bit (`nf4` via `BitsAndBytesConfig`) dan *CPU offload* agar VRAM dibatasi maksimal 4GB. Audio dipotong dengan VAD (maksimal 29 detik per *chunk*) dan diberikan *context window* 150 karakter dari teks sebelumnya untuk menjaga konteks kalimat.
  3. **omniASR_LLM_Unlimited_1B_v2**: Berjalan secara multilingual *auto-detect*.
  4. **Voxtral-Small-24B (mistralai)**: Model raksasa (24 Miliar parameter) dipaksa masuk ke mesin lokal menggunakan kuantisasi 4-bit dan *CPU offload* agresif. Waktu *loading* model dibiarkan sangat lama (mencapai ~20 menit) hanya demi menguji kapabilitas inferensinya.
  5. **LFM2.5-Audio-1.5B (LiquidAI)**: Berjalan secara *native* pada tipe komputasi `bfloat16`.
- **Metrik Utama**: *Word Error Rate* (WER), *Character Error Rate* (CER), Peak VRAM (diukur via pynvml), dan *Real-Time Factor* (RTF).

### 📊 Hasil Percobaan Detail

| Model | WER (AFO) | WER (ITO) | Rata-rata WER | Rata-rata Peak VRAM | Rata-rata RTF |
|---|---|---|---|---|---|
| **faster-whisper-large-v3** | 12.25% | 40.74% | **26.50%** | ~2970.0 MB | **0.0684** |
| **Qwen3-ASR-1.7B** | 26.15% | 74.92% | **50.53%** | ~2354.0 MB* | 0.1263 |
| **omniASR_LLM_1B_v2** | 33.08% | 104.99% | **69.03%** | ~5723.9 MB | 0.2494 |
| **Voxtral-Small-24B** | 100.00% | 100.00% | **100.00%** | ~8757.0 MB | 0.0054 (Gagal) |
| **LFM2.5-Audio-1.5B** | 185.80% | 249.94% | **217.87%** | ~6245.0 MB | 0.0675 |

*\*VRAM Qwen direkayasa agar rendah melalui batasan artifisial (`max_memory`).*

### 💡 Insight yang Diambil
1. **Kegagalan Fatal LLM untuk Multilingual (Bahasa Indonesia)**: Model seperti Voxtral dan LFM gagal secara dramatis. Voxtral memberikan *output* kosong (0 kata), sementara LFM mengalami halusinasi ekstrem (menghasilkan 18.980 kata dari *ground truth* yang hanya 7.551 kata). Ini membuktikan bahwa arsitektur mereka belum dilatih secara matang untuk spektrum bahasa di luar Bahasa Inggris.
2. **Keterbatasan Konteks pada LLM ASR**: Meskipun Qwen3-ASR telah dibekali VAD dan *context prompting*, ia gagal mempertahankan konsistensi pada audio panjang (ITO), di mana tingkat kesalahannya melonjak menjadi 74.92% (berbanding 40.74% milik Whisper).
3. **Validasi Baseline**: **Faster-Whisper (`int8`) tetap menjadi standar emas tak tergoyahkan**. Arsitektur *Encoder-Decoder* miliknya sangat tangguh memproses sinyal akustik bising tanpa terjebak pada halusinasi degeneratif layaknya model *Decoder-only*.

---

## 2. Eksperimen Ablasi pada Model LLM (Studi Kasus OmniASR)

### 🎯 Tujuan
Mengingat tingkat *error* yang tinggi pada LLM ASR, eksperimen ini bertujuan untuk mendiagnosis apakah masalah terletak pada cara kita memasukkan input suara (sepanjang apa audio diumpankan ke *prompt*). Kita meneliti dampak prapemrosesan *Voice Activity Detection* (VAD) dan *Batching* terhadap stabilitas LLM menggunakan model OmniASR.

### 🔬 Metodologi Spesifik
Audio yang persis sama diproses melalui OmniASR dengan 3 kondisi:
1. **No VAD**: Audio dimasukkan secara kasar.
2. **VAD Only**: Audio dipotong berdasarkan segmen bicara, meniadakan *silence*. Segmen diproses berurutan (sekuensial).
3. **VAD + Batch Processing**: Segmen hasil VAD ditumpuk ke dalam ukuran `batch_size=4` untuk diproses berbarengan dalam satu waktu komputasi GPU.

### 📊 Hasil Percobaan Detail (Rata-rata)

| Konfigurasi OmniASR | Rata-rata WER | Rata-rata CER | Rata-rata RTF | Rata-rata Peak VRAM |
|---|---|---|---|---|
| **No VAD** | 72.36% | 51.30% | 0.1821 | ~8843 MB |
| **VAD Only** | 71.93% | 42.98% | **0.1602** | ~7848 MB |
| **VAD + Batch Processing** | **69.03%** | **38.92%** | 0.2494 | **~5723 MB** |

### 💡 Insight yang Diambil
1. **Keheningan (*Silence*) adalah Musuh LLM**: Penambahan VAD sukses menurunkan *Error Rate* secara konsisten. Tanpa VAD, ketika LLM ASR mendengarkan "kehampaan", sifat autoregresifnya cenderung memaksa *text generation* yang berujung pada halusinasi/pengulangan kalimat tanpa ujung.
2. **Trade-off Batching pada Autoregressive Model**: Penerapan *Batching* berhasil menekan kebocoran memori secara signifikan (VRAM turun ~35% menjadi 5.7GB). Namun, ini memunculkan anomali: waktu inferensi justru **melambat** (RTF naik menjadi 0.24). Hal ini disebabkan oleh mekanisme *padding tensor* (pengisian *zeros*); jika dalam satu *batch* ukuran memori terdapat segmen pendek dan segmen panjang, segmen pendek harus di-*pad* secara masif, memaksa GPU menghitung token kosong berulang kali.

---

## 3. Eksperimen Pipeline & Diarization (Custom Pipeline vs WhisperX)

### 🎯 Tujuan
Fase krusial ini bertujuan untuk menemukan metode **Speaker Diarization** (pelabelan "Siapa Berbicara Apa") yang paling presisi. Kita membandingkan sistem *Custom Pipeline* (yang Anda buat secara terpisah menggunakan Faster-Whisper dan Pyannote dengan logika *merger* kustom) melawan **WhisperX** yang merupakan *industry standard* untuk diarization super cepat menggunakan metode *forced alignment*.

### 🔬 Metodologi Spesifik
- Keduanya berpusat pada model ASR `faster-whisper-large-v3` (`int8`) dan model diarization `pyannote/speaker-diarization-community-1`.
- **Custom Pipeline**: 
  - Melakukan ekstraksi kata-per-kata beserta cap waktu (*word-level timestamps*) secara mandiri.
  - Menggunakan algoritma penggabungan kustom (`merger_service.py`) dengan strategi pintar: Menghitung persentase tumpang tindih (*max overlap*) waktu kata dengan segmen *speaker*. Jika kata jatuh di celah jeda, algoritma jatuh ke metode *midpoint fallback*.
  - Aturan batas: maksimal 30 detik per segmen (`MAX_SEGMENT_DURATION`), maksimal 1 detik jeda (`MAX_GAP_SECONDS`), dan pemecahan berdasarkan tanda baca.
- **WhisperX**:
  - Menggunakan *batch_size=8* untuk transkripsi memori-padat.
  - Melakukan *forced-alignment* fonem menggunakan model sekunder `wav2vec2`.
- Mengukur **Diarization Error Rate (DER)** sebagai parameter keberhasilan utama.

### 📊 Hasil Percobaan Detail

| Metrik | Custom Pipeline | WhisperX | Pemenang |
| :--- | :--- | :--- | :--- |
| **WER (Word Error Rate)** | **29.00%** | 29.17% | **Seimbang** |
| **CER (Char Error Rate)** | 19.21% | 19.21% | **Seimbang** |
| **DER (Diarization Error)** | **35.14%** *(Afo: 28.7%, Ito: 41.6%)* | 46.30% *(Afo: 40.5%, Ito: 52.1%)* | **Custom Pipeline** |
| **Kecepatan (RTF)** | **0.0622** | 0.0623 | **Sama Cepat** |
| **Peak VRAM** | 2968.2 MB | **2373.2 MB** | **WhisperX** |

### 🔍 Deep Dive: Misteri Batching & Efisiensi VRAM (Custom Pipeline vs WhisperX)
Berdasarkan log historis dan diskusi eksplorasi sebelumnya, sempat ditemukan anomali di mana *Custom Pipeline* mengalami lonjakan (*spike*) penggunaan VRAM hingga **5 GB** di latar belakang saat mencoba menggunakan modul `BatchedInferencePipeline` bawaan *faster-whisper* (meskipun *script monitoring* pynvml kadang hanya mencatat Peak di kisaran 3 GB karena interval *sampling*). Di sisi lain, **WhisperX** mampu berjalan sangat efisien dan cepat (RTF ~0.062) dengan VRAM konstan di kisaran **2.3 GB - 2.4 GB** tanpa menggunakan modul *batching inference* tersebut.

**Mengapa fenomena ini terjadi?**
1. **Overhead pada BatchedInferencePipeline**: Pada *Custom Pipeline*, ketika kita menaikkan *batch size* (misal dari 1 ke 16) menggunakan kelas `BatchedInferencePipeline`, yang terjadi bukanlah efisiensi, melainkan penumpukan alokasi memori paralel yang memicu *hidden memory spike*. Kelas ini belum cukup optimal mengatur *padding* untuk rentang audio yang sangat bervariasi panjangnya.
2. **Rahasia *Sorting* & *Chunking* WhisperX**: Alih-alih bergantung pada *pipeline batching* level atas, WhisperX membedah audio menggunakan VAD yang sangat ketat, lalu secara krusial **mengurutkan (sorting) segmen tersebut berdasarkan durasinya** sebelum diproses. Segmen yang ukurannya mirip disatukan dalam satu tumpukan matriks dinamis dan dilempar langsung ke fungsi *low-level* `CTranslate2` (`transcribe_iterable`). Logika penyusunan balok memori inilah yang membuat WhisperX sangat efisien tanpa lonjakan memori liar.

### 💡 Insight yang Diambil
1. **Keunggulan Intelektual Algoritma Custom Merger**: Pendekatan logika kustom pada *Custom Pipeline* terbukti mencetak **DER 35.14%**, menang telak menumbangkan algoritma bawaan WhisperX (46.30%). Algoritma *midpoint fallback* dan *smart grouping* sangat piawai menghindari atribusi *speaker* yang meleset akibat ketidakselarasan batas detik.
2. **Mitos Kecepatan WhisperX Tumbang**: Secara mengejutkan, ketika berjalan pada sistem lokal dengan arsitektur CTranslate2 (Faster-Whisper) yang dioptimasi, *Custom Pipeline* mencatat kecepatan yang **sama persis** dengan WhisperX (RTF ~0.062). Asumsi bahwa pemisahan proses STT dan Diarization akan memakan waktu 2x lipat ternyata salah besar!
3. **Kelemahan *Forced-Alignment***: WhisperX menggunakan Wav2Vec2 untuk menekan fonem agar pas dengan detik audio. Akan tetapi, untuk audio *meeting* berbahasa Indonesia yang kasual, metode pemaksaan ini justru merusak transisi napas antar *speaker*, mengakibatkan lonjakan *Diarization Error*.

---

## 🏆 Kesimpulan Akhir & Rekomendasi
Dari ribuan baris kode yang dieksekusi dan ratusan metrik yang diekstraksi, kesimpulan teknis final untuk arsitektur ASR proyek ini adalah:

1. **Jauhi Model ASR Berbasis LLM (untuk saat ini)**: Jangan tergiur dengan klaim parameter besar. Untuk *zero-shot speech recognition* multibahasa (terutama Indonesia), arsitektur model-model ASR LLM *open-source* modern belum ada yang bisa mendekati reliabilitas keluarga Whisper.
2. **Terapkan VAD Tanpa Syarat**: VAD bukan sekadar penghemat komputasi, melainkan 'perisai anti-halusinasi' wajib untuk model generatif apa pun.
3. **Arsitektur Pilihan: Custom Pipeline (Pyannote + Faster-Whisper + Custom Merger)**.
   - Ia sama cepatnya dengan pustaka *third-party* yang ada di pasaran.
   - Kemampuan deteksi pemisahan percakapannya (*Diarization*) ~11% lebih akurat secara *head-to-head*.
   - Sepenuhnya dapat dimodifikasi logika pengelompokan kalimatnya (`merger_service.py`), membuatnya sangat adaptif terhadap kebutuhan bisnis pengarsipan dokumen *meeting* profesional.
