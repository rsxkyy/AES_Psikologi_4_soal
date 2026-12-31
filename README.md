# AES_Psikologi_4_soal

Implementasi **Automatic Essay Scoring (AES)**: penilaian otomatis jawaban esai ujian *Teori Kepribadian* (Psikologi) menggunakan LLM **LLaMA 3.3 70B Instruct** via [OpenRouter](https://openrouter.ai/), serta eksperimen **pemadatan prompt** terhadap akurasi dan efisiensi penilaian.

## Ringkasan eksperimen

Empat soal esai (skor maksimum 20, 20, 25, dan 35) dinilai oleh LLM pada **lima kondisi konteks**:

| Kondisi | Makna |
|---|---|
| **K0** | Konteks asli, tanpa pemadatan (baseline) |
| **K1** | Pemadatan leksikal: penghapusan kata henti bahasa Indonesia (PySastrawi), dengan mempertahankan negasi dan seluruh kata yang muncul pada rubrik |
| **K2-90 / K2-70 / K2-50** | Pemadatan LLMLingua-2 (`microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank`) dengan rasio retensi token 0,9 / 0,7 / 0,5 |

Pemadatan hanya diterapkan pada **konteks** (instruksi penilai, rubrik, contoh few-shot). Teks soal dan jawaban mahasiswa tidak dipadatkan. Contoh few-shot pada notebook versi publik ini telah **dianonimkan**; teks jawaban mahasiswa yang asli tidak disertakan karena alasan etika penelitian.

Metrik evaluasi: RMSE, NRMSE (ternormalisasi skor maksimum), reduksi token masukan, estimasi biaya USD, latensi, persentase output valid, dan uji **Wilcoxon signed-rank** (kondisi Kx vs K0).

Parameter inferensi identik pada semua kondisi: `temperature=0`, `top_p=1`, dan batas token keluaran `max_tokens`. Panggilan penilaian juga menetapkan urutan provider OpenRouter ke DeepInfra melalui `extra_body`.

Catatan parameter untuk versi 1.0: saat percobaan berjalan, panggilan API mengirim `max_tokens=150` meskipun konstanta `MAX_TOKENS` semula tertulis 50. Keluaran model hanya ±2 token (`token_output` bernilai 2 pada seluruh 1.700 baris `hasil_penilaian_detail_s5.csv`), jauh di bawah kedua batas, sehingga selisih ini tidak memengaruhi hasil sama sekali. Kode pada versi saat ini telah dipersatukan memakai `MAX_TOKENS`, yang kini bernilai 150 selaras dengan konfigurasi percobaan. Notebook `skp6.ipynb` (eksperimen K3) memakai nilai 150 yang sama.

## Berkas penting

| Berkas | Isi |
|---|---|
| `skp5.ipynb` | Notebook utama: data soal & rubrik, pemadatan K1/K2, penilaian, evaluasi, visualisasi |
| `skp2.ipynb` | Versi notebook sebelumnya (arsip pengembangan) |
| `_rubrik_dump.txt` | Teks lengkap instruksi penilai, keempat soal, dan rubrik penilaian |
| `ringkasan_metrik_s5.csv` | RMSE/NRMSE/token/biaya/latensi/validitas/Wilcoxon per soal × kondisi |
| `hasil_penilaian_detail_s5.csv` | Hasil per jawaban (skor dosen, skor LLM, galat, token, latensi, kondisi) |
| `hasil_wilcoxon_s5.csv` | Rincian uji Wilcoxon |
| `aes_log_soal5.txt` | Log eksekusi percobaan |
| `grafik_*.png`, `visualisasi_s5.png` | Grafik hasil |

Berkas berikut **tidak disertakan** di repositori publik (memuat data esai mahasiswa): dataset uji (`jawaban_uji.csv`, `skor_dosen_uji.csv`), cache kompresi K2 (`k2_cache_soal1–4.json`), dan tangkapan layar prompt. Cache K2 akan dibuat ulang otomatis saat notebook dijalankan.

## Cara menjalankan

### 1) Lingkungan

Python 3.10+ (diuji pada 3.12). Pasang dependensi:

```bash
pip install pandas numpy scipy matplotlib tqdm python-dotenv openai PySastrawi llmlingua
```

- `PySastrawi` diperlukan untuk kondisi **K1**; jika tidak terpasang, K1 dilewati otomatis.
- `llmlingua` diperlukan untuk kondisi **K2**; jika tidak terpasang, K2 dilewati otomatis. Pemadatan K2 berjalan di CPU dan cukup berat pada pemakaian pertama.

### 2) Kunci API

Buat berkas `.env` di folder yang sama dengan notebook:

```
OPENROUTER_API_KEY=kunci_anda
```

Kunci dapat dibuat di https://openrouter.ai/settings/keys. Kebutuhan token percobaan penuh (340 jawaban × 5 kondisi) tercatat pada log eksekusi tersimpan.

### 3) Data uji

Letakkan dua berkas CSV pada folder kerja (tidak ada di repositori publik):

- `jawaban_uji.csv` — kolom: `id`, `no_soal`, `jawaban`
- `skor_dosen_uji.csv` — kolom: `id`, `no_soal`, `skor_dosen`

`no_soal` bernilai 1–4. Skor dosen adalah *ground truth* dan dipisahkan agar tidak terlihat model saat menilai.

### 4) Menjalankan notebook

Buka `skp5.ipynb` (Jupyter, VS Code, atau sejenisnya) dan jalankan sel **berurutan dari atas ke bawah**. Alurnya:

1. Impor pustaka; ketersediaan PySastrawi/llmlingua diperiksa otomatis.
2. Muat `.env`, konfigurasi klien OpenRouter, uji koneksi API.
3. Data soal, rubrik, dan contoh few-shot dimuat dari sel `SOAL_DATA`.
4. Dataset uji dibaca dan digabungkan dengan skor dosen.
5. Pemadatan K1 disiapkan; pemadatan K2 dijalankan (atau dimuat dari cache `k2_cache_soal{1..4}.json` bila sudah ada).
6. Loop utama menilai setiap jawaban pada setiap kombinasi soal × kondisi.
7. Evaluasi menghasilkan CSV metrik, uji Wilcoxon, dan grafik di folder kerja.

### 5) Mengubah konfigurasi

Konstanta utama berada pada sel "Environment, Logging, API & Model": `MODEL_NAME`, `TEMPERATURE`, `TOP_P`, `MAX_TOKENS`, `HARGA_INPUT_PER_1K`, `HARGA_OUTPUT_PER_1K` (tarif token OpenRouter, USD per 1.000 token). Rasio pemadatan K2 diatur pada `RASIO_K2`. Hapus berkas cache K2 bila ingin kompresi dihitung ulang.

## skp6 — Eksperimen K3 (pemisahan kontribusi komponen konteks)

`skp6.ipynb` menguji varian pemadatan **K3**: instruksi dan rubrik dipadatkan LLMLingua-2 (dipinjam dari cache K2), sedangkan **contoh penilaian few-shot dibiarkan utuh**. Kondisinya K3-90 / K3-70 / K3-50, dengan label yang sepadan satu-satu dengan K2-90 / K2-70 / K2-50 sehingga hasil keduanya dapat dibandingkan langsung per soal (RMSE, token, reduksi, biaya, Wilcoxon vs K0).

Notebook ini memuat ulang fungsi dan data soal dari `skp5.ipynb` saat runtime, memprioritaskan salinan `_PRIVAT/skp5.ipynb` agar contoh few-shot yang dinilai adalah teks asli; jika hanya versi publik yang tersedia, eksekusi berhenti dengan pesan agar data privat disiapkan lebih dahulu. Berkas privat yang dibaca: `_PRIVAT/skp5.ipynb`, `_PRIVAT/jawaban_uji.csv`, `_PRIVAT/skor_dosen_uji.csv`, `_PRIVAT/k2_cache_soal1–4.json`, serta hasil s5 (`hasil_penilaian_detail_s5.csv`, `ringkasan_metrik_s5.csv`) sebagai baseline pembanding. Keluarannya menggunakan akhiran `_s6`. Ringkasan desainnya: pada K2-50 seluruh konteks berkurang 48,43% karakter, sedangkan pada varian K3-50 (contoh utuh) reduksi konteks diperkirakan 22,05% — notebook mencetak verifikasi total ini dan akan menandai ketika nilainya tidak sesuai harapan.

## Sitasi

Bila repositori ini dirujuk dalam karya ilmiah, cantumkan URL: https://github.com/rsxkyy/AES_Psikologi_4_soal beserta tanggal akses.
