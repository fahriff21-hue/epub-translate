# epub-translate

Terjemahkan EPUB berbahasa Jepang menjadi dokumen Word (.docx) berbahasa Indonesia
menggunakan model **NLLB-200 600M** (ONNX, berjalan offline di CPU/GPU lokal).

Dua cara pakai:

| Cara | Kebutuhan | Cocok untuk |
|------|-----------|-------------|
| **EXE** (`AutoTL.Cli.exe`) | Windows 64-bit saja | Pengguna umum — tidak perlu install apa pun |
| **Python** (`epub_translate.py`) | Python 3.10+ + pip packages | Linux/macOS atau ingin modifikasi |

---

## 1. Pakai EXE (Windows, tanpa install)

1. Unduh `AutoTL.Cli.exe` dari repo ini (disimpan via Git LFS — klik *Download raw*).
   Atau clone: `git lfs install && git clone https://github.com/fahriff21-hue/epub-translate.git`
2. Taruh EXE di folder mana pun.
3. Unduh model NLLB (lihat bagian *Model* di bawah) dan taruh di `models/nllb-200-600M-onnx-ort`.
4. Jalankan:

```powershell
AutoTL.Cli.exe epub "novel.epub" "models/nllb-200-600M-onnx-ort" --limit 100
```

Selesai. DOCX muncul di sebelah file EPUB dan otomatis dibuka di Word.

### Opsi

```
AutoTL.Cli.exe epub <epub> <modelDir> [opsi]

  --out <path.docx>   lokasi output (default: <nama epub> -terjemahan.docx)
  --from jpn_Jpan     bahasa sumber  (default jpn_Jpan)
  --to ind_Latn       bahasa target  (default ind_Latn)
  --limit N           hanya N blok pertama (untuk uji cepat)
  --no-open           jangan buka Word otomatis
```

### Contoh lain

```powershell
# Uji cepat 30 blok
AutoTL.Cli.exe epub "novel.epub" "models/nllb-200-600M-onnx-ort" --limit 30

# Terjemahkan penuh (lama di CPU: ~3 detik/blok)
AutoTL.Cli.exe epub "novel.epub" "models/nllb-200-600M-onnx-ort"

# Bahasa lain (mis. Jepang -> Inggris)
AutoTL.Cli.exe epub "novel.epub" "models/nllb-200-600M-onnx-ort" --to eng_Latn
```

---

## 2. Pakai Python (semua OS)

```bash
pip install -r requirements.txt
python3 epub_translate.py novel.epub --limit 100
```

Model tetap harus tersedia di `models/nllb-200-600M-onnx-ort` relatif ke script.

---

## Model

Aplikasi ini membutuhkan **NLLB-200-distilled-600M** dalam format ONNX.
Struktur folder yang diharapkan:

```
models/nllb-200-600M-onnx-ort/
├── encoder_model.onnx
├── decoder_model.onnx
├── decoder_with_past_model.onnx
├── decoder_model.onnx_data      (opsional, external weights)
├── decoder_with_past_model.onnx_data
├── sentencepiece.bpe.model
├── tokenizer.json
└── generation_config.json
```

Cara termudah mendapatkannya: jalankan AutoTL (aplikasi penuh) lalu pilih model
NLLB-200 dari katalog — ia mengunduh dan menaruhnya di `%APPDATA%/AutoTL/models/`.
Salin folder hasil unduhan ke `models/nllb-200-600M-onnx-ort` di sebelah EXE.

Atau ekspor sendiri dari HuggingFace:

```bash
pip install optimum[onnxruntime]
optimum-cli export onnx --model facebook/nllb-200-distilled-600M \
    --task text2text-generation nllb-onnx/
```

---

## Catatan performa

- CPU: ±3 detik per blok (~200–300 kata). Novel 3000 blok ≈ 2,5–3 jam.
- GPU (CUDA): jauh lebih cepat bila `onnxruntime-gpu` terpasang (versi Python).
- `--limit N` menghentikan tepat setelah N blok, jadi bisa dicicil.

## Batasan

- Hanya EPUB teks (bukan EPUB komik/gambar).
- Gambar dari EPUB **tidak** disertakan pada output saat ini.
- Format DOCX sederhana: A4, Cambria Math 16pt, heading bab 25pt.
- Kualitas terjemahan mengikuti NLLB-200 600M — kalimat panjang bisa kurang natural.

## Lisensi

MIT untuk kode. Model NLLB-200 mengikuti lisensi CC-BY-NC 4.0 dari Meta
(hanya untuk riset / non-komersial).
