# Keluaran analisis temporal (Langkah 6, RQ3)

Dibuat oleh `analisis_awal/temporal_mbg.py`. Semua file di sini berupa agregat (tanpa teks unggahan atau identitas akun), jadi aman untuk repo publik. Contoh teks unggahan pada minggu lonjakan disimpan terpisah di `data/temporal/` yang di-gitignore.

## Cara menjalankan

Dari root repo:

```bash
pip install pandas numpy scipy matplotlib
python analisis_awal/temporal_mbg.py \
  --posts ~/Downloads/posts_preprocessed.jsonl \
  --dokumen ~/Downloads/dokumen_bertopik.csv
```

Masukan: `posts_preprocessed.jsonl` (35.714 unggahan, TK2), `dokumen_bertopik.csv` (keluaran `topik_mbg.py`), dan `output_BERTopic/ringkasan_topik_mbg.csv` (label topik, dibaca otomatis). Jika label topik diperbarui, cukup jalankan ulang.

## Isi folder

| File | Isi |
|---|---|
| `volume_proporsi_bulanan.csv` | Jumlah unggahan per bulan menurut kode relevansi dan batch, serta proporsi kendala |
| `jumlah_topik_kendala_bulanan.csv` | Jumlah unggahan per topik kendala per bulan |
| `proporsi_topik_kendala_bulanan.csv` | Proporsi (%) setiap topik kendala terhadap seluruh unggahan per bulan |
| `proporsi_topik_kendala_mingguan.csv` | Sama, per minggu (Senin sebagai awal minggu) |
| `topik_dominan_per_bulan.csv` | Topik kendala terbanyak tiap bulan |
| `pola_sebaran_topik_kendala.csv` | Bulan aktif, konsentrasi di bulan puncak, jumlah episode, dan pola tiap topik |
| `episode_lonjakan_mingguan.csv` | Episode lonjakan dengan proporsi sebelum, puncak, dan sesudah |
| `perbandingan_2025_2026.csv` | Proporsi Jan sampai Okt 2025 dan 2026, uji dua proporsi, koreksi Holm, Spearman tren |
| `uji_asosiasi_topik_bulan.csv` | Chi-square topik kendala x bulan dan Cramér's V |
| `sensitivitas_*.csv` | Proporsi kendala bulanan pada varian month_wide saja, dokumen unik, tanpa outlier |
| `posisi_dalam_bulan_month_wide.csv` | Posisi rata-rata unggahan di dalam bulan pada jendela yang kena atau tidak kena batas 300 |
| `gambar1` sampai `gambar5` | Komposisi relevansi, heatmap topik, garis lima topik, sebelum dan sesudah lonjakan, sensitivitas |

## Aturan yang dipakai

- Satuan waktu utama: bulan UTC (sama dengan jendela pengumpulan).
- Intensitas: proporsi unggahan topik terhadap seluruh unggahan pada periode yang sama, karena jumlah absolut dibatasi 300 hasil per jendela.
- Minggu lonjakan: sedikitnya 20 unggahan topik dan proporsi minimal 3 kali proporsi topik sepanjang periode. Minggu berurutan digabung menjadi satu episode.
- Pola: terpusat (>= 40% unggahan di satu bulan), berulang (lonjakan di >= 2 bulan berbeda), persisten (>= 5 unggahan pada >= 18 dari 22 bulan), selain itu tersebar rendah.
