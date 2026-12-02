# Analisis TK3: cara menjalankan

Folder ini berisi seluruh kode analisis TK3 (data analytics). Kode pengumpulan dan preprocessing TK2 ada di root repo dan `preprocessing/`.

## Data yang dibutuhkan (tidak ada di repo)

Repo ini publik, jadi data unggahan tidak diunggah. Minta ke tim lalu taruh di folder `data/` (otomatis di-gitignore):

| File | Isi | Dari |
|---|---|---|
| `raw_data_MBG.jsonl` | Data mentah hasil pengumpulan | TK2 (Fahri) |
| `posts_preprocessed.jsonl` | 35.714 unggahan hasil preprocessing | TK2 (`preprocessing/`) |
| `dokumen_bertopik.csv` | 35.155 dokumen unik dengan `topic_id` | Langkah 3 (`topik_mbg.py`) |

## Instalasi

```bash
python -m pip install -r requirements.txt                       # pengumpulan dan preprocessing
python -m pip install -r analisis_awal/requirements_topik.txt   # BERTopic, pandas, matplotlib
python -m pip install scipy numpy                               # uji statistik RQ2 dan RQ3
```

Python 3.10 atau lebih baru. BERTopic juga memasang sentence-transformers, UMAP, HDBSCAN, dan scikit-learn.

## Urutan menjalankan (dari root repo)

| Langkah | Perintah | Keluaran |
|---|---|---|
| 1 sampai 2. Validasi dan deskriptif | `python analisis_awal/eda_dan_pembersihan.py` lalu `python analisis_awal/deskriptif_tk2.py` | Ringkasan di terminal, grafik di `analisis_awal/`, `ringkasan_deskriptif.md` |
| 3 sampai 4. BERTopic dan evaluasi (RQ1) | `python analisis_awal/topik_mbg.py --topic-csv data/data_bersih_topik.csv --embedding-cache` | `data/topik/` (termasuk `dokumen_bertopik.csv`), ringkasan di `output_BERTopic/` |
| 5. Karakteristik pembicaraan (RQ2) | Jalankan `notebooks/05_content_analysis.ipynb` (memanggil `analysis/rq2_content.py`). Tes aturan: `python analysis/test_rq2_content.py` | Tabel dan grafik di notebook; file yang memuat teks atau bio disimpan di `outputs/rq2/` dan di-gitignore |
| 6. Analisis temporal (RQ3) | `python analisis_awal/temporal_mbg.py --posts data/posts_preprocessed.jsonl --dokumen data/dokumen_bertopik.csv` | `output_temporal/` |

Langkah 6 membaca label topik dari `output_BERTopic/ringkasan_topik_mbg.csv`, sedangkan langkah 5 memakai berkas topik dan label yang dijelaskan di `analysis/rq2_content.py`. Jika label atau kode relevansi berubah setelah validasi, jalankan ulang kedua langkah itu. Detail parameter BERTopic ada di `draf_metodologi_dan_hasil.md`, dan detail aturan RQ3 di `output_temporal/README.md`.

## Parameter penting

- BERTopic: `paraphrase-multilingual-MiniLM-L12-v2`, UMAP 5 dimensi, 15 tetangga, kosinus, seed 42; HDBSCAN `min_cluster_size=80`, `min_samples=10`; c-TF-IDF unigram dan bigram.
- RQ2: keterlibatan = suka + repost + balasan + kutipan, dibandingkan per batch dengan Kruskal-Wallis pada log1p; peran penulis berbasis aturan (teks dahulu, lalu bio di memori); profil siaran (>= 80% asli dan >= 40% akun media/jurnalis), percakapan (>= 35% balasan), selain itu campuran.
- RQ3: satuan bulan UTC; intensitas = proporsi; minggu lonjakan >= 20 unggahan dan >= 3 kali proporsi dasar; jendela pembanding 4 minggu.
