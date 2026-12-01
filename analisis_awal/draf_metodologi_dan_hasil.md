# Persiapan dan Validasi Data

Unggahan X tentang Makan Bergizi Gratis (MBG) dikumpulkan dalam dua batch. Batch `month_wide` mencari tujuh kata kunci pada 22 bulan kueri (Januari 2025–Oktober 2026, UTC) dengan batas 300 hasil per jendela kata kunci–bulan. Batch `slot_sample` mengambil sampel melalui slot enam jam pada jendela yang mencapai batas tersebut. Seluruh angka di bagian ini dihitung dari berkas data mentah `raw_data_MBG.jsonl` dan hasil preprocessing `posts_preprocessed.jsonl` melalui notebook `deskriptif_tk2.ipynb`.

Pada tingkat unggahan, ID disimpan sebagai string. ID ganda berarti satu pengenal tercatat lebih dari sekali. Teks identik berarti unggahan dengan ID berbeda yang isinya sama setelah URL dibuang, huruf dikecilkan, dan spasi dirapikan. Unggahan berteks identik tetap dipakai untuk analisis waktu dan engagement karena masing-masing memiliki waktu dan metrik sendiri. Untuk BERTopic, setiap kelompok teks identik diwakili satu unggahan.

## Status validasi

| Pemeriksaan | Jumlah temuan | Keputusan penanganan |
|---|---:|---|
| Baris log koleksi (kata kunci × bulan) | 154 | Dipakai untuk menilai cakupan kueri. |
| Jendela log yang mencapai batas 300 | 98 (63,6%) | Dipertimbangkan saat menafsirkan perbedaan cakupan. |
| Baris unggahan | 35.714 | Seluruhnya dipertahankan. |
| ID unik | 35.714 | Tidak ada ID ganda. |
| ID kosong | 0 | Tidak ada tindakan. |
| Teks kosong | 0 | Tidak ada tindakan. |
| Timestamp kosong atau tidak valid | 0 | Tidak ada tindakan. |
| Bahasa selain Indonesia | 0 | Tidak ada tindakan. |
| Tanggal publikasi paling awal | 1 Januari 2025 (01.16 UTC) | Dihitung dari seluruh unggahan. |
| Tanggal publikasi paling akhir | 28 Oktober 2026 (10.59 UTC) | Dihitung dari seluruh unggahan. |
| Unggahan berteks identik | 940 dalam 381 kelompok | Digabung untuk BERTopic. |
| Unggahan berlebih yang digabung | 559 (1,57%) | Menyisakan 35.155 dokumen unik. |
| Batch tidak diketahui | 0 | Seluruh unggahan berlabel `month_wide` atau `slot_sample`. |
| Engagement kosong | 0 | Metrik terisi pada seluruh unggahan. |
| Engagement bernilai nol | likes 8,4%, balasan 33,3%, repost 37,5%, kutipan 62,4% | Nol dipertahankan dalam median dan kuartil. |

Kolektor menyimpan nol ketika API tidak mengirim kunci metrik, sehingga nol yang tersimpan tidak selalu dapat dibedakan dari nol sungguhan. Nol tetap dihitung dalam median dan kuartil, dan interpretasi metrik dengan banyak nol (terutama kutipan dan repost) dilakukan dengan hati-hati.

## Serah terima BERTopic

- `topic_document_id` pada `posts_preprocessed.jsonl` menghubungkan setiap unggahan dengan dokumen model. Terdapat 35.155 dokumen unik.
- Gunakan `text_embed` untuk embedding dan `text_topic` untuk c-TF-IDF, dalam urutan dokumen yang sama.
- Petakan label topik ke seluruh unggahan dengan left join pada `topic_document_id` dan `validate='many_to_one'`. Nilai `-1` adalah label pencilan BERTopic.

# Hasil Analisis Deskriptif

## Karakteristik dataset

Dataset berisi 35.714 unggahan dari 11.952 akun. Batch `month_wide` memberi 28.081 unggahan (78,6%) dan batch `slot_sample` 7.633 unggahan (21,4%). Dari 37.182 hasil pencarian yang tercatat pada log batch bulanan, 28.081 bertahan setelah retweet, unggahan non-Indonesia, dan ID ganda antarkata kunci dibuang (9.101 dibuang). Jenis unggahan terdiri atas 20.201 unggahan asli (56,6%), 11.288 balasan (31,6%), dan 4.225 kutipan (11,8%). Komposisinya berbeda antarbatch: batch bulanan didominasi unggahan asli (61,9%), sedangkan batch slot didominasi balasan (48,2%).

**Tabel 1. Unggahan menurut batch dan jenis.**

| Batch | Unggahan | Persen | Asli | Balasan | Kutipan |
|---|---:|---:|---:|---:|---:|
| `month_wide` | 28.081 | 78,6% | 17.370 | 7.606 | 3.105 |
| `slot_sample` | 7.633 | 21,4% | 2.831 | 3.682 | 1.120 |
| Total | 35.714 | 100% | 20.201 | 11.288 | 4.225 |

Perbedaan komposisi ini wajar karena slot enam jam menjaring unggahan pada jam tertentu tanpa memprioritaskan popularitas, sehingga lebih banyak percakapan berupa balasan.

## Pola temporal

**Gambar 1. Unggahan menurut bulan publikasi dan batch** (`unggahan_per_bulan_batch.png`). Seluruh 22 bulan memiliki unggahan. Volume bulanan berkisar dari 853 unggahan (Juli 2025) hingga 2.368 (Juni 2026), dan secara umum lebih tinggi pada 2026 (1.689–2.368 per bulan) daripada 2025 (853–1.761). Kenaikan ini tidak otomatis berarti percakapan meningkat, karena batas 300 hasil per jendela dan perbedaan jumlah slot memengaruhi cakupan. Sebanyak 85,5% unggahan berasal dari jendela yang mencapai batas (81,5% pada batch bulanan dan 100% pada batch slot).

**Gambar 2. Pola unggahan menurut bulan, hari, dan jam** (`pola_waktu.png`). Aktivitas tertinggi terjadi pada hari Senin (7.231 unggahan) dan terendah pada Sabtu (3.630). Jam tersibuk adalah 10.00–12.00 WIB dan paling sepi 01.00–03.00 WIB. Hari terpadat adalah 25 Oktober 2026 (703 unggahan), hampir dua kali hari terpadat berikutnya (324 unggahan).

## Karakteristik konten

Panjang teks median 216 karakter, dan 31,7% unggahan lebih panjang dari 280 karakter. Sebanyak 43,0% unggahan memuat tautan, 34,1% memuat sebutan akun, 18,2% memuat hashtag, dan 10,3% memakai kata "embege". Hashtag terbanyak adalah `#mbg` (1.787), `#makanbergizigratis` (1.357), `#bgn` (823), dan `#sppg` (569). Di luar kata kunci pencarian, kata yang paling sering muncul pada dokumen unik adalah *tidak*, *program*, *dapur*, *kepala*, *sekolah*, *keracunan*, *makanan*, dan *prabowo*. Kata "keracunan" muncul 5.035 kali, menunjukkan bahwa isu keamanan pangan menonjol dalam percakapan.

## Duplikat

Tidak ada ID ganda. Terdapat 940 unggahan berteks identik dalam 381 kelompok (median dua unggahan per kelompok, terbesar 16). Sebanyak 826 di antaranya berada pada batch bulanan dan 787 berjenis unggahan asli. Kelompok terbesar berisi pernyataan resmi atau berita yang diunggah ulang oleh banyak akun. Penggabungan 559 unggahan berlebih (1,57%) menghasilkan 35.155 dokumen unik.

## Pola engagement

**Tabel 2. Distribusi engagement per batch** (median dengan kuartil pertama dan ketiga).

| Metrik | `month_wide` | `slot_sample` |
|---|---:|---:|
| Likes | 19 (3–197) | 5 (2–27) |
| Balasan | 2 (0–14) | 1 (0–2) |
| Repost | 3 (0–37) | 0 (0–3) |
| Kutipan | 0 (0–3) | 0 (0–0) |

Engagement sangat miring ke kanan: rata-rata likes 874,7 sedangkan median 13, dan nilai tertinggi mencapai 115.929 likes. Batch bulanan memiliki engagement lebih tinggi karena jendela yang mencapai batas condong ke unggahan populer, sehingga perbandingan engagement dilakukan per batch. Menurut jenis, kutipan memiliki median likes tertinggi (32), diikuti unggahan asli (13) dan balasan (11).

## Konsentrasi akun

Terdapat 11.952 akun unik, 72,9% di antaranya hanya mengunggah satu kali. Sepuluh akun teratas menyumbang 12,5% unggahan, 100 akun teratas 33,2%, dan 500 akun teratas 52,1%. Pada batch bulanan, 66 dari 8.829 akun menyumbang 33,1% unggahan. Terdapat 61 akun berpengikut lebih dari satu juta yang menghasilkan 4.799 unggahan, sehingga suara akun media dan institusi berpotensi mendominasi. Analisis lanjutan sebaiknya membandingkan hasil dengan dan tanpa akun-akun tersebut.

## Keterbatasan

- Batas 300 hasil membuat jumlah unggahan per bulan mencerminkan cakupan pengambilan, bukan intensitas percakapan.
- Batch bulanan condong ke unggahan populer, sehingga engagement tidak dibandingkan lintas batch.
- Kata kunci sumber hanya tercatat untuk batch slot; pada batch bulanan, kata kunci hanya dapat ditelusuri dari kolom `query`.
- Unggahan yang dihapus sebelum pengumpulan tidak terjaring, dan pengguna X tidak mewakili seluruh masyarakat.
