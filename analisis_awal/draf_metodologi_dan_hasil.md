# Persiapan dan Validasi Data

Unggahan X tentang Makan Bergizi Gratis (MBG) dikumpulkan dalam dua batch. Batch `month_wide` mencari tujuh kata kunci pada 22 bulan kueri (Januari 2025–Oktober 2026, UTC) dengan batas 300 hasil per jendela kata kunci–bulan. Batch `slot_sample` mengambil sampel melalui slot enam jam pada jendela yang mencapai batas tersebut. Validasi dihitung dari data mentah `raw_data_MBG.jsonl`, sedangkan seluruh statistik deskriptif dihitung dari dataset hasil preprocessing `posts_preprocessed.jsonl` melalui notebook `deskriptif_tk2.py`. Preprocessing tidak membuang baris: kedua berkas memuat 35.714 unggahan dengan ID yang sama.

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

## Pola lanjutan

**Gambar 3. Unggahan per minggu** (`unggahan_mingguan.png`) dan **Gambar 4. Heatmap hari dan jam** (`heatmap_hari_jam.png`). Median mingguan 343 unggahan (terendah 66, tertinggi 1.493). Januari–Oktober 2026 memuat 20.591 unggahan, naik 66,9% dari 12.339 pada periode yang sama tahun 2025; pada batch bulanan saja kenaikannya 50,0%. Jam tersibuk jatuh pada Senin pukul 12.00 WIB (511 unggahan). Hari terpadat, 25 Oktober 2026, memuat 703 unggahan (17,6 kali median harian) dengan hanya 28,7% unggahan asli, sehingga lonjakan itu didorong oleh balasan dan kutipan.

**Gambar 5. Kata kunci sumber menurut bulan** (`heatmap_kata_kunci_bulan.png`). "mbg" (8.655), "makan bergizi gratis" (6.908), dan "sppg" (6.511) adalah kata kunci terbanyak. Kata kunci berbeda dalam jenis pembicaranya: "badan gizi nasional" dan "satuan pelayanan pemenuhan gizi" dikuasai akun berpengikut besar (median 319.709 dan 98.889) dengan sedikit balasan (12,9% dan 6,6%), sedangkan "embege" dan "sppg" didominasi balasan (54,8% dan 42,4%) dari akun kecil (median pengikut 860 dan 3.438). Volume dua kata kunci pertama naik tajam sejak September 2025.

**Gambar 6. Kata terkait isu menurut bulan** (`isu_per_bulan.png`). Frasa terbanyak adalah *program makan*, *program mbg*, *kepala bgn*, *presiden prabowo*, dan *dapur mbg*. Antara 2025 dan 2026, kata *korupsi* naik dari 1,4% ke 4,8% dokumen, *kopdes* dari 0,1% ke 3,1%, dan *sudaryono* dari 0,03% ke 2,8%, sedangkan *keracunan* turun dari 11,0% ke 9,1%. Hitungan kata terkait isu pada 35.155 dokumen unik menempatkan porsi/menu (20,3%), sekolah/siswa (19,9%), dapur/mitra (12,6%), anggaran/dana (12,4%), dan keracunan (11,2%) di atas gaji/relawan (4,1%), korupsi (4,0%), harga/inflasi (3,5%), keterlambatan/distribusi (3,0%), dan kualitas makanan (2,8%). Kata "keracunan" memuncak pada September 2025 (38,5% dokumen) dan Mei 2025 (21,5%). Angka ini hanya hitungan kata untuk eksplorasi, bukan klasifikasi kategori kendala, yang ditetapkan lewat BERTopic.

**Ciri unggahan.** Tautan ada pada 65,4% unggahan asli tetapi 12,0% balasan, sedangkan sebutan akun ada pada 89,5% balasan. Hashtag lebih sering muncul pada batch bulanan (21,0%) daripada batch slot (7,9%). Seluruh tautan berbentuk `t.co`, sehingga domain tujuan tidak dapat dianalisis.

**Distribusi engagement.** Sebaran likes: 8,4% nol, 38,2% 1–10, 26,2% 11–100, 16,8% 101–1.000, 8,2% 1.001–10.000, dan 2,3% di atas 10.000. Satu persen unggahan teratas memegang 39,0% seluruh likes dan 10% teratas 91,3%. Hubungan pengikut dan likes lemah (Spearman 0,08): median likes tertinggi ada pada akun berpengikut 10–100 ribu (83), sedangkan akun di atas satu juta pengikut hanya 5. Unggahan dengan likes terbanyak (115.929) berasal dari akun berpengikut 5.324, sehingga popularitas unggahan tidak ditentukan ukuran akun.

**Profil akun.** Sebanyak 74 akun (0,6%) dengan lebih dari 50 unggahan menyumbang 30,0% seluruh unggahan, sementara 77,6% akun hanya aktif satu bulan. Dari sepuluh akun paling aktif, tujuh berpengikut jutaan, enam aktif di seluruh 22 bulan, dan tujuh hampir seluruhnya mengunggah konten asli (kemungkinan akun media atau institusi). Ada lima akun dengan lebih dari 50 unggahan dan median pengikut di bawah 500 (683 unggahan); salah satunya memiliki 254 unggahan, 14 pengikut, dan 97,6% balasan. Ini indikasi awal akun otomatis dan perlu diperiksa manual. Sebanyak 3.123 akun hanya muncul di batch slot.

## Keterbatasan

- Batas 300 hasil membuat jumlah unggahan per bulan mencerminkan cakupan pengambilan, bukan intensitas percakapan.
- Batch bulanan condong ke unggahan populer, sehingga engagement tidak dibandingkan lintas batch.
- Setiap unggahan hanya tercatat pada satu kata kunci sumber, sehingga unggahan yang memuat beberapa kata kunci tidak dapat dihitung ganda.
- Unggahan yang dihapus sebelum pengumpulan tidak terjaring, dan pengguna X tidak mewakili seluruh masyarakat.

# Langkah 3 — Pemodelan topik MBG (RQ1)

Pemodelan memakai `data_bersih_topik.csv` hasil pembersihan Yuka, berisi 35.155 dokumen unik. Unit pemodelannya adalah satu dokumen per `topic_document_id`. Kolom `text_embed` mempertahankan urutan dan konteks kalimat untuk embedding multibahasa MiniLM. Sebutan akun dan tautan disamarkan pada teks yang masuk ke model dan tabel tinjauan. Kolom seperti likes, batch, dan tanggal tersedia untuk analisis berikutnya.

UMAP memetakan embedding ke lima dimensi dengan 15 tetangga, jarak kosinus, dan seed 42. HDBSCAN membentuk kelompok berdasarkan kepadatan. Ukuran minimum 80 dokumen (sekitar 0,23% korpus) dipakai sebagai titik awal untuk mencari pola berulang yang cukup besar untuk ditinjau. Nilai `min_samples=10` mengatur syarat kepadatan secara terpisah dari ukuran minimum klaster. Jumlah topik mengikuti hasil pengelompokan dan ID −1 menandai outlier. c-TF-IDF menyusun istilah representatif berupa unigram dan bigram dengan stopword dari pembersihan awal. Negasi seperti *tidak*, *belum*, dan *bukan* dipertahankan.

RQ1 dijawab dengan membaca kata representatif, unggahan terpilih model, dan sampel acak dari tiap topik. Setiap topik diberi label dan alasan relevansi. Kode relevansi `kendala` dipakai jika tema utamanya terkait hambatan pelaksanaan MBG. Kode `konteks_umum` dipakai untuk tema seperti sosialisasi atau dukungan umum. Kode `campuran` menandai klaster yang perlu ditinjau lagi. Hitungan dokumen unik dipakai untuk prevalensi topik. Jika hanya CSV dokumen unik tersedia, kolom `dup_group_size` menyediakan hitungan unggahan yang diwakili oleh tiap kelompok.

# Langkah 4 — Evaluasi dan validasi BERTopic

Koherensi dihitung dengan NPMI per topik dari ko-kemunculan pasangan istilah representatif di dalam dokumen korpus. Pasangan yang tidak pernah muncul bersama diberi nilai −1. Rata-rata model memberi bobot yang sama pada setiap topik. NPMI mengukur keterkaitan istilah. Kesesuaian isi unggahan dan relevansi terhadap kendala MBG diperiksa lewat pembacaan sampel.

Dua anggota kelompok membaca secara independen hingga 25 dokumen acak per topik dari sampel yang sama. Isi kolom `sesuai` dengan 1 jika tema utama unggahan sesuai dengan label, 0 jika tidak sesuai, atau kosong jika penilaian belum dilakukan. Gunakan kolom catatan untuk mendokumentasikan alasan. Ringkasan mencatat jumlah pasangan lengkap, persentase kesepakatan, proporsi dokumen yang dinilai sesuai oleh keduanya, dan Cohen’s kappa keseluruhan bila dapat dihitung. Setelah penilaian independen disimpan, bahas perbedaan pada `perbedaan_penilai.csv`. Ukuran kesesuaian sampel ini mengevaluasi interpretasi klaster.

Outlier diperiksa lewat jumlah dan proporsi dokumen, perbandingan menurut batch dan jenis unggahan, serta pembacaan hingga 25 unggahan. Topik yang jarang, pesan singkat yang bergantung pada konteks, dan unggahan di luar fokus merupakan contoh yang perlu dibedakan saat membaca sampel.

## Menjalankan analisis

Jalankan perintah berikut dari root repo.

```bash
python -m pip install -r analisis_awal/requirements_topik.txt
python analisis_awal/topik_mbg.py \
  --topic-csv "$HOME/Downloads/data_bersih_topik.csv" --embedding-cache
python analisis_awal/topik_mbg.py --ringkas-validasi
```

Jalankan perintah terakhir setelah kedua lembar penilaian diisi. Gunakan `--device mps` jika ingin memakai GPU Apple yang mendukung MPS. Keluaran ada di `data/topik/`. Buka `ringkasan_topik.csv` dan `prevalensi_topik.png` untuk distribusi topik, `evaluasi_model.json` untuk metrik, `unggahan_representatif.csv` dan `label_topik.csv` untuk penamaan, serta `profil_outlier.csv` dan `sampel_outlier.csv` untuk audit. `dokumen_bertopik.csv` memuat ID topik beserta metadata setiap dokumen unik. Untuk mengembalikan ID topik ke baris unggahan individual, sertakan CSV dari pembersihan yang sama dengan `--all-csv`. Gunakan `--output-dir` berbeda untuk eksperimen dengan parameter pengelompokan baru.

## Hasil pemodelan dan evaluasi awal

BERTopic menghasilkan 54 klaster yang mencakup 19.674 dari 35.155 dokumen unik (56,0%). Setelah membaca kata representatif, contoh yang dipilih model, dan sampel awal, 13 klaster ditandai sementara sebagai kendala implementasi. Ketigabelas klaster itu mencakup 7.156 dokumen unik (20,4% korpus). Sebanyak 29 klaster memiliki tema campuran, 10 memuat konteks umum, dan dua berada di luar topik. Kedua klaster di luar topik muncul dari penggunaan singkatan *bgn* untuk *bangun tidur*.

| ID | Topik kendala dengan dokumen terbanyak | Dokumen unik | % korpus | NPMI |
|---|---|---:|---:|---:|
| 0 | Keamanan pangan dan dugaan keracunan | 2.784 | 7,92% | 0,277 |
| 1 | Anggaran pendidikan dan beban sekolah | 1.627 | 4,63% | 0,270 |
| 8 | Dugaan korupsi dan penyidikan tata kelola | 566 | 1,61% | 0,599 |
| 9 | Alokasi dan penyerapan anggaran | 548 | 1,56% | 0,267 |
| 13 | Sertifikasi higiene dan penutupan dapur | 433 | 1,23% | 0,297 |

Jumlah dokumen di atas mengukur seberapa sering tema muncul dalam korpus yang terkumpul. Tema pangan mencakup beberapa pembahasan yang dapat dibedakan dari konteks unggahan, seperti laporan dugaan keracunan (topik 0), sertifikasi dapur (13), mutu menu (38), dan pertanggungjawaban setelah insiden (45). Temuan yang mengacu pada insiden atau dugaan mencerminkan isi unggahan di X.

NPMI rata-rata adalah 0,235 dengan rentang −0,396 hingga 0,656. Sebagai contoh, topik 8 memiliki NPMI 0,599 dan tiga sampel awalnya mengacu pada dugaan korupsi MBG. Topik 48 memiliki NPMI mendekati nol dan hanya satu dari tiga sampelnya secara langsung mengaitkan korupsi dengan MBG. Skor per topik disajikan bersama istilah dan label agar pembaca dapat meninjau kualitas interpretasinya.

Pemeriksaan asisten terhadap tiga dokumen tambahan dari masing-masing 14 kandidat awal menemukan 32 dari 42 dokumen sesuai dengan label awal. Kandidat 36, yang awalnya diberi label kekerasan, memiliki nol kecocokan dari tiga sampel tambahan dan ditandai sebagai campuran dengan label *Insiden viral dan perilaku pelaksana*. Kandidat 24 dan 48 masing-masing memiliki satu kecocokan dari tiga dan perlu diprioritaskan saat validasi independen. Penilaian dari dua anggota kelompok serta Cohen’s kappa masih menunggu pengisian lembar validasi. Angka 32 dari 42 merangkum pemeriksaan awal atas kandidat kendala.

Sebanyak 15.481 dokumen unik (44,0%) termasuk outlier. Proporsinya 49,1% pada balasan, 46,8% pada kutipan, dan 40,6% pada unggahan asli. Dari 25 outlier yang ditinjau asisten, 14 disandikan memuat indikasi kendala, tujuh berupa sindiran atau kurang konteks, dan empat berisi konteks umum. Beberapa contoh kendala membahas penyaluran ketika libur sekolah, keluhan kualitas menu, dan koordinasi mitra. Tingginya proporsi outlier dan adanya tema relevan dalam sampel menunjukkan bahwa peta klaster mencakup sebagian pembicaraan tentang kendala. Hitungan sampel bersifat eksploratif.

Tabel berlabel dan catatan per topik tersedia di `data/topik/label_topik.csv`. Keputusan untuk 42 dokumen yang diperiksa tersimpan di `data/topik/cek_awal_asisten.csv`. Pengodean 25 outlier tersimpan di `data/topik/audit_sampel_outlier.csv`.
