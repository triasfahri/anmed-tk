# Ringkasan Deskriptif Data MBG di X

Sumber: validasi dari `raw_data_MBG.jsonl` (data mentah), statistik deskriptif dari `posts_preprocessed.jsonl` (hasil preprocessing, 35.714 baris, ID sama dengan data mentah), dihitung lewat `deskriptif_tk2.ipynb`. Angka laporan TK2 hanya dipakai sebagai pembanding di bagian 6.

## 1. Jumlah unggahan dan kualitas data

| Pemeriksaan | Hasil |
|---|---:|
| Baris / ID unik | 35.714 / 35.714 |
| ID kosong, ID ganda, teks kosong, timestamp tidak valid, bahasa non-Indonesia | 0 |
| Akun unik | 11.952 |
| Kolom kosong | `parent_id` 20.359 (unggahan asli bukan balasan), `bio` 3.666, kolom batch slot/bulanan sesuai batch masing-masing |

## 2. Tanggal

- Unggahan paling awal **1 Januari 2025 01:16 UTC**, paling akhir **28 Oktober 2026 10:59 UTC** (665 hari, 22 bulan, tidak ada bulan kosong).
- Bulan terpadat Juni 2026 (2.368 unggahan), tersepi Juli 2025 (853). Volume 2026 (1.689–2.368 per bulan) lebih tinggi daripada 2025 (853–1.761).
- Hari dan jam (WIB): Senin paling ramai (7.231), akhir pekan paling sepi (Sabtu 3.630). Puncak jam 10.00–12.00, terendah 01.00–03.00.
- Hari terpadat 25 Oktober 2026 (703 unggahan), hampir dua kali hari terpadat berikutnya (324).

## 3. Duplikat

- ID ganda: **0**.
- Teks identik (setelah URL dibuang, huruf dikecilkan, spasi dirapikan): 940 unggahan dalam 381 kelompok. Ukuran kelompok median 2, terbesar 16. Sebanyak 559 unggahan berlebih digabung sehingga tersisa **35.155 dokumen unik** (1,57%).
- Sebagian besar (826 dari 940) ada di batch bulanan, dan 787 berjenis unggahan asli. Teks yang paling banyak diulang berupa siaran resmi atau berita (misalnya pernyataan Presiden dan Polri) yang di-posting banyak akun.

## 4. Pembagian batch

| Batch | Unggahan | Persen | Asli | Balasan | Kutipan |
|---|---:|---:|---:|---:|---:|
| `month_wide` | 28.081 | 78,6% | 61,9% | 27,1% | 11,1% |
| `slot_sample` | 7.633 | 21,4% | 37,1% | 48,2% | 14,7% |

- Batch slot memakai 262 slot berdurasi 6 jam. Batch bulanan memberi 28.081 unggahan dari 37.182 hasil di log (9.101 dibuang: retweet, non-Indonesia, ID ganda antarkata kunci).
- Log koleksi: 7 kata kunci × 22 bulan = 154 jendela, 98 (63,6%) mencapai batas 300. "mbg", "makan bergizi gratis", dan "bgn" mencapai batas di semua 22 bulan.
- **85,5%** unggahan (30.525) berasal dari jendela yang mencapai batas: 81,5% pada batch bulanan dan 100% pada batch slot (slot hanya diambil dari jendela terpotong).
- Kata kunci sumber (semua unggahan): `mbg` 8.655, `makan bergizi gratis` 6.908, `sppg` 6.511, `bgn` 4.564, `embege` 3.984, `badan gizi nasional` 3.597, `satuan pelayanan pemenuhan gizi` 1.495. Batch slot tidak memuat kata kunci terakhir.

## 5. Konten dan engagement

- Panjang teks median 216 karakter; 31,7% lebih dari 280 karakter. Memuat tautan 43,0%, hashtag 18,2%, sebutan akun 34,1%, kata "embege" 10,3%.
- Hashtag teratas: `#mbg` (1.787), `#makanbergizigratis` (1.357), `#bgn` (823), `#sppg` (569).
- Kata dominan (di luar kata kunci): *tidak, program, dapur, kepala, sekolah, keracunan, makanan, prabowo*. "Keracunan" muncul 5.035 kali, tanda isu keamanan pangan menonjol.
- Engagement sangat miring: rata-rata likes 874,7 tetapi median 13. Median likes batch bulanan **19** vs batch slot **5**, dan 57,8% vs 79,3% unggahan tanpa kutipan. Batch bulanan memang condong ke unggahan populer, jadi engagement harus dibandingkan per batch.
- Akun: 72,9% akun hanya mengunggah sekali. 10 akun teratas menyumbang 12,5% unggahan, 100 akun teratas 33,2%. Ada 61 akun berpengikut di atas 1 juta dengan 4.799 unggahan.

## 5a. Pola lanjutan

**Temporal.** Januari–Oktober 2026 memuat 20.591 unggahan, naik 66,9% dari 12.339 pada periode yang sama 2025; pada batch bulanan saja kenaikannya 50,0% (10.292 → 15.435). Median per minggu 343 unggahan (terendah 66, tertinggi 1.493). Sel tersibuk adalah Senin 12.00 WIB (511 unggahan). Lima hari terpadat: 25 Oktober 2026 (703, 17,6 kali median harian dan hanya 28,7% unggahan asli), 22 Juni 2026 (324), 27 Juli 2026 (308), 27 April 2026 (298), dan 24 Oktober 2026 (287). Penyebab lonjakan belum dapat dipastikan dari data ini.

**Kata kunci sumber.** "mbg" memiliki median likes 200, jauh di atas kata kunci lain (3–15). "badan gizi nasional" dan "satuan pelayanan pemenuhan gizi" didominasi akun berpengikut besar (median 319.709 dan 98.889) dengan sedikit balasan (12,9% dan 6,6%), sedangkan "embege" dan "sppg" didominasi balasan (54,8% dan 42,4%) dari akun berpengikut kecil (median 860 dan 3.438). Kedua kelompok ini mencerminkan dua ragam percakapan: siaran institusi dan obrolan warga. Volume "badan gizi nasional" dan "satuan pelayanan pemenuhan gizi" naik tajam sejak September 2025.

**Konten.** Frasa terbanyak: *program makan* (5.821), *program mbg* (2.988), *kepala bgn* (1.910), *presiden prabowo* (1.556), *dapur mbg* (1.391), *dadan hindayana* (1.149), *penerima manfaat* (1.147), *keracunan mbg* (1.115), *kasus keracunan* (864), *tata kelola* (768). Antara 2025 dan 2026, kata *korupsi* naik dari 1,4% ke 4,8% dokumen, *kopdes* dari 0,1% ke 3,1%, dan *sudaryono* dari 0,03% ke 2,8%, sedangkan *keracunan* turun dari 11,0% ke 9,1%. Hitungan kata terkait isu (bukan klasifikasi): porsi/menu 20,3% dokumen, sekolah/siswa 19,9%, dapur/mitra 12,6%, anggaran/dana 12,4%, keracunan 11,2%, gaji/relawan 4,1%, korupsi 4,0%, harga/inflasi 3,5%, keterlambatan/distribusi 3,0%, kualitas makanan 2,8%. Kata "keracunan" melonjak pada September 2025 (38,5% dokumen) dan Mei 2025 (21,5%).

**Ciri unggahan.** Tautan ada pada 65,4% unggahan asli tetapi 12,0% balasan; sebutan akun ada pada 89,5% balasan; hashtag 21,0% pada batch bulanan vs 7,9% pada batch slot. Seluruh tautan berupa `t.co`, sehingga domain tujuan tidak terlihat.

**Engagement.** Sebaran likes: 8,4% nol, 38,2% 1–10, 26,2% 11–100, 16,8% 101–1.000, 8,2% 1.001–10.000, 2,3% di atas 10.000. Satu persen unggahan teratas memegang 39,0% seluruh likes dan 10% teratas 91,3%. Korelasi Spearman pengikut–likes lemah (0,08). Median likes tertinggi ada pada akun berpengikut 10–100 ribu (83), sedangkan akun di atas satu juta pengikut hanya 5 (96,8% unggahan asli, umumnya akun media atau institusi). Unggahan dengan likes terbanyak (115.929) berasal dari akun berpengikut 5.324.

**Akun.** 74 akun (0,6%) dengan lebih dari 50 unggahan menyumbang 30,0% seluruh unggahan, sementara 77,6% akun hanya aktif satu bulan. Dari sepuluh akun paling aktif, tujuh berpengikut jutaan, enam aktif di seluruh 22 bulan, dan tujuh hampir seluruhnya mengunggah konten asli. Ada 5 akun dengan lebih dari 50 unggahan dan median pengikut di bawah 500 (683 unggahan), termasuk satu akun dengan 254 unggahan, 14 pengikut, dan 97,6% balasan; ini indikasi awal akun otomatis dan perlu diperiksa manual. Sebanyak 3.123 akun hanya muncul pada batch slot, jadi batch slot menjangkau akun yang tidak tertangkap batch bulanan.

## 6. Pembanding dengan laporan TK2

Terkonfirmasi: total 35.714; batch 28.081 dan 7.633; 35.155 dokumen unik; 559 duplikat; median likes 19 vs 5; 8.829 akun di batch bulanan; 66 akun teratas = 33,1%; "embege" 10,5% di batch bulanan; 85,5% dari jendela kena batas.

Perlu diperbaiki di TK2:
1. Tanggal akhir: abstrak menulis 25 Oktober 2026, data menunjukkan **28 Oktober 2026**.
2. Kalimat "batch bulanan berisi 35.714 unggahan" salah; yang benar 28.081 (35.714 adalah total).
3. "559 duplikat" adalah unggahan berlebih; unggahan berteks berulang berjumlah 940 dalam 381 kelompok.
4. Kriteria inklusi menyebut duplikat dikeluarkan, sedangkan data menunjukkan semua 35.714 dipertahankan dan hanya digabung untuk BERTopic.

## 7. Paragraf deskriptif (siap tempel)

Dataset berisi 35.714 unggahan dari 11.952 akun, semuanya berbahasa Indonesia dengan ID unik, teks, dan waktu publikasi valid. Unggahan terbit antara 1 Januari 2025 dan 28 Oktober 2026 (UTC) dan terdapat pada seluruh 22 bulan, dengan volume lebih tinggi pada 2026 daripada 2025 dan puncak pada Juni 2026. Data terbagi dalam dua batch: batch bulanan 28.081 unggahan (78,6%) dan batch slot enam jam 7.633 unggahan (21,4%). Batch bulanan didominasi unggahan asli (61,9%), sedangkan batch slot didominasi balasan (48,2%). Sebanyak 85,5% unggahan berasal dari jendela kata kunci–bulan yang mencapai batas 300 hasil, sehingga jumlah unggahan per bulan tidak dapat dibaca sebagai intensitas percakapan. Tidak ada ID ganda, tetapi 940 unggahan memiliki teks identik dengan unggahan lain; setelah 559 unggahan berlebih digabung tersisa 35.155 dokumen unik. Engagement sangat miring ke kanan (median 13 suka, rata-rata 874,7) dan lebih tinggi pada batch bulanan (median 19) daripada batch slot (median 5). Aktivitas terkonsentrasi pada sejumlah akun: 100 akun teratas menyumbang 33,2% unggahan.
