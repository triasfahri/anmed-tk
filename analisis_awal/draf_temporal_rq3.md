# Langkah 6: Analisis temporal (RQ3)

Draf untuk paper TK3. Semua angka berasal dari `output_temporal/` hasil `analisis_awal/temporal_mbg.py`. Label topik mengikuti `output_BERTopic/ringkasan_topik_mbg.csv` (Langkah 3). Jika label atau kode relevansi berubah setelah validasi dua penilai, jalankan ulang skrip lalu perbarui angka di bawah.

## Untuk bagian Dataset dan Metodologi Penelitian

### Analisis temporal

Analisis temporal menggunakan seluruh 35.714 unggahan. Label topik hasil BERTopic dipetakan ke setiap unggahan melalui `topic_document_id`, sehingga unggahan berteks identik tetap dihitung pada waktu publikasinya sendiri. Seluruh unggahan berhasil dipetakan ke satu topik. Kategori kendala mengikuti 13 topik yang diberi kode `kendala` pada tahap pemodelan topik, dengan total 7.219 unggahan (20,2%). Waktu publikasi dikelompokkan per bulan UTC agar sejalan dengan jendela pengumpulan data, sehingga terbentuk 22 periode dari Januari 2025 hingga Oktober 2026. Periode Oktober 2026 hanya mencakup unggahan hingga 28 Oktober.

Batas 300 hasil pada setiap jendela kata kunci dan bulan membuat jumlah unggahan bulanan lebih mencerminkan cakupan pengambilan data daripada besarnya percakapan. Oleh karena itu, intensitas pembicaraan diukur secara relatif sebagai proporsi unggahan suatu topik terhadap seluruh unggahan pada periode yang sama. Jumlah absolut tetap dilaporkan dalam lampiran. Perubahan kategori diamati melalui proporsi setiap topik kendala per bulan dan topik yang paling banyak muncul di antara unggahan kendala pada setiap bulan.

Lonjakan dideteksi pada tingkat mingguan. Suatu minggu dianggap sebagai lonjakan bagi sebuah topik apabila memuat sedikitnya 20 unggahan topik tersebut dan proporsinya minimal tiga kali proporsi topik itu sepanjang periode. Minggu lonjakan yang berurutan digabung menjadi satu episode, lalu proporsi pada minggu puncak dibandingkan dengan rata-rata empat minggu sebelum dan empat minggu sesudah episode. Peristiwa yang dibicarakan pada setiap episode dikenali dengan membaca lima unggahan asli dengan jumlah suka tertinggi pada minggu puncak, bukan dari tanggal kejadian yang ditetapkan sebelumnya. Setiap topik kemudian dikelompokkan sebagai terpusat jika sedikitnya 40% unggahannya berada pada satu bulan, berulang jika memiliki lonjakan pada sedikitnya dua bulan berbeda, persisten jika memuat sedikitnya lima unggahan pada 18 dari 22 bulan, atau tersebar rendah jika tidak memenuhi ketiga kriteria tersebut.

Perubahan antartahun diuji dengan uji dua proporsi antara Januari hingga Oktober 2025 dan periode yang sama pada 2026, dengan koreksi Holm untuk 13 topik. Asosiasi antara topik kendala dan bulan diuji dengan uji *chi-square*, sedangkan besarnya diukur dengan Cramér's V karena jumlah data yang besar membuat nilai p hampir selalu kecil. Uji sensitivitas menghitung ulang proporsi kendala bulanan dengan tiga varian, yaitu batch `month_wide` saja, dokumen unik saja, dan penyebut tanpa *outlier*. Kemiripan setiap varian dengan deret utama diukur dengan korelasi Spearman. Analisis dijalankan dengan Python menggunakan pandas, SciPy, dan matplotlib.

## Untuk bagian Hasil Penelitian

### Perubahan kategori dan intensitas kendala (RQ3)

Proporsi unggahan kendala berfluktuasi antara 6,7% pada Maret 2025 dan 39,1% pada September 2025 (Gambar A). Puncak kedua terjadi pada September 2026 dengan proporsi 32,7%. Jika periode Januari hingga Oktober dibandingkan, proporsi kendala hanya naik dari 19,2% pada 2025 menjadi 20,8% pada 2026. Pola ini menunjukkan bahwa intensitas relatif pembicaraan kendala tidak meningkat secara bertahap, tetapi naik tajam pada bulan tertentu lalu kembali turun.

Komposisi topik kendala juga berbeda antarbulan (χ² = 7.795,6; df = 252; p < 0,001; Cramér's V = 0,30). Gambar B menunjukkan bahwa topik 0 (Keamanan pangan dan dugaan keracunan) menjadi topik kendala yang paling banyak muncul pada 13 dari 22 bulan. Proporsi tertingginya terjadi pada September 2025 (27,5%), September 2026 (20,4%), dan Mei 2025 (16,6%). Topik 1 (Anggaran pendidikan dan beban sekolah) paling banyak muncul pada enam bulan, hadir pada seluruh 22 bulan, dan mencapai puncak pada Januari 2026 (12,2%). Tiga bulan lainnya didominasi oleh topik yang hanya menonjol pada satu periode, yaitu penolakan pelajar di Papua (Februari 2025), keselamatan kendaraan distribusi di sekolah (Desember 2025), serta dugaan korupsi dan penyidikan tata kelola (Juni 2026).

Perbandingan 2025 dan 2026 menunjukkan pergeseran fokus pembicaraan. Proporsi topik 0 turun dari 9,8% menjadi 7,2%, dan topik 9 (Alokasi dan penyerapan anggaran) turun dari 2,1% menjadi 1,3%. Sebaliknya, topik 1 naik dari 3,0% menjadi 5,5%, topik 8 (Dugaan korupsi dan penyidikan tata kelola) naik dari 0,3% menjadi 2,6%, dan topik 30 (Pengadaan motor listrik BGN) naik dari 0,01% menjadi 0,8%. Kelima perubahan tersebut signifikan secara statistik setelah koreksi Holm (p < 0,001).

Tabel A merangkum pola sebaran waktu setiap topik kendala. Empat topik berpola berulang (0, 1, 8, dan 13), satu topik persisten (9), tiga topik terpusat (24, 30, dan 41), dan lima topik tersebar rendah. Pada topik terpusat, sebagian besar unggahan jatuh pada satu bulan, yaitu 79,8% untuk topik 24 pada Desember 2025, 52,6% untuk topik 30 pada April 2026, dan 51,2% untuk topik 41 pada Februari 2025.

Analisis mingguan menemukan 15 episode lonjakan pada delapan topik. Gambar C membandingkan proporsi mingguan sebelum dan sesudah enam episode terbesar. Pada topik terpusat, proporsi naik dari hampir nol ke puncak lalu turun dalam satu hingga dua minggu. Topik 24 naik dari rata-rata 0,1% pada empat minggu sebelumnya menjadi 28,5% pada minggu puncak, lalu turun menjadi 1,5% pada empat minggu sesudahnya. Unggahan pada minggu tersebut melaporkan kendaraan distribusi MBG yang menabrak siswa di sebuah sekolah dasar di Jakarta Utara. Pola serupa terlihat pada topik 30 (0,1% menjadi 19,1%, lalu 1,2%), dengan unggahan yang membahas pengadaan motor listrik untuk SPPG, dan pada topik 41 (0,8% menjadi 12,4%, lalu 2,5%), dengan unggahan yang melaporkan aksi pelajar menolak MBG di sejumlah kota di Papua.

Topik berulang menurun lebih lambat. Pada episode September 2025, proporsi topik 0 naik dari rata-rata 6,1% menjadi 31,3%, lalu masih berada pada 12,0% dalam empat minggu sesudahnya dan 7,3% pada minggu kelima hingga kedelapan. Unggahan pada minggu puncak melaporkan keracunan siswa di beberapa daerah, termasuk penetapan status kejadian luar biasa di sebuah kabupaten di Jawa Barat. Satu minggu setelah puncak tersebut, topik 13 (Sertifikasi higiene dan penutupan dapur) juga mengalami lonjakan dengan unggahan yang membahas penghentian operasional SPPG. Episode topik 8 pada Juni 2026 berlangsung lima minggu dan memuat 216 unggahan. Proporsinya naik dari 2,7% menjadi 15,9%, lalu bertahan pada 5,3% dalam empat minggu sesudahnya. Unggahan pada episode ini melaporkan penetapan tersangka dalam penyidikan tata kelola program.

Uji sensitivitas menunjukkan bahwa pola bulanan tidak bergantung pada pilihan data. Korelasi Spearman antara deret utama dan varian batch `month_wide` saja adalah 0,986, varian dokumen unik 0,997, dan varian tanpa *outlier* 0,989. Seluruh varian menempatkan puncak proporsi kendala pada September 2025 (Gambar D, lampiran). Bulan puncak 11 dari 13 topik juga sama antara data utama dan batch `month_wide` saja. Dua topik yang berbeda (38 dan 48) memiliki kurang dari 140 unggahan.

### Gambar dan tabel

**Gambar A.** Komposisi unggahan per bulan menurut kode relevansi topik (`gambar1_komposisi_relevansi_bulanan.png`). Proporsi kendala memuncak pada September 2025 dan September 2026, sedangkan proporsi *outlier* berada di antara 37,7% dan 53,4%.

**Gambar B.** Proporsi unggahan setiap topik kendala terhadap seluruh unggahan per bulan (`gambar2_heatmap_topik_kendala_bulanan.png`). Angka ditampilkan untuk sel dengan proporsi sedikitnya 2%. Topik 0 dan 1 muncul hampir setiap bulan, sedangkan topik 24, 30, dan 41 hanya menonjol pada satu bulan.

**Gambar C.** Proporsi mingguan enam episode lonjakan terbesar dari empat minggu sebelum hingga delapan minggu sesudah minggu puncak (`gambar4_sebelum_sesudah_lonjakan.png`). Garis putus-putus menandai proporsi topik sepanjang periode. Topik terpusat cepat kembali ke tingkat dasar, sedangkan topik 0 dan 8 tetap di atas tingkat dasar selama beberapa minggu.

**Gambar D (lampiran).** Proporsi kendala bulanan pada data utama dan tiga varian sensitivitas (`gambar5_sensitivitas_proporsi_kendala.png`). Grafik garis lima topik kendala terbesar (`gambar3_garis_lima_topik_kendala.png`) dapat dipakai sebagai pengganti Gambar B bila ruang terbatas.

**Tabel A.** Pola sebaran waktu topik kendala (dari `pola_sebaran_topik_kendala.csv`).

| ID | Topik | Unggahan | Bulan aktif | % di bulan puncak | Episode lonjakan | Pola |
|---:|---|---:|---:|---:|---:|---|
| 0 | Keamanan pangan dan dugaan keracunan | 2.810 | 21 | 17,2 | 3 | Berulang |
| 1 | Anggaran pendidikan dan beban sekolah | 1.632 | 22 | 12,6 | 2 | Berulang |
| 8 | Dugaan korupsi dan penyidikan tata kelola | 577 | 16 | 33,8 | 3 | Berulang |
| 9 | Alokasi dan penyerapan anggaran | 557 | 21 | 8,3 | 1 | Persisten |
| 13 | Sertifikasi higiene dan penutupan dapur | 440 | 17 | 14,5 | 3 | Berulang |
| 24 | Keselamatan kendaraan distribusi di sekolah | 223 | 5 | 79,8 | 1 | Terpusat |
| 28 | Pengawasan publik dan evaluasi MBG | 175 | 15 | 10,3 | 0 | Tersebar rendah |
| 30 | Pengadaan motor listrik BGN | 171 | 5 | 52,6 | 1 | Terpusat |
| 31 | Persaingan alokasi anggaran layanan publik | 166 | 15 | 7,8 | 0 | Tersebar rendah |
| 38 | Mutu menu dan makanan yang dilaporkan tidak layak | 138 | 10 | 15,2 | 0 | Tersebar rendah |
| 41 | Penolakan pelajar di Papua | 125 | 6 | 51,2 | 1 | Terpusat |
| 45 | Permintaan maaf dan respons atas insiden pangan | 108 | 7 | 19,4 | 0 | Tersebar rendah |
| 48 | Kritik korupsi dan integritas pelaksanaan | 97 | 9 | 13,4 | 0 | Tersebar rendah |

Bulan aktif adalah bulan dengan sedikitnya lima unggahan topik tersebut. Persentase di bulan puncak dihitung dari jumlah unggahan topik.

## Bahan untuk Diskusi (Langkah 7, dibahas bersama)

Poin di bawah ini adalah bahan, bukan teks final.

1. **Jawaban RQ3.** Intensitas relatif pembicaraan kendala bersifat episodik. Proporsinya naik tajam pada bulan tertentu dan tidak menunjukkan kenaikan bertahap antara 2025 dan 2026. Fokus kendala bergeser dari keamanan pangan pada 2025 ke anggaran pendidikan, tata kelola, dan dugaan korupsi pada 2026, tetapi topik keamanan pangan tetap muncul kembali pada September 2026.
2. **Dua jenis kendala menurut pola waktu.** Topik terpusat (24, 30, 41) terkait satu peristiwa dan cepat hilang dari percakapan. Topik berulang dan persisten (0, 1, 9) tetap dibicarakan di luar periode lonjakan, sehingga lebih mungkin mencerminkan masalah yang dirasakan terus-menerus. Pembedaan ini dapat membantu pihak terkait membedakan respons terhadap insiden dan perbaikan struktural.
3. **Urutan antartopik.** Lonjakan topik 13 (penutupan dapur) terjadi satu minggu setelah puncak topik 0 pada September 2025. Urutan ini konsisten dengan pembicaraan yang beralih dari laporan insiden ke tindak lanjut, tetapi data hanya menunjukkan urutan waktu dan tidak membuktikan hubungan sebab akibat.
4. **Perbandingan dengan literatur.** Hubungkan dengan [1] yang juga menelusuri perkembangan diskusi dari waktu ke waktu, serta [7] dan [8] yang memakai X untuk mendeteksi masalah layanan publik. Perlu dicek isi rujukan sebelum menulis klaim perbandingan yang spesifik.
5. **Penjelasan alternatif.** Lonjakan dapat dipengaruhi oleh pemberitaan media dan akun berpengikut besar, bukan hanya pengalaman masyarakat. Lonjakan juga dapat dipengaruhi oleh cara pengambilan data, karena jendela yang mencapai batas 300 cenderung memuat unggahan dari bagian akhir bulan (rata-rata posisi 0,60 dibanding 0,47 pada jendela yang tidak mencapai batas). Hal ini terutama memengaruhi analisis mingguan.
6. **Keterbatasan.** Kategori kendala bergantung pada label topik yang validasi dua penilainya masih berjalan. Sebanyak 44% dokumen berada pada *outlier* dan sebagian membahas kendala, sehingga proporsi kendala kemungkinan lebih rendah dari keadaan sebenarnya. Proporsi juga bergantung pada penyebut yang memuat unggahan campuran dan di luar topik. Periode Oktober 2026 hanya sampai 28 Oktober.
