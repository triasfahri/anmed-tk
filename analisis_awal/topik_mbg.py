"""TK-3 langkah 3 dan 4: pemodelan topik MBG dan evaluasi RQ1.

Jalankan dari root repo: python analisis_awal/topik_mbg.py --help
Keluaran lokal berada di data/topik dan mencakup teks unggahan.
"""
import argparse
import json
import math
import re
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL = 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'
KEY = 'topic_document_id'
SEED = 42
MENTION = re.compile(r'(?<!\w)@\w+')


def anonim(teks):
    from eda_dan_pembersihan import URL_RE

    return URL_RE.sub('[tautan]', MENTION.sub('@pengguna', teks))


def evaluasi_npmi(teks, kata_per_topik, analyzer):
    """NPMI berbasis ko-kemunculan per dokumen. Pasangan yang tak muncul mendapat -1."""
    from sklearn.feature_extraction.text import CountVectorizer

    kosakata = sorted({kata for istilah in kata_per_topik.values() for kata in istilah})
    if not kosakata:
        return {}
    v = CountVectorizer(analyzer=analyzer, vocabulary=kosakata, binary=True)
    matriks = v.fit_transform(teks)
    bersama = (matriks.T @ matriks).tocsr()
    n = len(teks)
    hasil = {}
    for topik, kata in kata_per_topik.items():
        skor = []
        for kiri, kanan in combinations(kata, 2):
            i, j = v.vocabulary_[kiri], v.vocabulary_[kanan]
            p = bersama[i, j] / n
            if p == 0:
                skor.append(-1.0)
            elif p == 1:
                skor.append(0.0)
            else:
                produk = (bersama[i, i] / n) * (bersama[j, j] / n)
                skor.append(math.log(p / produk) / -math.log(p))
        hasil[topik] = sum(skor) / len(skor) if skor else None
    return hasil


def ringkas_validasi(out):
    """Hitung penilaian independen dan pisahkan baris yang perlu didiskusikan."""
    import pandas as pd
    from sklearn.metrics import cohen_kappa_score

    kunci = ['topic_id', KEY]
    penilai = []
    for nomor in (1, 2):
        path = out / f'validasi_penilai_{nomor}.csv'
        tabel = pd.read_csv(path, usecols=kunci + ['sesuai'], dtype={KEY: 'string', 'sesuai': 'string'})
        nilai = tabel.sesuai.fillna('').astype(str).str.strip()
        if not nilai.isin(['', '0', '1']).all() or tabel.duplicated(kunci).any():
            raise SystemExit(f'{path}: gunakan hanya 1, 0, atau kosong dan pertahankan kunci unik.')
        penilai.append(tabel[kunci].assign(**{f'penilai_{nomor}': nilai}))
    pasangan = penilai[0].merge(penilai[1], on=kunci, how='outer', indicator=True)
    if not pasangan['_merge'].eq('both').all():
        raise SystemExit('Kedua penilai harus menilai dokumen dan topik yang sama.')
    lengkap = pasangan.loc[pasangan.penilai_1.ne('') & pasangan.penilai_2.ne('')].copy()
    if lengkap.empty:
        raise SystemExit('Belum ada unggahan yang dinilai oleh kedua penilai.')
    lengkap['sepakat'] = lengkap.penilai_1.eq(lengkap.penilai_2)
    lengkap['keduanya_sesuai'] = lengkap.penilai_1.eq('1') & lengkap.penilai_2.eq('1')
    ringkasan = lengkap.groupby('topic_id').agg(
        pasangan_lengkap=('sepakat', 'size'),
        persen_sepakat=('sepakat', lambda nilai: 100 * nilai.mean()),
        persen_keduanya_sesuai=('keduanya_sesuai', lambda nilai: 100 * nilai.mean()),
    ).reindex(pasangan.topic_id.unique())
    ringkasan['sampel'] = pasangan.groupby('topic_id').size()
    ringkasan['pasangan_lengkap'] = ringkasan.pasangan_lengkap.fillna(0).astype(int)
    ringkasan.to_csv(out / 'hasil_validasi_manual.csv', index_label='topic_id')
    lengkap.loc[~lengkap.sepakat, kunci + ['penilai_1', 'penilai_2']].to_csv(
        out / 'perbedaan_penilai.csv', index=False)
    kelas = set(lengkap.penilai_1) | set(lengkap.penilai_2)
    kappa = float(cohen_kappa_score(lengkap.penilai_1, lengkap.penilai_2)) if len(kelas) > 1 else None
    metrik = {'pasangan_lengkap': len(lengkap), 'sampel': len(pasangan), 'cohen_kappa': kappa}
    (out / 'kesepakatan_penilai.json').write_text(json.dumps(metrik, indent=2) + '\n')
    print(json.dumps(metrik))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, default=ROOT / 'data/bersih')
    parser.add_argument('--topic-csv', type=Path, help='CSV dokumen unik dari langkah 1.')
    parser.add_argument('--all-csv', type=Path, help='CSV semua unggahan dari proses bersih yang sama (opsional).')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'data/topik')
    parser.add_argument('--model', default=MODEL)
    parser.add_argument('--model-dir', type=Path, help='Salinan lokal yang sesuai dengan --model.')
    parser.add_argument('--min-cluster-size', type=int, default=80)
    parser.add_argument('--min-samples', type=int, default=10)
    parser.add_argument('--embedding-cache', action='store_true',
                        help='Simpan embedding lokal agar dapat dipakai saat menguji parameter.')
    parser.add_argument('--ringkas-validasi', action='store_true')
    parser.add_argument('--device', default='cpu', choices=['cpu', 'mps'])
    args = parser.parse_args()
    if args.ringkas_validasi:
        ringkas_validasi(args.output_dir)
        return
    if args.min_cluster_size < 2 or args.min_samples < 1:
        parser.error('min-cluster-size minimal 2 dan min-samples minimal 1.')
    unik_path = args.topic_csv or args.input_dir / 'data_bersih_topik.csv'
    semua_path = args.all_csv or (args.input_dir / 'data_bersih_semua.csv' if args.topic_csv is None else None)
    for path in (unik_path, semua_path):
        if path is not None and not path.is_file():
            parser.error(f'{path} belum ada. Periksa lokasi CSV hasil langkah 1.')

    import hashlib
    from importlib.metadata import version

    import numpy as np
    import pandas as pd
    from bertopic import BERTopic
    from hdbscan import HDBSCAN
    from sentence_transformers import SentenceTransformer
    from sklearn.feature_extraction.text import CountVectorizer
    from umap import UMAP

    from eda_dan_pembersihan import STOPWORD, bersih_normal

    unik = pd.read_csv(unik_path, dtype='string', keep_default_na=False)
    semua = None
    if semua_path is not None:
        semua = pd.read_csv(semua_path, dtype={'id': 'string', 'parent_id': 'string', KEY: 'string'})
    if len(unik) < max(16, args.min_cluster_size, args.min_samples + 1):
        parser.error('Dokumen unik terlalu sedikit untuk parameter yang dipilih.')
    if unik[KEY].duplicated().any() or unik[KEY].str.strip().eq('').any():
        parser.error('Kunci dokumen pada data_bersih_topik.csv harus unik dan terisi.')
    if semua is not None and set(semua[KEY].dropna()) != set(unik[KEY]):
        parser.error('Kedua CSV harus berasal dari hasil pembersihan yang sama.')
    docs = unik['text_embed'].map(anonim).tolist()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    fingerprint = hashlib.sha256(json.dumps([args.model, unik[KEY].tolist(), docs], ensure_ascii=False).encode()).hexdigest()
    konfigurasi = {
        'data_model_sha256': fingerprint, 'seed': SEED,
        'min_cluster_size': args.min_cluster_size, 'min_samples': args.min_samples,
        'bertopic': version('bertopic'), 'umap': version('umap-learn'),
        'hdbscan': version('hdbscan'), 'sentence_transformers': version('sentence-transformers'),
    }
    config_path = out / 'konfigurasi_run.json'
    if config_path.exists() and json.loads(config_path.read_text()) != konfigurasi:
        parser.error('Data atau konfigurasi berubah. Pakai --output-dir baru agar penilaian tidak tercampur.')
    cache = out / f'embedding_{fingerprint}.npz'
    if args.embedding_cache and cache.is_file():
        with np.load(cache) as arsip:
            embeddings = arsip['embeddings']
    else:
        model_lokal = str(args.model_dir.resolve()) if args.model_dir else args.model
        encoder = SentenceTransformer(model_lokal, device=args.device)
        embeddings = encoder.encode(docs, batch_size=64, show_progress_bar=True,
                                    normalize_embeddings=True)
        if args.embedding_cache:
            np.savez_compressed(cache, embeddings=embeddings)

    # Langkah 3. Embedding memakai kalimat lengkap. Stopword hanya untuk istilah topik.
    vectorizer = CountVectorizer(
        preprocessor=bersih_normal, stop_words=sorted(STOPWORD | {'tautan', 'pengguna'}),
        ngram_range=(1, 2),
    )
    model = BERTopic(
        umap_model=UMAP(n_neighbors=15, n_components=5, min_dist=0.0,
                        metric='cosine', random_state=SEED, n_jobs=1),
        hdbscan_model=HDBSCAN(min_cluster_size=args.min_cluster_size, min_samples=args.min_samples,
                              metric='euclidean', cluster_selection_method='eom',
                              prediction_data=True),
        vectorizer_model=vectorizer,
        top_n_words=10,
        verbose=True,
    )
    assignments, strengths = model.fit_transform(docs, embeddings)
    unik['topic_id'] = pd.array(assignments, dtype='Int64')
    unik['kekuatan_cluster'] = strengths
    penempatan = unik[[KEY, 'topic_id', 'kekuatan_cluster']]
    unik.to_csv(out / 'dokumen_bertopik.csv', index=False)
    bobot = pd.to_numeric(unik['dup_group_size'], errors='raise') if 'dup_group_size' in unik else None
    counts = unik.assign(bobot=bobot).groupby('topic_id').bobot.sum() if bobot is not None else {}
    total_unggahan = int(bobot.sum()) if bobot is not None else None
    if semua is not None:
        semua = semua.merge(penempatan, on=KEY, how='left', validate='many_to_one')
        semua['status_topik'] = np.select(
            [semua.topic_id.isna(), semua.topic_id.eq(-1).fillna(False).to_numpy(dtype=bool)],
            ['tidak_dimodelkan', 'outlier'], default='terkelompok',
        )
        semua.to_csv(out / 'unggahan_bertopik.csv', index=False)
        counts = semua.topic_id.value_counts()
        total_unggahan = len(semua)

    # Langkah 4. Koherensi dalam korpus, tinjauan topik, dan audit outlier.
    info = model.get_topic_info().set_index('Topic')
    kata = {int(t): [w for w, _ in model.get_topic(t) if w] for t in info.index}
    npmi = evaluasi_npmi(docs, {t: w for t, w in kata.items() if t != -1},
                        vectorizer.build_analyzer())
    ringkasan = pd.DataFrame([
        {'topic_id': t, 'dokumen_unik': row['Count'], 'unggahan': counts.get(t),
         'persen_dokumen_unik': 100 * row['Count'] / len(unik),
         'persen_unggahan_tercakup': 100 * counts.get(t, 0) / total_unggahan if total_unggahan else None,
         'kata_representatif': ', '.join(kata[t]), 'npmi': npmi.get(t)}
        for t, row in info.iterrows()
    ])
    ringkasan.to_csv(out / 'ringkasan_topik.csv', index=False)
    representatif = [
        {'topic_id': t, 'teks': teks}
        for t in kata if t != -1 for teks in (model.get_representative_docs(t) or [])
    ]
    pd.DataFrame(representatif, columns=['topic_id', 'teks']).to_csv(
        out / 'unggahan_representatif.csv', index=False)
    config_path.write_text(json.dumps(konfigurasi, indent=2) + '\n')
    label_path = out / 'label_topik.csv'
    if not label_path.exists():
        ringkasan.loc[ringkasan.topic_id.ne(-1), ['topic_id', 'kata_representatif']].assign(
            label='', relevansi_kendala='', alasan='').to_csv(label_path, index=False)

    rng = np.random.default_rng(SEED)
    sampel = []
    for topik, grup in unik.groupby('topic_id'):
        for i in rng.choice(grup.index, size=min(len(grup), 25), replace=False):
            sampel.append({'topic_id': topik, KEY: unik.at[i, KEY], 'teks': docs[i]})
    review = pd.DataFrame(sampel)
    review.loc[review.topic_id.eq(-1)].assign(kategori_dan_catatan='').to_csv(
        out / 'sampel_outlier.csv', index=False)
    kelompok = [k for k in ('pull_batch', 'type') if k in unik]
    if kelompok:
        pd.concat([
            unik.groupby(k, dropna=False)['topic_id'].agg(
                dokumen_unik='size', outlier=lambda topik: topik.eq(-1).sum(),
            ).reset_index(names='nilai').assign(dimensi=k)
            for k in kelompok
        ], ignore_index=True).assign(
            persen_outlier=lambda tabel: 100 * tabel.outlier / tabel.dokumen_unik,
        ).to_csv(out / 'profil_outlier.csv', index=False)
    for penilai in (1, 2):
        path = out / f'validasi_penilai_{penilai}.csv'
        if not path.exists():
            review.loc[review.topic_id.ne(-1)].assign(sesuai='', catatan='').to_csv(path, index=False)

    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    terbesar = ringkasan.loc[ringkasan.topic_id.ne(-1)].nlargest(15, 'dokumen_unik')
    if not terbesar.empty:
        grafik = terbesar.iloc[::-1]
        fig, ax = plt.subplots(figsize=(8, max(3, len(grafik) * 0.4)))
        ax.barh(grafik.topic_id.map(lambda t: f'Topik {t}'), grafik.dokumen_unik)
        ax.set(xlabel='Jumlah dokumen unik', title='Topik terbesar dalam diskusi MBG di X')
        fig.tight_layout()
        fig.savefig(out / 'prevalensi_topik.png', dpi=160)
        plt.close(fig)

    hasil_npmi = [skor for skor in npmi.values() if skor is not None]
    metadata = {
        'model': args.model, 'device': args.device, 'seed': SEED, 'min_cluster_size': args.min_cluster_size,
        'min_samples': args.min_samples, 'n_neighbors': 15, 'umap_components': 5,
        'sumber_dokumen_unik': str(unik_path), 'dokumen_unik': len(unik),
        'unggahan_tercakup': total_unggahan,
        'sumber_hitungan_unggahan': str(semua_path) if semua_path else 'dup_group_size',
        'jumlah_topik': len(kata) - int(-1 in kata),
        'outlier_dokumen_unik': int(unik.topic_id.eq(-1).sum()),
        'persen_outlier_dokumen_unik': float(100 * unik.topic_id.eq(-1).mean()),
        'status_unggahan': semua.status_topik.value_counts().to_dict() if semua is not None else None,
        'npmi_rata_rata_topik': float(np.mean(hasil_npmi)) if hasil_npmi else None,
        'versi': {p: version(p) for p in ('bertopic', 'sentence-transformers', 'umap-learn', 'hdbscan')},
    }
    (out / 'evaluasi_model.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(json.dumps(metadata, indent=2))


if __name__ == '__main__':
    main()
