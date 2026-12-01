"""EDA dan pembersihan data MBG di X (TK-3, bagian 3.1: persiapan dan validasi data).

Alur: data mentah -> EDA awal -> pembersihan bertahap (dengan hitungan baris tiap tahap)
      -> EDA sesudah pembersihan -> simpan CSV.

Jalankan dari mana saja:
    python analisis_awal/eda_dan_pembersihan.py

Masukan : raw_data_MBG.jsonl (cari di preprocessing/ lalu ~/Downloads; atau set MBG_DATA)
          preprocessing/collection_log.csv (untuk penanda jendela kena batas)
Keluaran: data/bersih/   (folder data/ sudah di-.gitignore, jadi tidak ikut ke GitHub)
          data_bersih_semua.csv      semua unggahan valid (untuk RQ2 dan RQ3)
          data_bersih_topik.csv      satu dokumen per kelompok teks identik (untuk RQ1 / BERTopic)
          ringkasan_pembersihan.csv  jumlah baris sebelum dan sesudah tiap tahap

Hanya butuh pandas. Bio dan skor juri (bio, judge_score, on_topic) tidak ikut ke keluaran.
"""
import hashlib
import html
import json
import os
import re
import unicodedata
from pathlib import Path

import pandas as pd

pd.set_option('display.width', 200)
pd.set_option('display.max_columns', 40)

ROOT = Path(__file__).resolve().parent.parent
LOG = ROOT / 'preprocessing' / 'collection_log.csv'
OUT = ROOT / 'data' / 'bersih'


def cari(*kandidat):
    return next((Path(k) for k in kandidat if k and Path(k).is_file()), None)


RAW = cari(os.environ.get('MBG_DATA', ''), ROOT / 'preprocessing' / 'raw_data_MBG.jsonl',
           Path.home() / 'Downloads' / 'raw_data_MBG.jsonl')

f = lambda x: f'{x:,.0f}'.replace(',', '.')          # 35714 -> 35.714


def judul(teks):
    print('\n' + '=' * 72 + f'\n{teks}\n' + '=' * 72)


# --------------------------------------------------------------------------------------
# Aturan pembersihan teks
# --------------------------------------------------------------------------------------
URL_RE = re.compile(r'(?:https?://|www\.)\S+', re.I)
KONTROL_RE = re.compile(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]')
SPASI_RE = re.compile(r'\s+')
MENTION_AWAL_RE = re.compile(r'^(?:\s*@\w+)+\s*')        # deretan sebutan di awal balasan
ULANG_RE = re.compile(r'([a-z])\1{2,}')                   # telattt -> telat, massa tetap massa
STOPWORD = set('''yang dan di ke dari ini itu untuk dengan pada juga ada atau karena jadi saja sudah akan
dalam bisa lebih oleh kita kami mereka saya aku kamu anda ya sih kok nya deh dong lah kan aja pun
adalah agar bahwa sebagai serta para si sang dgn yg dg utk sdh udah udh lg lagi tp tapi krn jd'''.split())


def bersih_dasar(t):
    """Teks acuan: HTML entity dibuka, Unicode NFKC, karakter kontrol dibuang, spasi dirapikan."""
    t = unicodedata.normalize('NFKC', html.unescape(t))
    return SPASI_RE.sub(' ', KONTROL_RE.sub(' ', t)).strip()


def bersih_embed(t):
    """Untuk embedding: tanpa tautan dan tanpa deretan sebutan di awal balasan."""
    t = URL_RE.sub(' ', t)
    t = MENTION_AWAL_RE.sub('', t.strip())
    return SPASI_RE.sub(' ', t).strip()


def bersih_normal(t):
    """Huruf kecil, tanpa sebutan dan tanda baca, hashtag jadi kata, huruf berulang dirapikan."""
    t = t.lower().replace('@pengguna', ' ').replace('#', ' ')
    t = re.sub(r'[^a-z0-9\s]', ' ', t)
    return SPASI_RE.sub(' ', ULANG_RE.sub(r'\1', t)).strip()


def bersih_topik(t):
    """Untuk menghitung kata: teks normal tanpa stopword dan token satu huruf."""
    return ' '.join(w for w in t.split() if w not in STOPWORD and len(w) > 1)


def kunci_duplikat(t):
    """Teks dianggap identik bila sama setelah tautan dibuang, huruf dikecilkan, spasi dirapikan."""
    k = SPASI_RE.sub(' ', URL_RE.sub('', t)).strip().lower()
    return 'txt_' + hashlib.sha256((k or t.lower()).encode('utf-8')).hexdigest()[:16]


# --------------------------------------------------------------------------------------
# EDA
# --------------------------------------------------------------------------------------
METRIK = ['likes', 'replies', 'retweets', 'quotes', 'followers']


def eda(df, nama, kolom_teks='text'):
    judul(f'EDA {nama}')
    print(f'Bentuk: {f(len(df))} baris x {df.shape[1]} kolom')

    tipe = df.dtypes.astype(str).rename('tipe').to_frame()
    kosong = df.replace('', pd.NA).isna().sum()
    tipe['kosong'] = kosong
    tipe['persen_kosong'] = (kosong / len(df) * 100).round(1)
    tipe['nilai_unik'] = df.nunique(dropna=True)
    print('\nStruktur, tipe data, dan data kosong:')
    print(tipe.to_string())

    ada = [m for m in METRIK if m in df]
    if ada:
        num = df[ada].apply(pd.to_numeric, errors='coerce')
        ringkas = num.describe(percentiles=[.5, .99]).T[['count', 'min', '50%', 'mean', '99%', 'max']].round(1)
        ringkas['nol_persen'] = (num.eq(0).mean() * 100).round(1)
        ringkas['negatif'] = num.lt(0).sum()
        print('\nStatistik numerik (engagement sangat miring: rata-rata jauh di atas median):')
        print(ringkas.to_string())

    for k in ['type', 'pull_batch', 'lang']:
        if k in df:
            print(f'\nSebaran {k}:')
            print(df[k].value_counts(dropna=False).to_string())

    if 'created_at' in df:
        w = pd.to_datetime(df['created_at'], format='mixed', utc=True, errors='coerce')
        print(f'\nTanggal: {w.min()} sampai {w.max()} | tidak valid: {int(w.isna().sum())}')

    if kolom_teks in df:
        p = df[kolom_teks].fillna('').astype(str).str.len()
        print(f'\nPanjang {kolom_teks} (karakter): min {p.min()} | median {int(p.median())} | '
              f'rata-rata {p.mean():.0f} | p99 {int(p.quantile(.99))} | maks {p.max()}')


# --------------------------------------------------------------------------------------
# Proses utama
# --------------------------------------------------------------------------------------
def main():
    if RAW is None:
        raise SystemExit('raw_data_MBG.jsonl tidak ditemukan. Taruh di preprocessing/ atau set MBG_DATA.')

    judul('1. Muat data mentah')
    print('Sumber:', RAW)
    # split("\n"), bukan splitlines(): karakter U+2028 di dalam teks akan memotong baris.
    df = pd.DataFrame([json.loads(x) for x in RAW.read_text(encoding='utf-8').split('\n') if x.strip()])
    eda(df, 'data mentah')

    langkah = [('Data mentah', len(df), 0, 'Semua baris di file')]

    def catat(nama, sebelum, sesudah, alasan):
        langkah.append((nama, sebelum, sebelum - sesudah, alasan))
        print(f'  {nama:<42} dibuang {f(sebelum - sesudah):>6} -> sisa {f(sesudah)}')

    judul('2. Pembersihan bertahap')

    # a. Hapus kolom yang tidak dipakai atau sensitif
    df = df.drop(columns=['bio', 'judge_score', 'on_topic'], errors='ignore')
    print('  Kolom bio, judge_score, on_topic dibuang (privasi dan tidak dipakai analisis).')

    # b. Seragamkan tipe data
    df['id'] = df['id'].astype('string').str.strip()
    if 'parent_id' in df:
        df['parent_id'] = df['parent_id'].astype('string')
    df['text'] = df['text'].fillna('').astype(str)
    df['created_at'] = pd.to_datetime(df['created_at'], format='mixed', utc=True, errors='coerce')
    for k in METRIK:
        df[k] = pd.to_numeric(df[k], errors='coerce')
    print('  Tipe data diseragamkan: id string, waktu UTC, metrik numerik.')

    # c. Buang baris tidak valid, satu alasan per tahap
    n = len(df); df = df[df['id'].fillna('').ne('')]
    catat('ID kosong', n, len(df), 'Unggahan tanpa pengenal tidak dapat dilacak')
    n = len(df); df = df[df['text'].str.strip().ne('')]
    catat('Teks kosong', n, len(df), 'Tidak ada isi untuk dianalisis')
    n = len(df); df = df[df['created_at'].notna()]
    catat('Timestamp kosong atau tidak valid', n, len(df), 'Tidak dapat ditempatkan pada waktu')
    df = df.sort_values('created_at', kind='stable').reset_index(drop=True)
    n = len(df); df = df[~df['id'].duplicated(keep='first')]
    catat('ID ganda (simpan yang paling awal)', n, len(df), 'Unggahan yang sama tercatat dua kali')
    n = len(df); df = df[df['lang'].eq('in')] if 'lang' in df else df
    catat('Bahasa selain Indonesia', n, len(df), 'Di luar cakupan penelitian')
    n = len(df); df = df[~df['likes'].lt(0) & ~df['replies'].lt(0) & ~df['retweets'].lt(0) & ~df['quotes'].lt(0)]
    catat('Metrik engagement negatif', n, len(df), 'Nilai mustahil')

    # d. Teks: empat versi dengan tujuan berbeda
    df['text_dasar'] = df['text'].map(bersih_dasar)
    df['text_embed'] = df['text_dasar'].map(bersih_embed)
    df['text_normalized'] = df['text_embed'].map(bersih_normal)
    df['text_topic'] = df['text_normalized'].map(bersih_topik)
    print('  Teks dibersihkan menjadi text_embed, text_normalized, dan text_topic.')

    # e. Duplikat teks: ditandai, TIDAK dibuang (unggahan ulang tetap aktivitas nyata)
    df['duplicate_text_group'] = df['text_dasar'].map(kunci_duplikat)
    df['dup_group_size'] = df.groupby('duplicate_text_group')['id'].transform('size')
    df['is_duplicate_text'] = df.duplicated('duplicate_text_group', keep='first')
    print(f'  Teks identik ditandai: {f(int(df.is_duplicate_text.sum()))} unggahan berlebih '
          f'({f(int((df.dup_group_size > 1).sum()))} unggahan dalam {f(df.loc[df.dup_group_size > 1, "duplicate_text_group"].nunique())} kelompok). Tidak dibuang.')

    # f. Metadata batch, kata kunci sumber, dan jendela kena batas
    df['pull_batch'] = df['pull_batch'].fillna('month_wide') if 'pull_batch' in df else 'month_wide'
    q = df['query'].astype('string') if 'query' in df else pd.Series(pd.NA, index=df.index, dtype='string')
    if 'source_keyword' not in df:
        df['source_keyword'] = pd.NA
    if 'source_month' not in df:
        df['source_month'] = pd.NA
    df['source_keyword'] = df['source_keyword'].astype('string').fillna(q.str.split(' since:', n=1).str[0].str.strip().str.strip('"'))
    df['source_month'] = df['source_month'].astype('string').fillna(q.str.extract(r'\bsince:(\d{4}-\d{2})-\d{2}', expand=False))
    if LOG.is_file():
        lg = pd.read_csv(LOG, dtype='string')
        kena = lg.set_index(['keyword', 'month'])['capped'].str.lower().eq('true').rename('window_capped')
        df = df.join(kena, on=['source_keyword', 'source_month'])
    else:
        df['window_capped'] = pd.NA
        print('  Peringatan: collection_log.csv tidak ditemukan, window_capped kosong.')

    # g. Fitur turunan untuk analisis
    wib = df['created_at'].dt.tz_convert('Asia/Jakarta')
    df['bulan_utc'] = df['created_at'].dt.tz_convert(None).dt.to_period('M').astype(str)
    df['hari_wib'] = wib.dt.dayofweek
    df['jam_wib'] = wib.dt.hour
    df['char_count'] = df['text_dasar'].str.len()
    df['token_count'] = df['text_normalized'].str.split().str.len()
    df['has_url'] = df['text'].str.contains(URL_RE)
    df['has_mention'] = df['text'].str.contains('@pengguna', regex=False)
    df['has_hashtag'] = df['text'].str.contains(r'#\w+', regex=True)
    df['uses_embege'] = df['text'].str.contains(r'(?<![A-Za-z0-9_])embege(?![A-Za-z0-9_])', case=False, regex=True)
    df['engagement_total'] = df[['likes', 'replies', 'retweets', 'quotes']].sum(axis=1)
    print('  Fitur turunan: bulan_utc, hari_wib, jam_wib, char_count, token_count, has_*, uses_embege, engagement_total.')
    print('  Outlier engagement TIDAK dibuang: unggahan viral adalah bagian sah dari data (lihat EDA).')

    # h. Dokumen untuk BERTopic: satu per kelompok teks identik, teks tidak kosong
    layak = df['text_embed'].str.strip().ne('') & df['text_normalized'].str.strip().ne('')
    topik = df[layak & ~df['is_duplicate_text']].copy()
    topik['topic_document_id'] = topik['duplicate_text_group']
    df['topic_document_id'] = df['duplicate_text_group'].map(topik.set_index('duplicate_text_group')['topic_document_id'])
    langkah.append(('Dokumen unik untuk BERTopic', len(df), len(df) - len(topik),
                    'Teks identik digabung dan teks yang kosong setelah dibersihkan dikeluarkan'))
    print(f'  Dokumen unik untuk BERTopic: {f(len(topik))} dari {f(len(df))} unggahan.')

    kolom = ['id', 'created_at', 'bulan_utc', 'pull_batch', 'type', 'source_keyword', 'source_month', 'window_capped',
             'slot_since', 'slot_until', 'likes', 'replies', 'retweets', 'quotes', 'engagement_total', 'followers',
             'user_hash', 'parent_id', 'hari_wib', 'jam_wib', 'text', 'text_embed', 'text_normalized', 'text_topic',
             'char_count', 'token_count', 'has_url', 'has_mention', 'has_hashtag', 'uses_embege',
             'duplicate_text_group', 'dup_group_size', 'is_duplicate_text', 'topic_document_id']
    kolom = [k for k in kolom if k in df]
    bersih = df[kolom]
    topik = topik[[k for k in kolom if k in topik]]

    eda(bersih, 'data sesudah pembersihan')

    judul('3. Ringkasan sebelum dan sesudah')
    ring = pd.DataFrame(langkah, columns=['tahap', 'baris_sebelum', 'dibuang', 'alasan'])
    ring['baris_sesudah'] = ring['baris_sebelum'] - ring['dibuang']
    print(ring[['tahap', 'baris_sebelum', 'dibuang', 'baris_sesudah']].to_string(index=False))
    print(f'\nRetensi: {f(len(bersih))} dari {f(langkah[0][1])} baris ({len(bersih) / langkah[0][1] * 100:.2f}%).')

    judul('4. Simpan CSV')
    OUT.mkdir(parents=True, exist_ok=True)
    bersih.to_csv(OUT / 'data_bersih_semua.csv', index=False)
    topik.to_csv(OUT / 'data_bersih_topik.csv', index=False)
    ring.to_csv(OUT / 'ringkasan_pembersihan.csv', index=False)
    for nama in ['data_bersih_semua.csv', 'data_bersih_topik.csv', 'ringkasan_pembersihan.csv']:
        print(f'{OUT / nama}  ({(OUT / nama).stat().st_size / 1e6:.1f} MB)')
    print(f'\ndata_bersih_semua.csv : {f(len(bersih))} baris, {bersih.shape[1]} kolom (RQ2 dan RQ3)')
    print(f'data_bersih_topik.csv : {f(len(topik))} baris (RQ1 / BERTopic; gunakan text_embed dan text_topic)')
    print('Hubungkan label topik ke semua unggahan lewat topic_document_id.')


if __name__ == '__main__':
    main()
