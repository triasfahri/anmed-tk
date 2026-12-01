"""Analisis data MBG di X: validasi dan deskriptif (TK-3, bagian 3.1 dan 3.2).

Semua angka dihitung langsung dari data. Validasi (bagian 3) memakai data mentah
raw_data_MBG.jsonl; statistik deskriptif (bagian 4 dst.) memakai data hasil pembersihan:
data/bersih/data_bersih_semua.csv (dari eda_dan_pembersihan.py) atau posts_preprocessed.jsonl.

Jalankan dari mana saja:
    python analisis_awal/deskriptif_tk2.py
Lokasi data: preprocessing/raw_data_MBG.jsonl, preprocessing/output/posts_preprocessed.jsonl,
atau ~/Downloads. Path lain: set MBG_DATA (data mentah) dan MBG_PREP (hasil preprocessing).
Hasil tabel dicetak ke terminal; grafik disimpan sebagai PNG di folder analisis_awal.
Butuh: pandas, matplotlib (opsional; tanpa matplotlib grafik dilewati).
"""


# %% [markdown]
# # Analisis Data MBG di X: validasi dan deskriptif (TK-3, bagian 3.1 dan 3.2)

# Semua angka dihitung langsung dari data, bukan disalin dari laporan TK2. Validasi (bagian 3) memakai data mentah; statistik deskriptif (bagian 4 dan seterusnya) memakai dataset hasil preprocessing `posts_preprocessed.jsonl`.
#
# | Bagian | Isi |
# |---|---|
# | 2 | Log koleksi: jendela kata kunci-bulan dan batas 300 |
# | 3 | Jumlah unggahan dan kualitas data |
# | 4 | Tanggal: rentang, per bulan, hari, jam |
# | 5 | Duplikat: ID ganda dan teks identik |
# | 6 | Batch, jenis unggahan, kata kunci, jendela kena batas |
# | 7 | Karakteristik konten: panjang, hashtag, tautan, kata teratas |
# | 8 | Engagement per batch |
# | 9 | Akun: jumlah dan konsentrasi |
# | 10 | Cek klaim di laporan TK2 terhadap data |
# | 11 | Ringkasan |
#
# Tiap bagian 4, 6, 7, 8, dan 9 punya sub-bagian lanjutan (pola mingguan dan hari lonjakan, kata kunci menurut bulan, frasa dan isu, distribusi engagement, profil akun).

# %% [markdown]
# ## 1. Pengaturan

print('\n' + '=' * 72 + '\n' + '1. Pengaturan' + '\n' + '=' * 72)

# %%
import os, json, re
from collections import Counter
from pathlib import Path
import pandas as pd
pd.set_option('display.width', 200)
pd.set_option('display.max_columns', 40)
pd.set_option('display.max_colwidth', 60)

def display(x):
    print(x.to_string() if hasattr(x, 'to_string') else x)
    print()

try:
    import matplotlib
    matplotlib.use('Agg')   # simpan PNG tanpa membuka jendela
    import matplotlib.pyplot as plt
except ImportError:
    plt = None
    print('matplotlib belum terpasang: grafik dilewati, tabel tetap muncul. Pasang dengan: pip install matplotlib')

ROOT = Path(__file__).resolve().parent.parent
PRE = ROOT / 'preprocessing'
OUT = ROOT / 'analisis_awal'
HOME_DL = Path.home() / 'Downloads'

def cari(*kandidat):
    return next((Path(k) for k in kandidat if k and Path(k).is_file()), None)

# RAW: data mentah. PREP: hasil preprocessing (kata kunci, penanda jendela, teks bersih).
RAW = cari(os.environ.get('MBG_DATA', ''), PRE / 'raw_data_MBG.jsonl', HOME_DL / 'raw_data_MBG.jsonl')
# Prioritas: hasil eda_dan_pembersihan.py, lalu hasil preprocessing tim.
PREP = cari(os.environ.get('MBG_PREP', ''), ROOT / 'data/bersih/data_bersih_semua.csv',
            PRE / 'output/posts_preprocessed.jsonl', HOME_DL / 'posts_preprocessed.jsonl')

def baca(path):
    if path.suffix == '.csv':
        return pd.read_csv(path, dtype={'id': 'string', 'parent_id': 'string'})
    # split('\n'), bukan splitlines(): U+2028 di dalam teks unggahan akan memotong baris
    return pd.DataFrame([json.loads(x) for x in path.read_text(encoding='utf-8').split('\n') if x.strip()])

SUMBER = PREP or RAW   # sumber statistik deskriptif: hasil preprocessing (cadangan: data mentah)
ADA = SUMBER is not None
ADA_PREP = PREP is not None
print('Data mentah (validasi)        :', RAW or 'tidak ada, validasi memakai data preprocessing')
print('Data preprocessing (deskriptif):', PREP or 'TIDAK ADA, deskriptif memakai data mentah')

f = lambda x: f'{x:,.0f}'.replace(',', '.')            # 35714 -> 35.714
pct = lambda x: f'{x:.1f}'.replace('.', ',') + '%'     # 78.6 -> 78,6%
BLN = ['Januari','Februari','Maret','April','Mei','Juni','Juli','Agustus','September','Oktober','November','Desember']
tgl = lambda t: f'{t.day} {BLN[t.month - 1]} {t.year}'

# %% [markdown]
# ## 2. Log koleksi (batch `month_wide`)

print('\n' + '=' * 72 + '\n' + '2. Log koleksi (batch `month_wide`)' + '\n' + '=' * 72)
# Log mencatat tiap jendela kata kunci-bulan: berapa hasil yang kembali dan apakah batas 300 tercapai.

# %%
log = pd.read_csv(PRE / 'collection_log.csv')
log['capped'] = log['capped'].astype(str).str.lower().eq('true')
display(pd.Series({
    'Kata kunci': log.keyword.nunique(), 'Bulan kueri': log.month.nunique(),
    'Jendela kata kunci-bulan': len(log), 'Jendela mencapai batas 300': int(log.capped.sum()),
    '% jendela mencapai batas': round(log.capped.mean() * 100, 1),
    'Hasil pencarian tercatat': int(log.fetched.sum()),
}, name='nilai').to_frame())
display(log.groupby('keyword').agg(jendela=('month', 'size'), kena_batas=('capped', 'sum'),
        hasil=('fetched', 'sum')).sort_values('hasil', ascending=False))

# %% [markdown]
# ## 3. Validasi data mentah: jumlah unggahan dan kualitas

print('\n' + '=' * 72 + '\n' + '3. Validasi data mentah: jumlah unggahan dan kualitas' + '\n' + '=' * 72)
# Bagian ini memeriksa data **sebelum** preprocessing. Setelahnya, `df` berisi dataset hasil preprocessing yang dipakai untuk seluruh statistik deskriptif.

# %%
if not ADA:
    print('Dilewati: file unggahan belum ada.')
else:
    mentah = baca(RAW if RAW else SUMBER)
    mentah['id'] = mentah['id'].astype('string')
    mentah['waktu'] = pd.to_datetime(mentah['created_at'], format='mixed', utc=True, errors='coerce')
    kosong = lambda s: s.astype('string').fillna('').str.strip().eq('')

    display(pd.Series({
        'Baris di data mentah': len(mentah),
        'ID unik': mentah['id'].nunique(),
        'ID kosong': int(kosong(mentah['id']).sum()),
        'ID ganda (kemunculan ke-2 dst.)': int(mentah['id'].duplicated().sum()),
        'Teks kosong': int(kosong(mentah['text']).sum()),
        'Timestamp kosong atau tidak valid': int(mentah['waktu'].isna().sum()),
        'Bahasa selain Indonesia': int((mentah['lang'] != 'in').sum()),
    }, name='jumlah').to_frame())

    print('Kolom yang berisi data kosong di data mentah (jumlah baris):')
    display(mentah.replace('', pd.NA).isna().sum().loc[lambda s: s > 0].rename('kosong').to_frame())

    # Dataset hasil preprocessing: dasar seluruh statistik deskriptif
    df = baca(SUMBER)
    df['id'] = df['id'].astype('string')
    df['pull_batch'] = df['pull_batch'].fillna('tidak diketahui')
    df['waktu'] = pd.to_datetime(df['created_at'], format='mixed', utc=True, errors='coerce')
    print('\nDataset deskriptif:', SUMBER.name, '|', f(len(df)), 'baris |', f(df['user_hash'].nunique()), 'akun unik')
    if RAW:
        print('Baris sama dengan data mentah:', len(df) == len(mentah), '| ID sama:', set(df['id']) == set(mentah['id']))

# %% [markdown]
# ## 4. Tanggal

print('\n' + '=' * 72 + '\n' + '4. Tanggal' + '\n' + '=' * 72)
# Waktu disimpan dalam UTC. Pola jam dihitung ulang ke WIB (UTC+7) karena sebagian besar pengguna ada di Indonesia.

# %%
if not ADA:
    print('Dilewati: file unggahan belum ada.')
else:
    valid = df.dropna(subset=['waktu']).copy()
    valid['bulan'] = valid.waktu.dt.tz_convert(None).dt.to_period('M')
    valid['wib'] = valid.waktu.dt.tz_convert('Asia/Jakarta')
    print('Unggahan paling awal :', valid.waktu.min())
    print('Unggahan paling akhir:', valid.waktu.max())
    print('Rentang              :', (valid.waktu.max() - valid.waktu.min()).days, 'hari')

    per_bulan = valid.bulan.value_counts().sort_index()
    per_bulan = per_bulan.reindex(pd.period_range(per_bulan.index.min(), per_bulan.index.max(), freq='M'), fill_value=0)
    print('Bulan dalam data:', len(per_bulan), '| bulan di log:', log.month.nunique(), '| bulan kosong:',
          [str(p) for p in per_bulan[per_bulan == 0].index] or 'tidak ada')
    display(per_bulan.rename('unggahan').to_frame().T)
    print(f'Bulan terpadat : {per_bulan.idxmax()} ({f(per_bulan.max())}) | tersepi: {per_bulan.idxmin()} ({f(per_bulan.min())})')

    hari = valid.wib.dt.dayofweek.value_counts().sort_index()
    hari.index = ['Senin', 'Selasa', 'Rabu', 'Kamis', 'Jumat', 'Sabtu', 'Minggu']
    jam = valid.wib.dt.hour.value_counts().sort_index()
    display(hari.rename('unggahan').to_frame().T)
    print('Jam tersibuk (WIB):', ', '.join(f'{h:02d}.00 ({f(jam[h])})' for h in jam.nlargest(3).index))
    print('Jam tersepi (WIB) :', ', '.join(f'{h:02d}.00 ({f(jam[h])})' for h in jam.nsmallest(3).index))

    harian = valid.waktu.dt.date.value_counts()
    print('\nLima hari dengan unggahan terbanyak:')
    display(harian.head(5).rename('unggahan').to_frame())

    if plt is not None:
        fig, ax = plt.subplots(1, 3, figsize=(15, 3.8), gridspec_kw={'width_ratios': [2.2, 1, 1.4]})
        per_bulan.plot.bar(ax=ax[0], color='#30688a'); ax[0].set(title='Per bulan (UTC)', xlabel='', ylabel='Unggahan')
        hari.plot.bar(ax=ax[1], color='#30688a'); ax[1].set(title='Per hari (WIB)', xlabel='')
        jam.plot.bar(ax=ax[2], color='#30688a'); ax[2].set(title='Per jam (WIB)', xlabel='')
        for a in ax: a.spines[['top', 'right']].set_visible(False)
        plt.tight_layout(); plt.savefig(OUT / 'pola_waktu.png', dpi=180); plt.close('all')

# %% [markdown]
# ### Pola temporal lanjutan

print('\n' + '=' * 72 + '\n' + 'Pola temporal lanjutan' + '\n' + '=' * 72)

# %%
if not ADA:
    print('Dilewati: file unggahan belum ada.')
else:
    # Heatmap hari x jam (WIB)
    nama_hari = ['Senin', 'Selasa', 'Rabu', 'Kamis', 'Jumat', 'Sabtu', 'Minggu']
    hh = (valid.assign(hari=valid.wib.dt.dayofweek, jam=valid.wib.dt.hour)
          .pivot_table(index='hari', columns='jam', values='id', aggfunc='size', fill_value=0))
    hh.index = nama_hari
    if plt is not None:
        fig, ax = plt.subplots(figsize=(11, 3.2))
        im = ax.imshow(hh.values, aspect='auto', cmap='Blues')
        ax.set_xticks(range(24)); ax.set_xticklabels(range(24), fontsize=8)
        ax.set_yticks(range(7)); ax.set_yticklabels(nama_hari, fontsize=9)
        ax.set(xlabel='Jam (WIB)', title='Unggahan menurut hari dan jam')
        fig.colorbar(im, ax=ax, label='Unggahan'); plt.tight_layout()
        plt.savefig(OUT / 'heatmap_hari_jam.png', dpi=180); plt.close('all')
    else:
        display(hh)
    puncak = hh.stack().sort_values(ascending=False).head(3)
    print('Tiga sel hari-jam tersibuk:', '; '.join(f'{h} {j:02d}.00 ({f(n)})' for (h, j), n in puncak.items()))

    # Per kuartal
    valid['kuartal'] = valid.waktu.dt.tz_convert(None).dt.to_period('Q')
    kuartal = valid.groupby('kuartal').agg(unggahan=('id', 'size'), akun_unik=('user_hash', 'nunique'),
                                           persen_balasan=('type', lambda t: round((t == 'reply').mean() * 100, 1)),
                                           persen_asli=('type', lambda t: round((t == 'original').mean() * 100, 1)))
    kuartal['unggahan_per_akun'] = (kuartal.unggahan / kuartal.akun_unik).round(2)
    print('\nRingkasan per kuartal:')
    display(kuartal)

    # Januari-Oktober 2025 vs 2026 (rentang bulan yang sama)
    a = valid[(valid.waktu.dt.year == 2025) & (valid.waktu.dt.month <= 10)]
    b = valid[(valid.waktu.dt.year == 2026) & (valid.waktu.dt.month <= 10)]
    print(f'\nJanuari-Oktober 2025: {f(len(a))} unggahan | Januari-Oktober 2026: {f(len(b))} unggahan '
          f'| perubahan {pct((len(b) / len(a) - 1) * 100)}')
    print('Pada batch month_wide saja (lebih sebanding antartahun):',
          f(len(a[a.pull_batch == "month_wide"])), '->', f(len(b[b.pull_batch == "month_wide"])),
          '|', pct((len(b[b.pull_batch == "month_wide"]) / len(a[a.pull_batch == "month_wide"]) - 1) * 100))

    # Mingguan
    mingguan = valid.set_index(valid.waktu.dt.tz_convert(None)).resample('W').size()
    print('\nUnggahan per minggu: median', int(mingguan.median()), '| terendah', int(mingguan.min()), '| tertinggi', int(mingguan.max()))
    if plt is not None:
        fig, ax = plt.subplots(figsize=(11, 3.5))
        ax.plot(mingguan.index, mingguan.values, color='#9ab', lw=1, label='Per minggu')
        ax.plot(mingguan.index, mingguan.rolling(4, center=True).mean(), color='#30688a', lw=2, label='Rata-rata 4 minggu')
        ax.set(ylabel='Unggahan', title='Unggahan per minggu'); ax.legend(); ax.spines[['top', 'right']].set_visible(False)
        plt.tight_layout(); plt.savefig(OUT / 'unggahan_mingguan.png', dpi=180); plt.close('all')

    # Hari lonjakan: apa yang mendorongnya?
    stop = {'mbg', 'sppg', 'bgn', 'makan', 'bergizi', 'gratis', 'gizi', 'badan', 'nasional', 'satuan', 'pelayanan', 'pemenuhan', 'embege', 'tidak', 'yang', 'dan'}
    valid['hari_utc'] = valid.waktu.dt.date
    baris = []
    for hari_x, n in valid.hari_utc.value_counts().head(5).items():
        g = valid[valid.hari_utc == hari_x]
        kata = Counter(w for t in g.get('text_topic', pd.Series(dtype=str)).fillna('') for w in t.split() if w not in stop)
        baris.append((hari_x, n, round(n / valid.hari_utc.value_counts().median(), 1),
                      g.source_keyword.value_counts().index[0] if 'source_keyword' in g else '-',
                      pct((g.type == 'original').mean() * 100),
                      ', '.join(w for w, _ in kata.most_common(6))))
    print('\nLima hari terpadat dan kata yang menonjol:')
    display(pd.DataFrame(baris, columns=['tanggal (UTC)', 'unggahan', 'x median harian', 'kata kunci dominan', '% asli', 'kata menonjol']))

# %% [markdown]
# ## 5. Duplikat

print('\n' + '=' * 72 + '\n' + '5. Duplikat' + '\n' + '=' * 72)
# Ada dua jenis. **ID ganda** berarti satu unggahan tercatat lebih dari sekali. **Teks identik** berarti unggahan berbeda dengan isi yang sama setelah URL dibuang, huruf dikecilkan, dan spasi dirapikan (misalnya siaran pers yang di-posting banyak akun).

# %%
if not ADA:
    print('Dilewati: file unggahan belum ada.')
else:
    print('Baris ber-ID ganda:', int(df['id'].duplicated(keep=False).sum()))

    df['kunci'] = (df['text'].astype('string').fillna('').str.replace(r'https?://\S+', '', regex=True)
                   .str.lower().str.split().str.join(' '))
    ukuran = df.groupby('kunci')['id'].transform('size')
    kelompok = df.loc[ukuran > 1]
    n_unik_teks = df['kunci'].nunique()
    display(pd.Series({
        'Unggahan dengan teks sama dengan unggahan lain': len(kelompok),
        'Kelompok teks sama': kelompok.kunci.nunique(),
        'Dokumen unik (satu per kelompok)': n_unik_teks,
        'Unggahan berlebih yang digabung': len(df) - n_unik_teks,
        '% dari seluruh unggahan': round((len(df) - n_unik_teks) / len(df) * 100, 2),
    }, name='nilai').to_frame())

    ukuran_kel = kelompok.groupby('kunci').size()
    print('Ukuran kelompok: median', int(ukuran_kel.median()), '| terbesar', int(ukuran_kel.max()),
          '| kelompok berisi 2 unggahan:', int((ukuran_kel == 2).sum()))
    if 'is_duplicate_text' in df:
        flag = int(df['is_duplicate_text'].astype(str).str.lower().eq('true').sum())
        print('Pembanding: penanda is_duplicate_text pada data preprocessing =', flag,
              '| hitungan di sini =', len(df) - n_unik_teks, '| sama:', flag == len(df) - n_unik_teks)
    print('Batch pada unggahan berteks sama:')
    display(kelompok.pull_batch.value_counts().rename('unggahan').to_frame())
    print('Jenis unggahan pada unggahan berteks sama:')
    display(kelompok.type.value_counts().rename('unggahan').to_frame())

# %% [markdown]
# ## 6. Batch, jenis unggahan, kata kunci, dan jendela kena batas

print('\n' + '=' * 72 + '\n' + '6. Batch, jenis unggahan, kata kunci, dan jendela kena batas' + '\n' + '=' * 72)

# %%
if not ADA:
    print('Dilewati: file unggahan belum ada.')
else:
    batch = df.groupby('pull_batch').size().rename('unggahan').to_frame()
    batch['persen'] = (batch.unggahan / batch.unggahan.sum() * 100).round(1)
    display(batch)
    print('Jenis unggahan per batch:')
    display(pd.crosstab(df['pull_batch'], df['type'], margins=True))
    print('Persen jenis unggahan per batch:')
    display((pd.crosstab(df['pull_batch'], df['type'], normalize='index') * 100).round(1))

    mb = pd.crosstab(valid.bulan, valid.pull_batch)
    print('Unggahan per bulan dan batch:')
    display(mb.T)
    if plt is not None:
        ax = mb.plot.bar(stacked=True, figsize=(11, 4), color=['#30688a', '#d48a37', '#999999'][:mb.shape[1]])
        ax.set(xlabel='Bulan publikasi (UTC)', ylabel='Unggahan'); ax.legend(title='Batch')
        ax.spines[['top', 'right']].set_visible(False)
        plt.tight_layout(); plt.savefig(OUT / 'unggahan_per_bulan_batch.png', dpi=180); plt.close('all')

    print('Rentang waktu slot (batch slot_sample):')
    sl = df.loc[df.pull_batch == 'slot_sample']
    dur = (pd.to_datetime(sl.slot_until, utc=True, errors='coerce') - pd.to_datetime(sl.slot_since, utc=True, errors='coerce'))
    print('  panjang slot:', dur.dropna().dt.total_seconds().div(3600).round(1).value_counts().to_dict(), 'jam')
    print('  jumlah slot berbeda:', sl.slot_since.nunique())

    if 'source_keyword' in df:
        kw = pd.crosstab(df['source_keyword'].fillna('(kosong)'), df['pull_batch'], margins=True)
        print('\nKata kunci sumber per batch:')
        display(kw.sort_values('All', ascending=False))

# %%
if not ADA:
    print('Dilewati: file unggahan belum ada.')
else:
    if 'window_capped' not in df:
        print('Kolom window_capped tidak ada: dilewati.')
    else:
        df['window_capped'] = df['window_capped'].astype(str).str.lower().eq('true')
        cap = df.groupby('pull_batch')['window_capped'].agg(['sum', 'size']).rename(columns={'sum': 'dari_jendela_kena_batas', 'size': 'unggahan'})
        cap['persen'] = (cap.dari_jendela_kena_batas / cap.unggahan * 100).round(1)
        cap.loc['Semua'] = [df.window_capped.sum(), len(df), round(df.window_capped.mean() * 100, 1)]
        print('Unggahan yang berasal dari jendela kata kunci-bulan yang mencapai batas 300:')
        display(cap)

# %% [markdown]
# ### Kata kunci menurut bulan dan karakteristiknya

print('\n' + '=' * 72 + '\n' + 'Kata kunci menurut bulan dan karakteristiknya' + '\n' + '=' * 72)

# %%
if not ADA:
    print('Dilewati: file unggahan belum ada.')
else:
    if 'source_keyword' not in valid:
        print('Kolom source_keyword tidak ada: dilewati.')
    else:
        kb = pd.crosstab(valid.source_keyword, valid.bulan)
        kb = kb.loc[kb.sum(axis=1).sort_values(ascending=False).index]
        print('Unggahan per kata kunci sumber dan bulan:')
        display(kb)
        if plt is not None:
            fig, ax = plt.subplots(figsize=(12, 3.6))
            im = ax.imshow(kb.values, aspect='auto', cmap='Blues')
            ax.set_xticks(range(kb.shape[1])); ax.set_xticklabels([str(c) for c in kb.columns], rotation=60, fontsize=8)
            ax.set_yticks(range(kb.shape[0])); ax.set_yticklabels(kb.index, fontsize=9)
            fig.colorbar(im, ax=ax, label='Unggahan'); ax.set_title('Kata kunci sumber menurut bulan')
            plt.tight_layout(); plt.savefig(OUT / 'heatmap_kata_kunci_bulan.png', dpi=180); plt.close('all')

        print('Karakteristik per kata kunci sumber:')
        kar = valid.groupby('source_keyword').agg(
            unggahan=('id', 'size'), akun_unik=('user_hash', 'nunique'),
            median_likes=('likes', 'median'), median_pengikut=('followers', 'median'),
            persen_balasan=('type', lambda t: round((t == 'reply').mean() * 100, 1)),
            persen_kena_batas=('window_capped', lambda t: round(t.mean() * 100, 1)) if 'window_capped' in valid else ('id', 'size'))
        display(kar.sort_values('unggahan', ascending=False))

# %% [markdown]
# ## 7. Karakteristik konten

print('\n' + '=' * 72 + '\n' + '7. Karakteristik konten' + '\n' + '=' * 72)

# %%
if not ADA:
    print('Dilewati: file unggahan belum ada.')
else:
    df['panjang'] = df['text'].str.len()
    print('Panjang teks (karakter):')
    display(df['panjang'].describe().round(0).astype(int).to_frame('nilai').T)
    print('Unggahan berteks panjang (>280 karakter):', f((df.panjang > 280).sum()), pct((df.panjang > 280).mean() * 100))

    ciri = {
        'Memuat tautan (URL)': df.text.str.contains(r'https?://', regex=True),
        'Memuat hashtag': df.text.str.contains(r'#\w+', regex=True),
        'Memuat sebutan akun (@pengguna)': df.text.str.contains('@pengguna', regex=False),
        'Memakai kata "embege"': df.text.str.lower().str.contains('embege', regex=False),
    }
    display(pd.DataFrame({k: [int(v.sum()), round(v.mean() * 100, 1)] for k, v in ciri.items()},
                         index=['unggahan', 'persen']).T)

    tag = Counter(t.lower() for s in df.text for t in re.findall(r'#(\w+)', s))
    print('Hashtag terbanyak:')
    display(pd.DataFrame(tag.most_common(10), columns=['hashtag', 'jumlah']))

# %%
if not ADA:
    print('Dilewati: file unggahan belum ada.')
else:
    if 'text_topic' not in df:
        print('Kata teratas butuh kolom text_topic dari posts_preprocessed.jsonl: dilewati.')
    else:
        uniq = df.loc[~df.is_duplicate_text.astype(str).str.lower().eq('true')]
        kata = Counter(w for s in uniq.text_topic.fillna('') for w in s.split())
        kw_ikut = {'mbg', 'sppg', 'bgn', 'makan', 'bergizi', 'gratis', 'gizi', 'badan', 'nasional', 'satuan', 'pelayanan', 'pemenuhan', 'embege'}
        print(f'25 kata teratas pada {f(len(uniq))} dokumen unik (kata kunci pencarian dikeluarkan):')
        top = [(w, n) for w, n in kata.most_common(80) if w not in kw_ikut][:25]
        display(pd.DataFrame(top, columns=['kata', 'jumlah']).T)

# %% [markdown]
# ### Konten lanjutan: frasa, perubahan kata antartahun, dan isu

print('\n' + '=' * 72 + '\n' + 'Konten lanjutan: frasa, perubahan kata antartahun, dan isu' + '\n' + '=' * 72)

# %%
if not ADA:
    print('Dilewati: file unggahan belum ada.')
else:
    if 'text_topic' not in df:
        print('Butuh kolom text_topic: dilewati.')
    else:
        uniq = df.loc[~df.is_duplicate_text.astype(str).str.lower().eq('true')].copy()
        kw_cari = {'mbg', 'sppg', 'bgn', 'makan', 'bergizi', 'gratis', 'gizi', 'badan', 'nasional', 'satuan', 'pelayanan', 'pemenuhan', 'embege'}

        # Frasa dua kata
        bigram = Counter()
        for t in uniq.text_topic.fillna(''):
            w = t.split()
            bigram.update(' '.join(p) for p in zip(w, w[1:]) if not (set(p) <= kw_cari))
        print('15 frasa dua kata terbanyak (frasa yang seluruhnya berisi kata kunci pencarian dikeluarkan):')
        display(pd.DataFrame(bigram.most_common(15), columns=['frasa', 'jumlah']).T)

        # Kata yang naik atau turun antara 2025 dan 2026
        uniq['tahun'] = pd.to_datetime(uniq['created_at'], format='mixed', utc=True).dt.year
        c25 = Counter(w for t in uniq.loc[uniq.tahun == 2025, 'text_topic'].fillna('') for w in set(t.split()))
        c26 = Counter(w for t in uniq.loc[uniq.tahun == 2026, 'text_topic'].fillna('') for w in set(t.split()))
        n25, n26 = (uniq.tahun == 2025).sum(), (uniq.tahun == 2026).sum()
        rows = [(w, c25[w] / n25 * 100, c26[w] / n26 * 100) for w in set(c25) | set(c26)
                if w not in kw_cari and c25[w] + c26[w] >= 150 and len(w) > 3]
        ub = pd.DataFrame(rows, columns=['kata', '%_dokumen_2025', '%_dokumen_2026'])
        ub['selisih'] = ub['%_dokumen_2026'] - ub['%_dokumen_2025']
        ub = ub.round(2)
        print('\nKata yang lebih sering muncul pada 2026 dibanding 2025 (persen dokumen yang memuat kata):')
        display(ub.sort_values('selisih', ascending=False).head(10).reset_index(drop=True))
        print('Kata yang lebih sering muncul pada 2025 dibanding 2026:')
        display(ub.sort_values('selisih').head(10).reset_index(drop=True))

        # Isu yang disebut: hitungan kata (eksploratif, BUKAN klasifikasi kategori)
        ISU = {
            'keracunan': r'racun',
            'anggaran / dana': r'anggaran|dana\b|biaya',
            'korupsi': r'korupsi|markup|mark up',
            'kualitas makanan': r'basi|ulat|mentah|hambar|\bbau\b',
            'porsi / menu': r'porsi|menu',
            'dapur / mitra': r'dapur|mitra',
            'gaji / relawan': r'gaji|relawan|honor|upah',
            'keterlambatan / distribusi': r'telat|terlambat|distribusi',
            'harga / inflasi': r'harga|mahal|inflasi',
            'sekolah / siswa': r'sekolah|siswa|murid|guru',
        }
        pola = pd.DataFrame({k: uniq.text_topic.fillna('').str.contains(v, regex=True) for k, v in ISU.items()})
        print(f'\nPersentase dokumen unik ({f(len(uniq))}) yang memuat kata terkait isu (satu dokumen dapat memuat beberapa isu):')
        ringk = (pola.mean() * 100).round(1).rename('persen').to_frame()
        ringk['dokumen'] = pola.sum()
        display(ringk.sort_values('persen', ascending=False))

        uniq['bulan'] = pd.to_datetime(uniq['created_at'], format='mixed', utc=True).dt.tz_convert(None).dt.to_period('M')
        isu_bulan = (pola.groupby(uniq['bulan'].values).mean() * 100).round(1)
        print('Persentase dokumen per bulan yang memuat kata terkait isu:')
        display(isu_bulan.T)
        if plt is not None:
            fig, ax = plt.subplots(figsize=(11, 4))
            for k in ['keracunan', 'anggaran / dana', 'dapur / mitra', 'korupsi']:
                ax.plot(isu_bulan.index.astype(str), isu_bulan[k], marker='o', ms=3, label=k)
            ax.set(ylabel='% dokumen', title='Kata terkait isu menurut bulan'); ax.legend(ncol=4, fontsize=8)
            ax.tick_params(axis='x', rotation=60, labelsize=8); ax.spines[['top', 'right']].set_visible(False)
            plt.tight_layout(); plt.savefig(OUT / 'isu_per_bulan.png', dpi=180); plt.close('all')
        print('Catatan: ini hitungan kata, bukan klasifikasi. Kategori kendala yang sebenarnya ditentukan lewat BERTopic (RQ1).')

    # Penanda konten menurut batch dan jenis
    flag = pd.DataFrame({
        'tautan': df.text.str.contains(r'https?://', regex=True),
        'hashtag': df.text.str.contains(r'#\w+', regex=True),
        'sebutan akun': df.text.str.contains('@pengguna', regex=False),
        'embege': df.text.str.lower().str.contains('embege', regex=False),
        'teks > 280 karakter': df.text.str.len() > 280,
    })
    print('\nPersen unggahan yang memuat ciri tertentu, menurut batch:')
    display((flag.groupby(df.pull_batch.values).mean() * 100).round(1))
    print('Menurut jenis unggahan:')
    display((flag.groupby(df.type.values).mean() * 100).round(1))

    # Domain tautan
    dom = Counter(m.group(1).lower().removeprefix('www.') for t in df.text for m in re.finditer(r'https?://([^/\s]+)', t))
    print('\nDomain tautan terbanyak (tautan pendek seperti t.co menyembunyikan tujuan sebenarnya):')
    display(pd.DataFrame(dom.most_common(8), columns=['domain', 'jumlah']).T)

# %% [markdown]
# ## 8. Engagement

print('\n' + '=' * 72 + '\n' + '8. Engagement' + '\n' + '=' * 72)
# Engagement sangat miring ke kanan (sedikit unggahan dengan angka sangat besar), jadi median dan kuartil lebih jujur daripada rata-rata. Karena batch bulanan condong ke unggahan populer, engagement dibandingkan per batch.

# %%
if not ADA:
    print('Dilewati: file unggahan belum ada.')
else:
    met = ['likes', 'replies', 'retweets', 'quotes']
    for m in met + ['followers']:
        df[m] = pd.to_numeric(df[m], errors='coerce')
    rows = []
    for b, g in df.groupby('pull_batch'):
        for m in met:
            q1, med, q3 = g[m].quantile([.25, .5, .75])
            rows.append((b, m, len(g), g[m].isna().sum(), (g[m] == 0).sum(), round((g[m] == 0).mean() * 100, 1), q1, med, q3, g[m].max()))
    eng = pd.DataFrame(rows, columns=['batch', 'metrik', 'baris', 'kosong', 'nol', '%nol', 'q1', 'median', 'q3', 'maks'])
    display(eng)
    print('Ringkasan: median likes month_wide =', int(df.loc[df.pull_batch == 'month_wide', 'likes'].median()),
          '| slot_sample =', int(df.loc[df.pull_batch == 'slot_sample', 'likes'].median()))

    print('\nEngagement menurut jenis unggahan (median):')
    display(df.groupby('type')[met].median())
    print('Rata-rata dibanding median menunjukkan kemiringan, misalnya likes:',
          'rata-rata', round(df.likes.mean(), 1), 'vs median', df.likes.median())

# %% [markdown]
# ### Engagement lanjutan

print('\n' + '=' * 72 + '\n' + 'Engagement lanjutan' + '\n' + '=' * 72)

# %%
if not ADA:
    print('Dilewati: file unggahan belum ada.')
else:
    # Sebaran unggahan menurut rentang likes
    batas = [-1, 0, 10, 100, 1000, 10000, float('inf')]
    label = ['0', '1-10', '11-100', '101-1.000', '1.001-10.000', '>10.000']
    df['rentang_likes'] = pd.cut(df.likes, bins=batas, labels=label)
    tab = pd.crosstab(df.rentang_likes, df.pull_batch)
    tab_p = (tab / tab.sum() * 100).round(1)
    print('Unggahan menurut rentang likes (persen dalam batch):')
    display(tab_p.assign(semua=(df.rentang_likes.value_counts(normalize=True).reindex(label) * 100).round(1)))

    # Konsentrasi: berapa persen likes dimiliki unggahan teratas
    urut = df.likes.sort_values(ascending=False)
    total = urut.sum()
    print('\nKonsentrasi likes:')
    display(pd.DataFrame({'bagian unggahan': ['1% teratas', '5% teratas', '10% teratas', '50% teratas'],
                          'persen dari seluruh likes': [round(urut.head(int(len(df) * p)).sum() / total * 100, 1) for p in (.01, .05, .10, .50)]}))

    # Engagement menurut bulan (median)
    em = df.assign(bulan=df.waktu.dt.tz_convert(None).dt.to_period('M')).groupby(['bulan', 'pull_batch'])['likes'].median().unstack()
    print('Median likes per bulan menurut batch:')
    display(em.T)
    if plt is not None:
        ax = em.plot(figsize=(11, 3.5), marker='o', ms=3, color=['#30688a', '#d48a37'][:em.shape[1]])
        ax.set(ylabel='Median likes', xlabel='Bulan publikasi (UTC)', title='Median likes per bulan'); ax.spines[['top', 'right']].set_visible(False)
        plt.tight_layout(); plt.savefig(OUT / 'median_likes_bulanan.png', dpi=180); plt.close('all')

    # Hubungan pengikut dan likes
    rho = df[['followers', 'likes']].corr(method='spearman').iloc[0, 1]
    print(f'\nKorelasi Spearman pengikut-likes: {rho:.2f} (semua), ', end='')
    print(', '.join(f'{b}: {g[["followers", "likes"]].corr(method="spearman").iloc[0, 1]:.2f}' for b, g in df.groupby('pull_batch')))

    # Likes menurut kelas pengikut
    df['kelas_pengikut'] = pd.cut(df.followers, [-1, 999, 9999, 99999, 999999, float('inf')],
                                 labels=['<1 rb', '1-10 rb', '10-100 rb', '100 rb-1 jt', '>1 jt'])
    print('\nUnggahan dan median likes menurut kelas pengikut penulis:')
    display(df.groupby('kelas_pengikut', observed=True).agg(unggahan=('id', 'size'), median_likes=('likes', 'median'),
            median_balasan=('replies', 'median'), persen_asli=('type', lambda t: round((t == 'original').mean() * 100, 1))))

    # Rasio keterlibatan: unggahan paling viral
    print('\nLima unggahan dengan likes terbanyak (tanpa teks; hanya metrik):')
    display(df.nlargest(5, 'likes')[['created_at', 'pull_batch', 'type', 'likes', 'retweets', 'replies', 'followers']].reset_index(drop=True))

# %% [markdown]
# ## 9. Akun

print('\n' + '=' * 72 + '\n' + '9. Akun' + '\n' + '=' * 72)
# Identitas akun sudah disamarkan (`user_hash`). Konsentrasi akun penting karena beberapa akun media atau akun otomatis dapat mendominasi data.

# %%
if not ADA:
    print('Dilewati: file unggahan belum ada.')
else:
    per_akun = df.groupby('user_hash').size().sort_values(ascending=False)
    display(pd.Series({
        'Akun unik': len(per_akun),
        'Unggahan per akun, median': int(per_akun.median()),
        'Akun yang hanya sekali mengunggah': int((per_akun == 1).sum()),
        '% akun yang hanya sekali': round((per_akun == 1).mean() * 100, 1),
        'Unggahan terbanyak dari satu akun': int(per_akun.iloc[0]),
    }, name='nilai').to_frame())

    rows = []
    for n in (10, 50, 100, 500):
        rows.append((f'{n} akun teratas', int(per_akun.head(n).sum()), round(per_akun.head(n).sum() / len(df) * 100, 1)))
    print('Konsentrasi akun teratas:')
    display(pd.DataFrame(rows, columns=['kelompok', 'unggahan', 'persen_dari_total']))

    akun_f = df.groupby('user_hash')['followers'].max()
    print('Pengikut per akun (median per batch):')
    display(df.groupby('pull_batch')['followers'].describe()[['25%', '50%', '75%', 'max']].astype(int))
    print('Akun dengan lebih dari 1 juta pengikut:', int((akun_f > 1_000_000).sum()),
          '| unggahannya:', int(df.loc[df.user_hash.isin(akun_f[akun_f > 1_000_000].index)].shape[0]))

# %% [markdown]
# ### Akun lanjutan

print('\n' + '=' * 72 + '\n' + 'Akun lanjutan' + '\n' + '=' * 72)

# %%
if not ADA:
    print('Dilewati: file unggahan belum ada.')
else:
    # Sebaran jumlah unggahan per akun
    bucket = pd.cut(per_akun, [0, 1, 2, 5, 10, 50, float('inf')], labels=['1', '2', '3-5', '6-10', '11-50', '>50'])
    sebar = bucket.value_counts().sort_index().rename('akun').to_frame()
    sebar['persen_akun'] = (sebar.akun / len(per_akun) * 100).round(1)
    sebar['unggahan'] = per_akun.groupby(bucket, observed=True).sum().reindex(sebar.index)
    sebar['persen_unggahan'] = (sebar.unggahan / len(df) * 100).round(1)
    print('Sebaran akun menurut jumlah unggahannya:')
    display(sebar)

    # Profil 10 akun paling aktif (pseudonim)
    top = per_akun.head(10).index
    prof = (df[df.user_hash.isin(top)].groupby('user_hash')
            .agg(unggahan=('id', 'size'), median_pengikut=('followers', 'median'),
                 persen_asli=('type', lambda t: round((t == 'original').mean() * 100, 1)),
                 persen_balasan=('type', lambda t: round((t == 'reply').mean() * 100, 1)),
                 bulan_aktif=('waktu', lambda t: t.dt.tz_convert(None).dt.to_period('M').nunique()),
                 median_likes=('likes', 'median'),
                 persen_duplikat_teks=('is_duplicate_text', lambda t: round(t.astype(str).str.lower().eq('true').mean() * 100, 1)) if 'is_duplicate_text' in df else ('id', 'size'))
            .sort_values('unggahan', ascending=False))
    prof.index = [f'akun {i + 1}' for i in range(len(prof))]
    print('\nProfil 10 akun paling aktif (identitas disamarkan):')
    display(prof)

    # Kemungkinan akun otomatis: banyak unggahan, sedikit pengikut
    agg = df.groupby('user_hash').agg(unggahan=('id', 'size'), pengikut=('followers', 'median'))
    curiga = agg[(agg.unggahan >= 50) & (agg.pengikut < 500)]
    print(f'\nAkun dengan >= 50 unggahan dan median pengikut < 500: {len(curiga)} akun, {f(curiga.unggahan.sum())} unggahan')
    print('Ini hanya indikasi awal akun otomatis atau akun terkoordinasi dan perlu diperiksa manual.')

    # Keberlanjutan akun
    bulan_akun = df.assign(b=df.waktu.dt.tz_convert(None).dt.to_period('M')).groupby('user_hash')['b'].nunique()
    print('\nAkun menurut jumlah bulan aktif:')
    display(pd.cut(bulan_akun, [0, 1, 3, 6, 12, 22], labels=['1 bulan', '2-3', '4-6', '7-12', '13-22']).value_counts().sort_index().rename('akun').to_frame().assign(
            persen=lambda d: (d.akun / d.akun.sum() * 100).round(1)))

    # Akun menurut batch
    print('Akun unik per batch dan irisannya:')
    a1 = set(df.loc[df.pull_batch == 'month_wide', 'user_hash']); a2 = set(df.loc[df.pull_batch == 'slot_sample', 'user_hash'])
    display(pd.Series({'akun di month_wide': len(a1), 'akun di slot_sample': len(a2), 'akun di keduanya': len(a1 & a2),
                       'akun hanya di slot_sample': len(a2 - a1)}, name='akun').to_frame())

# %% [markdown]
# ## 10. Cek klaim laporan TK2 terhadap data

print('\n' + '=' * 72 + '\n' + '10. Cek klaim laporan TK2 terhadap data' + '\n' + '=' * 72)
# Kolom *TK2* adalah angka yang tertulis di laporan, kolom *Data* dihitung dari file di atas.

# %%
if not ADA:
    print('Dilewati: file unggahan belum ada.')
else:
    mw = df[df.pull_batch == 'month_wide']
    akun_mw = mw.groupby('user_hash').size().sort_values(ascending=False)
    embege_mw = mw.text.str.lower().str.contains('embege', regex=False).mean() * 100
    cek = pd.DataFrame([
        ('Total unggahan', '35.714', f(len(df))),
        ('Batch month_wide', '(tidak disebut; README 28.081)', f(len(mw))),
        ('Batch slot_sample', '7.633', f((df.pull_batch == 'slot_sample').sum())),
        ('Dokumen unik', '35.155', f(n_unik_teks)),
        ('Duplikat digabung', '559', f(len(df) - n_unik_teks)),
        ('Tanggal akhir unggahan', '25 Okt 2026 (abstrak) / 28 Okt 2026 (metodologi)', tgl(valid.waktu.max())),
        ('Median likes month_wide vs slot_sample', '19 vs 5',
            f"{int(mw.likes.median())} vs {int(df.loc[df.pull_batch == 'slot_sample', 'likes'].median())}"),
        ('Akun di batch bulanan', '8.829', f(len(akun_mw))),
        ('Share 66 akun teratas (batch bulanan)', '33,11%', pct(akun_mw.head(66).sum() / len(mw) * 100)),
        ('Unggahan memakai "embege" (batch bulanan)', '10,49%', pct(embege_mw)),
    ], columns=['Hal', 'TK2', 'Data'])
    display(cek)
    if 'window_capped' in df:
        print('Unggahan dari jendela kena batas (TK2: 85,5%):', pct(df.window_capped.mean() * 100))

# %% [markdown]
# ## 11. Ringkasan

print('\n' + '=' * 72 + '\n' + '11. Ringkasan' + '\n' + '=' * 72)

# %%
if not ADA:
    print('Dilewati: file unggahan belum ada.')
else:
    b = df.pull_batch.value_counts()
    batch_txt = ' '.join(f'Batch {k} berisi {f(v)} unggahan ({pct(v / len(df) * 100)}).' for k, v in b.items())
    jenis = df.type.value_counts(normalize=True) * 100
    print(
        f'Dataset berisi {f(len(df))} unggahan dari {f(len(per_akun))} akun. Semua memiliki ID unik, teks, dan waktu publikasi valid. '
        f'Unggahan terbit antara {tgl(valid.waktu.min())} dan {tgl(valid.waktu.max())} (UTC) pada {len(per_bulan)} bulan; '
        f'bulan terpadat {per_bulan.idxmax()} ({f(per_bulan.max())} unggahan). ' + batch_txt +
        f' Menurut jenis, {pct(jenis.get("original", 0))} unggahan asli, {pct(jenis.get("reply", 0))} balasan, dan {pct(jenis.get("quote", 0))} kutipan. '
        f'Terdapat {f(len(kelompok))} unggahan berteks sama dengan unggahan lain (dalam {f(kelompok.kunci.nunique())} kelompok); '
        f'{f(len(df) - n_unik_teks)} unggahan berlebih digabung sehingga tersisa {f(n_unik_teks)} dokumen unik. '
        f'Median likes {int(df.likes.median())}, dengan {pct((df.likes == 0).mean() * 100)} unggahan tanpa like. '
        f'{f(per_akun.head(100).sum())} unggahan ({pct(per_akun.head(100).sum() / len(df) * 100)}) berasal dari 100 akun teratas.'
    )
