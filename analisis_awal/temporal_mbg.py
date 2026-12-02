"""Langkah 6: analisis temporal kategori kendala MBG (RQ3).

RQ3: Bagaimana perubahan kategori dan intensitas pembicaraan tentang kendala MBG dari waktu ke waktu?

Masukan (tidak ada di repo karena folder data di-gitignore; minta ke tim):
  1. posts_preprocessed.jsonl  : 35.714 unggahan hasil preprocessing (TK2).
  2. dokumen_bertopik.csv      : 35.155 dokumen unik + topic_id hasil BERTopic (Langkah 3, Anin).
  3. output_BERTopic/ringkasan_topik_mbg.csv : label dan kode relevansi tiap topik (ada di repo).

Topik dipetakan ke setiap unggahan lewat topic_document_id (left join, many_to_one), sesuai
serah terima di draf_metodologi_dan_hasil.md. Label topik dibaca dari CSV, jadi kalau Anin
mengubah label atau kode relevansi setelah validasi, cukup jalankan ulang skrip ini.

Jalankan dari root repo:
    python analisis_awal/temporal_mbg.py \
        --posts ~/Downloads/posts_preprocessed.jsonl \
        --dokumen ~/Downloads/dokumen_bertopik.csv
Tanpa argumen, skrip mencari file di preprocessing/output/, data/topik/, data/, dan ~/Downloads.

Keluaran:
  output_temporal/*.csv dan *.png  : tabel dan grafik agregat (aman untuk repo publik).
  data/temporal/contoh_unggahan_puncak.csv : contoh teks pada minggu lonjakan, untuk dibaca tim
                                             (di-gitignore karena memuat teks unggahan).
Butuh: pandas, numpy, scipy, matplotlib.

File ini memakai sel "# %%" seperti deskriptif_tk2.py, jadi bisa dibuka seperti notebook di
VS Code atau Jupyter (jupytext), atau dijalankan biasa sebagai skrip.
"""

# %% [markdown]
# # Analisis temporal kategori kendala MBG (RQ3)
#
# | Bagian | Isi |
# |---|---|
# | 1 | Muat data dan gabungkan topik ke tiap unggahan |
# | 2 | Volume dan proporsi per bulan (kelompok relevansi) |
# | 3 | Proporsi tiap topik kendala per bulan (heatmap dan garis) |
# | 4 | Pola sebaran waktu tiap topik (persisten, berulang, terpusat) |
# | 5 | Lonjakan mingguan dan perbandingan sebelum dan sesudah |
# | 6 | Perbandingan 2025 dan 2026, uji asosiasi topik dan bulan |
# | 7 | Uji sensitivitas terhadap batch, deduplikasi, dan outlier |
#
# Satuan waktu utama adalah bulan UTC, sama dengan jendela pengumpulan (`source_month`) dan
# dengan analisis deskriptif Yuka. Karena setiap jendela kata kunci dan bulan dibatasi 300 hasil,
# jumlah unggahan per bulan mencerminkan cakupan pengambilan. Intensitas relatif karena itu
# diukur dengan **proporsi** unggahan suatu topik terhadap seluruh unggahan pada periode yang sama.

# %%
import argparse
import os
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'output_temporal'
PRIVAT = ROOT / 'data' / 'temporal'

# Aturan yang dipakai di bawah (ditetapkan sebelum melihat hasil akhir, dijelaskan di metodologi)
MIN_UNGGAHAN_LONJAKAN = 20   # minggu lonjakan minimal memuat 20 unggahan topik itu
KELIPATAN_LONJAKAN = 3.0     # dan proporsinya minimal 3 kali proporsi topik itu sepanjang periode
JENDELA_MINGGU = 4           # pembanding sebelum dan sesudah: 4 minggu
MIN_BULAN_AKTIF = 5          # bulan dihitung "aktif" untuk suatu topik jika memuat >= 5 unggahan
BATAS_TERPUSAT = 0.40        # topik "terpusat" jika >= 40% unggahannya jatuh di satu bulan
BATAS_PERSISTEN = 18         # topik "persisten" jika aktif pada >= 18 dari 22 bulan

WARNA = {'teks': '#191919', 'teks2': '#666666', 'grid': '#e7e7e7', 'sumbu': '#c2c2c2'}
KATEGORIKAL = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']
RELEVANSI = [('kendala', 'Kendala', '#257de0'), ('campuran', 'Campuran', '#f47230'),
             ('konteks_umum', 'Konteks umum', '#00b894'), ('di_luar_topik', 'Di luar topik', '#f2a600'),
             ('outlier', 'Outlier (−1)', '#c2c2c2')]


def cari(nama, kandidat):
    for folder in kandidat:
        p = Path(folder).expanduser() / nama
        if p.exists():
            return p
    raise FileNotFoundError(f'{nama} tidak ditemukan. Beri path lewat argumen, contoh --posts ~/Downloads/{nama}')


def argumen():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--posts', type=Path, default=os.environ.get('MBG_PREP'))
    ap.add_argument('--dokumen', type=Path)
    ap.add_argument('--label', type=Path, default=ROOT / 'output_BERTopic' / 'ringkasan_topik_mbg.csv')
    a, _ = ap.parse_known_args()   # parse_known_args agar aman saat dijalankan di Jupyter
    lokasi = [ROOT / 'preprocessing' / 'output', ROOT / 'data' / 'topik', ROOT / 'data', '~/Downloads', '.']
    a.posts = Path(a.posts).expanduser() if a.posts else cari('posts_preprocessed.jsonl', lokasi)
    a.dokumen = Path(a.dokumen).expanduser() if a.dokumen else cari('dokumen_bertopik.csv', lokasi)
    return a


def gaya(ax):
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['left', 'bottom']].set_color(WARNA['sumbu'])
    ax.tick_params(colors=WARNA['teks2'], labelsize=8)
    ax.grid(axis='y', color=WARNA['grid'], linewidth=0.6)
    ax.set_axisbelow(True)


BLN = ['Jan', 'Feb', 'Mar', 'Apr', 'Mei', 'Jun', 'Jul', 'Agu', 'Sep', 'Okt', 'Nov', 'Des']


def label_bulan(periode):
    nama = ['Jan', 'Feb', 'Mar', 'Apr', 'Mei', 'Jun', 'Jul', 'Agu', 'Sep', 'Okt', 'Nov', 'Des']
    return [f"{nama[int(p[5:7]) - 1]}\n{p[2:4]}" if p.endswith('-01') or i == 0 else nama[int(p[5:7]) - 1]
            for i, p in enumerate(periode)]


# %% [markdown]
# ## 1. Muat data dan gabungkan topik ke tiap unggahan

# %%
args = argumen()
OUT.mkdir(exist_ok=True)
PRIVAT.mkdir(parents=True, exist_ok=True)

posts = pd.read_json(args.posts, lines=True, dtype={'id': str})
dok = pd.read_csv(args.dokumen, usecols=['topic_document_id', 'topic_id'], low_memory=False)
label = pd.read_csv(args.label)
label['relevansi_kendala'] = label['relevansi_kendala'].fillna('outlier')

df = posts.merge(dok, on='topic_document_id', how='left', validate='many_to_one')
assert df['topic_id'].notna().all(), 'Ada unggahan tanpa topik: cek apakah kedua file dari proses yang sama.'
df = df.merge(label[['topic_id', 'label', 'relevansi_kendala']], on='topic_id', how='left', validate='many_to_one')

df['created_at'] = pd.to_datetime(df['created_at'], utc=True)
df['bulan'] = df['created_at'].dt.strftime('%Y-%m')
df['minggu'] = df['created_at'].dt.tz_localize(None).dt.to_period('W-SUN').dt.start_time  # Senin awal minggu
df['kendala'] = df['relevansi_kendala'].eq('kendala')

TOPIK_K = (label.loc[label.relevansi_kendala.eq('kendala')]
           .sort_values('dokumen_unik', ascending=False)['topic_id'].tolist())
NAMA = label.set_index('topic_id')['label'].to_dict()
BULAN = sorted(df['bulan'].unique())

print(f'Unggahan: {len(df):,} | dokumen unik: {df.topic_document_id.nunique():,} | '
      f'rentang: {df.created_at.min()} s.d. {df.created_at.max()} | bulan: {len(BULAN)}')
print(f'Topik kendala ({len(TOPIK_K)}): {TOPIK_K}')
print(f'Unggahan pada topik kendala: {df.kendala.sum():,} ({df.kendala.mean():.1%})')

# %% [markdown]
# ## 2. Volume dan proporsi per bulan menurut kelompok relevansi
#
# Volume dilaporkan apa adanya, tetapi ditafsirkan sebagai cakupan pengambilan.
# Proporsi kendala dihitung dengan penyebut seluruh unggahan pada bulan itu (termasuk outlier).

# %%
per_bulan = (pd.crosstab(df['bulan'], df['relevansi_kendala'])
             .reindex(columns=[k for k, _, _ in RELEVANSI], fill_value=0))
per_bulan['total'] = per_bulan.sum(axis=1)
per_bulan['month_wide'] = df[df.pull_batch.eq('month_wide')].groupby('bulan').size()
per_bulan['slot_sample'] = df[df.pull_batch.eq('slot_sample')].groupby('bulan').size().reindex(BULAN, fill_value=0)
per_bulan['proporsi_kendala_pct'] = (per_bulan['kendala'] / per_bulan['total'] * 100).round(2)
per_bulan.to_csv(OUT / 'volume_proporsi_bulanan.csv', index_label='bulan')
print(per_bulan[['total', 'kendala', 'proporsi_kendala_pct']].to_string())

# %% Gambar 1: komposisi relevansi per bulan (stacked bar 100%)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'text.color': WARNA['teks'],
                     'axes.labelcolor': WARNA['teks2'], 'savefig.dpi': 300})

komposisi = per_bulan[[k for k, _, _ in RELEVANSI]].div(per_bulan['total'], axis=0) * 100
fig, ax = plt.subplots(figsize=(7.2, 3.4))
bawah = np.zeros(len(BULAN))
x = np.arange(len(BULAN))
for kode, nama, warna in RELEVANSI:
    ax.bar(x, komposisi[kode], bottom=bawah, color=warna, width=0.78, label=nama,
           edgecolor='white', linewidth=1.0)
    bawah += komposisi[kode].values
for i, v in enumerate(komposisi['kendala']):
    if v >= 30:
        ax.text(i, v / 2, f'{v:.0f}', ha='center', va='center', fontsize=7, color='white')
ax.set_xticks(x, label_bulan(BULAN))
ax.set_ylim(0, 100)
ax.set_ylabel('% unggahan pada bulan itu')
gaya(ax)
ax.legend(ncol=5, fontsize=7.5, frameon=False, loc='lower center', bbox_to_anchor=(0.5, 1.0),
          handlelength=1, columnspacing=1.2)
fig.tight_layout()
fig.savefig(OUT / 'gambar1_komposisi_relevansi_bulanan.png', bbox_inches='tight')
plt.close(fig)

# %% [markdown]
# ## 3. Proporsi tiap topik kendala per bulan

# %%
jumlah_tb = pd.crosstab(df['bulan'], df['topic_id']).reindex(index=BULAN, columns=TOPIK_K, fill_value=0)
prop_tb = jumlah_tb.div(per_bulan['total'], axis=0) * 100
jumlah_tb.to_csv(OUT / 'jumlah_topik_kendala_bulanan.csv', index_label='bulan')
prop_tb.round(3).to_csv(OUT / 'proporsi_topik_kendala_bulanan.csv', index_label='bulan')

# Komposisi di dalam kendala saja: topik mana yang mendominasi pembicaraan kendala tiap bulan
dalam_kendala = jumlah_tb.div(jumlah_tb.sum(axis=1), axis=0) * 100
dominan = pd.DataFrame({'topik_dominan': dalam_kendala.idxmax(axis=1).map(NAMA),
                        'topic_id': dalam_kendala.idxmax(axis=1),
                        'pct_dari_unggahan_kendala': dalam_kendala.max(axis=1).round(1)})
dominan.to_csv(OUT / 'topik_dominan_per_bulan.csv', index_label='bulan')
print(dominan.to_string())

# %% Gambar 2: heatmap proporsi topik kendala per bulan
from matplotlib.colors import LinearSegmentedColormap

biru = LinearSegmentedColormap.from_list('biru', ['#ffffff', '#cce3fd', '#84b9f3', '#338ced', '#1b64be', '#0e3d7e'])
fig, ax = plt.subplots(figsize=(7.2, 4.6))
nilai = prop_tb.T.values
skala = 15  # warna jenuh di 15%; nilai di atasnya tetap ditulis angkanya
im = ax.imshow(np.minimum(nilai, skala), aspect='auto', cmap=biru, vmin=0, vmax=skala)
for (r, c), v in np.ndenumerate(nilai):
    if v >= 2:
        ax.text(c, r, f'{v:.0f}', ha='center', va='center', fontsize=6.5,
                color='white' if v >= 7 else WARNA['teks'])
ax.set_xticks(np.arange(len(BULAN)), [b.replace('\n', ' ') for b in label_bulan(BULAN)], fontsize=6.5, rotation=90)
ax.set_yticks(np.arange(len(TOPIK_K)), [f'{t}  {NAMA[t]}' for t in TOPIK_K], fontsize=7)
ax.tick_params(length=0, colors=WARNA['teks2'])
for s in ax.spines.values():
    s.set_visible(False)
cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
cb.set_label('% unggahan pada bulan itu (warna jenuh ≥15%)', fontsize=7, color=WARNA['teks2'])
cb.ax.tick_params(labelsize=7, colors=WARNA['teks2'])
cb.outline.set_visible(False)
fig.tight_layout()
fig.savefig(OUT / 'gambar2_heatmap_topik_kendala_bulanan.png', bbox_inches='tight')
plt.close(fig)

# %% Gambar 3: garis proporsi bulanan lima topik kendala terbesar
LIMA = TOPIK_K[:5]
fig, ax = plt.subplots(figsize=(7.2, 3.4))
for i, t in enumerate(LIMA):
    y = prop_tb[t].values
    ax.plot(x, y, color=KATEGORIKAL[i], linewidth=1.8, marker='o', markersize=3, label=f'{t}  {NAMA[t]}')
    puncak = int(np.argmax(y))
    ax.annotate(f'{y[puncak]:.1f}%', (puncak, y[puncak]), textcoords='offset points', xytext=(0, 5),
                ha='center', fontsize=7, color=WARNA['teks'])
ax.set_xticks(x, label_bulan(BULAN))
ax.set_ylabel('% unggahan pada bulan itu')
ax.set_ylim(0, None)
gaya(ax)
ax.legend(fontsize=7, frameon=False, ncol=2, loc='upper center', bbox_to_anchor=(0.5, -0.22))
fig.tight_layout()
fig.savefig(OUT / 'gambar3_garis_lima_topik_kendala.png', bbox_inches='tight')
plt.close(fig)

# %% [markdown]
# ## 4. Pola sebaran waktu tiap topik kendala
#
# Aturan klasifikasi (urutan pengecekan):
# 1. **terpusat**: >= 40% unggahan topik jatuh pada satu bulan;
# 2. **berulang**: memiliki >= 2 episode lonjakan (lihat bagian 5) pada bulan yang berbeda;
# 3. **persisten**: aktif (>= 5 unggahan) pada >= 18 dari 22 bulan;
# 4. selain itu **tersebar rendah**.

# %%
minggu_total = df.groupby('minggu').size()
jumlah_tm = pd.crosstab(df['minggu'], df['topic_id']).reindex(columns=TOPIK_K, fill_value=0)
prop_tm = jumlah_tm.div(minggu_total, axis=0) * 100
prop_tm.round(3).to_csv(OUT / 'proporsi_topik_kendala_mingguan.csv', index_label='minggu_mulai')

episode = []
for t in TOPIK_K:
    dasar = jumlah_tm[t].sum() / len(df) * 100
    tanda = (jumlah_tm[t] >= MIN_UNGGAHAN_LONJAKAN) & (prop_tm[t] >= KELIPATAN_LONJAKAN * dasar)
    minggu_list = list(prop_tm.index)
    grup, sebelumnya = [], None
    for w in prop_tm.index[tanda]:
        pos = minggu_list.index(w)
        if sebelumnya is not None and pos == sebelumnya + 1:
            grup[-1].append(w)
        else:
            grup.append([w])
        sebelumnya = pos
    for g in grup:
        awal, akhir = minggu_list.index(g[0]), minggu_list.index(g[-1])
        pk = prop_tm.loc[g, t].idxmax()
        sebelum = prop_tm[t].iloc[max(0, awal - JENDELA_MINGGU):awal]
        sesudah = prop_tm[t].iloc[akhir + 1:akhir + 1 + JENDELA_MINGGU]
        sesudah2 = prop_tm[t].iloc[akhir + 1 + JENDELA_MINGGU:akhir + 1 + 2 * JENDELA_MINGGU]
        episode.append({
            'topic_id': t, 'label': NAMA[t], 'minggu_mulai': g[0].date(), 'minggu_puncak': pk.date(),
            'lama_minggu': len(g), 'unggahan_episode': int(jumlah_tm.loc[g, t].sum()),
            'proporsi_dasar_pct': round(dasar, 2),
            'rerata_4mg_sebelum_pct': round(sebelum.mean(), 2) if len(sebelum) else np.nan,
            'proporsi_puncak_pct': round(prop_tm.loc[pk, t], 2),
            'rerata_4mg_sesudah_pct': round(sesudah.mean(), 2) if len(sesudah) else np.nan,
            'rerata_mg_5_8_sesudah_pct': round(sesudah2.mean(), 2) if len(sesudah2) else np.nan,
        })
episode = pd.DataFrame(episode).sort_values(['minggu_mulai'])
episode.to_csv(OUT / 'episode_lonjakan_mingguan.csv', index=False)
print(episode.to_string(index=False))

pola = []
for t in TOPIK_K:
    s = jumlah_tb[t]
    n_ep = episode.loc[episode.topic_id.eq(t), 'minggu_puncak'].map(lambda d: str(d)[:7]).nunique()
    pct_puncak = s.max() / s.sum()
    aktif = int((s >= MIN_BULAN_AKTIF).sum())
    if pct_puncak >= BATAS_TERPUSAT:
        jenis = 'terpusat'
    elif n_ep >= 2:
        jenis = 'berulang'
    elif aktif >= BATAS_PERSISTEN:
        jenis = 'persisten'
    else:
        jenis = 'tersebar rendah'
    pola.append({'topic_id': t, 'label': NAMA[t], 'unggahan': int(s.sum()), 'bulan_aktif': aktif,
                 'bulan_puncak_jumlah': s.idxmax(), 'pct_unggahan_di_bulan_puncak': round(pct_puncak * 100, 1),
                 'jumlah_episode_lonjakan': int((episode.topic_id == t).sum()),
                 'bulan_berbeda_dengan_lonjakan': int(n_ep), 'pola': jenis})
pola = pd.DataFrame(pola)
pola.to_csv(OUT / 'pola_sebaran_topik_kendala.csv', index=False)
print(pola.to_string(index=False))

# %% [markdown]
# ## 5. Lonjakan: perbandingan sebelum dan sesudah
#
# Untuk setiap episode lonjakan terbesar per topik, proporsi mingguan diplot dari 4 minggu
# sebelum hingga 8 minggu sesudah minggu puncak. Contoh unggahan asli dengan likes tertinggi
# pada minggu puncak disimpan ke data/temporal/ (di-gitignore) untuk dibaca tim, sehingga
# peristiwa yang dibicarakan dikenali dari isi unggahan, bukan dari asumsi.

# %%
utama = (episode.sort_values('unggahan_episode', ascending=False)
         .drop_duplicates('topic_id').head(6).sort_values('minggu_puncak'))
contoh = []
for _, e in episode.iterrows():
    pk = pd.Timestamp(e.minggu_puncak)
    x_ = df[(df.topic_id == e.topic_id) & (df.minggu == pk) & df.type.eq('original')]
    x_ = x_.sort_values('likes', ascending=False).drop_duplicates('topic_document_id').head(5)
    for _, r in x_.iterrows():
        contoh.append({'topic_id': e.topic_id, 'minggu_puncak': e.minggu_puncak,
                       'tanggal': r.created_at.date(), 'likes': r.likes, 'teks': r.text_embed})
pd.DataFrame(contoh).to_csv(PRIVAT / 'contoh_unggahan_puncak.csv', index=False)

fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.8), sharex=True)
minggu_list = list(prop_tm.index)
for ax, (_, e) in zip(axes.flat, utama.iterrows()):
    pos = minggu_list.index(pd.Timestamp(e.minggu_puncak))
    rel = np.arange(-JENDELA_MINGGU, 2 * JENDELA_MINGGU + 1)
    idx = [pos + r for r in rel if 0 <= pos + r < len(minggu_list)]
    rr = [i - pos for i in idx]
    y = prop_tm[e.topic_id].iloc[idx].values
    ax.bar(rr, y, color=['#257de0' if r == 0 else '#9dc8f7' for r in rr], width=0.8)
    ax.axhline(e.proporsi_dasar_pct, color=WARNA['teks2'], linewidth=0.8, linestyle='--')
    tgl = pd.Timestamp(e.minggu_puncak)
    judul = textwrap.fill(f'Topik {e.topic_id}: {NAMA[e.topic_id]}', 34)
    ax.set_title(f'{judul}\npuncak: minggu {tgl.day} {BLN[tgl.month - 1]} {tgl.year}',
                 fontsize=6.5, color=WARNA['teks'], loc='left')
    ax.set_xticks([-4, 0, 4, 8])
    gaya(ax)
for ax in axes[-1]:
    ax.set_xlabel('minggu relatif terhadap puncak', fontsize=7)
for ax in axes[:, 0]:
    ax.set_ylabel('% unggahan minggu itu', fontsize=7)
for ax in axes.flat[len(utama):]:
    ax.axis('off')
fig.tight_layout()
fig.savefig(OUT / 'gambar4_sebelum_sesudah_lonjakan.png', bbox_inches='tight')
plt.close(fig)

# %% [markdown]
# ## 6. Perbandingan 2025 dan 2026 serta uji asosiasi topik dan bulan
#
# Periode Januari sampai Oktober dibandingkan agar jumlah bulannya sama (10 bulan per tahun).
# Uji dua proporsi dengan koreksi Holm untuk 13 topik. Uji chi-square memakai unggahan kendala
# saja (topik x bulan) untuk melihat apakah komposisi kendala berubah antarbulan; besarnya
# diukur dengan Cramer's V karena n besar membuat p-value hampir selalu kecil.

# %%
from scipy.stats import chi2_contingency, norm, spearmanr

df['tahun'] = df['created_at'].dt.year
jan_okt = df[df['created_at'].dt.month <= 10]
n25, n26 = (jan_okt.tahun == 2025).sum(), (jan_okt.tahun == 2026).sum()
baris = []
for t in TOPIK_K + ['semua_kendala']:
    hit = jan_okt.kendala if t == 'semua_kendala' else jan_okt.topic_id.eq(t)
    a, b = hit[jan_okt.tahun == 2025].sum(), hit[jan_okt.tahun == 2026].sum()
    p1, p2 = a / n25, b / n26
    pg = (a + b) / (n25 + n26)
    z = (p2 - p1) / np.sqrt(pg * (1 - pg) * (1 / n25 + 1 / n26))
    rho, prho = spearmanr(np.arange(len(BULAN)),
                          per_bulan['proporsi_kendala_pct'] if t == 'semua_kendala' else prop_tb[t])
    baris.append({'topic_id': t, 'label': 'Semua topik kendala' if t == 'semua_kendala' else NAMA[t],
                  'pct_2025_jan_okt': round(p1 * 100, 2), 'pct_2026_jan_okt': round(p2 * 100, 2),
                  'selisih_poin_persen': round((p2 - p1) * 100, 2), 'z': round(z, 2),
                  'p': 2 * norm.sf(abs(z)), 'spearman_tren_bulanan': round(rho, 2), 'p_spearman': prho})
tahun = pd.DataFrame(baris)
urut = tahun.iloc[:-1]['p'].sort_values()
holm = pd.Series(np.minimum(1, np.maximum.accumulate((len(urut) - np.arange(len(urut))) * urut.values)),
                 index=urut.index)
tahun['p_holm'] = holm.reindex(tahun.index)
tahun.to_csv(OUT / 'perbandingan_2025_2026.csv', index=False)
print(f'n Jan-Okt 2025 = {n25:,}; n Jan-Okt 2026 = {n26:,}')
print(tahun.drop(columns=['p', 'p_spearman']).to_string(index=False))

kend = df[df.kendala]
tabel = pd.crosstab(kend['topic_id'], kend['bulan'])
chi2, p, dof, _ = chi2_contingency(tabel)
cramer = np.sqrt(chi2 / (tabel.values.sum() * (min(tabel.shape) - 1)))
uji = pd.DataFrame([{'uji': 'chi-square topik kendala x bulan', 'n': int(tabel.values.sum()),
                     'chi2': round(chi2, 1), 'dof': dof, 'p': p, 'cramers_v': round(cramer, 3)}])
uji.to_csv(OUT / 'uji_asosiasi_topik_bulan.csv', index=False)
print(uji.to_string(index=False))

# %% [markdown]
# ## 7. Uji sensitivitas
#
# Deret proporsi kendala bulanan dihitung ulang dengan (a) batch month_wide saja, (b) dokumen unik
# (tanpa unggahan berteks identik), dan (c) penyebut tanpa outlier. Kemiripan pola diukur dengan
# korelasi Spearman terhadap deret utama, dan bulan puncak tiap topik dibandingkan.

# %%
def deret(d, tanpa_outlier=False):
    if tanpa_outlier:
        d = d[d.topic_id.ne(-1)]
    return d.groupby('bulan')['kendala'].mean().reindex(BULAN) * 100

utama_deret = deret(df)
varian = {
    'utama (35.714 unggahan)': utama_deret,
    'batch month_wide saja': deret(df[df.pull_batch.eq('month_wide')]),
    'dokumen unik saja': deret(df.drop_duplicates('topic_document_id')),
    'penyebut tanpa outlier': deret(df, tanpa_outlier=True),
}
sens = pd.DataFrame(varian).round(2)
sens.to_csv(OUT / 'sensitivitas_proporsi_kendala_bulanan.csv', index_label='bulan')
mw = df[df.pull_batch.eq('month_wide')]
puncak_mw = (pd.crosstab(mw.bulan, mw.topic_id).reindex(columns=TOPIK_K, fill_value=0)
             .div(mw.groupby('bulan').size(), axis=0).idxmax())
ringkas = []
for nama, s in varian.items():
    rho, _ = spearmanr(utama_deret, s)
    ringkas.append({'varian': nama, 'spearman_vs_utama': round(rho, 3),
                    'bulan_puncak_kendala': s.idxmax(), 'puncak_pct': round(s.max(), 1)})
ringkas = pd.DataFrame(ringkas)
ringkas.to_csv(OUT / 'sensitivitas_ringkas.csv', index=False)
sama = (puncak_mw == prop_tb.idxmax()).sum()

# Posisi unggahan di dalam bulan (0 = awal bulan, 1 = akhir bulan) pada batch month_wide.
# Jika jendela yang kena batas 300 condong ke akhir bulan, pola mingguan ikut terpengaruh.
mw = mw.assign(posisi=(mw.created_at.dt.day - 1) / mw.created_at.dt.days_in_month)
posisi = mw.groupby('window_capped')['posisi'].agg(['count', 'mean', 'median']).round(3)
posisi.to_csv(OUT / 'posisi_dalam_bulan_month_wide.csv', index_label='window_capped')
print(posisi)
print(ringkas.to_string(index=False))
print(f'Bulan puncak topik sama antara data utama dan month_wide saja: {sama} dari {len(TOPIK_K)} topik')

fig, ax = plt.subplots(figsize=(7.2, 3.0))
for i, (nama, s) in enumerate(varian.items()):
    ax.plot(x, s.values, color=KATEGORIKAL[i], linewidth=2 if i == 0 else 1.4,
            linestyle='-' if i == 0 else '--', label=nama)
ax.set_xticks(x, label_bulan(BULAN))
ax.set_ylabel('% unggahan kendala')
ax.set_ylim(0, None)
gaya(ax)
ax.legend(fontsize=7, frameon=False, ncol=2, loc='upper center', bbox_to_anchor=(0.5, -0.25))
fig.tight_layout()
fig.savefig(OUT / 'gambar5_sensitivitas_proporsi_kendala.png', bbox_inches='tight')
plt.close(fig)
print(f'Selesai. Keluaran ada di {OUT}')
