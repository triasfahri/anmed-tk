"""RQ2 content analysis for MBG tweets on X."""

from __future__ import annotations

import json
import os
import re
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kruskal
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import cohen_kappa_score

POSTS_PATH = Path("preprocessing/output/posts_rq2_rq3.csv")
RAW_PATH = Path("preprocessing/raw_data_MBG.jsonl")
DEFAULT_TOPICS_PATH = Path("outputs/dataset_with_topics.csv")
DEFAULT_LABELS_PATH = Path("outputs/topic_labels.csv")
STOPWORDS_PATH = Path("preprocessing/output/topic_stopwords.txt")
OUTPUT_DIR = Path("outputs/rq2")

STAKEHOLDER_ROLES = [
    "orang_tua",
    "guru",
    "siswa_mahasiswa",
    "pengelola_sppg",
    "tenaga_kesehatan_gizi",
    "media_jurnalis",
    "politisi",
    "unknown",
]

STAKEHOLDER_RULES = {
    "text": {
        "orang_tua": r"\b(?:anak (?:saya|aku|gue|gw|ku)\b|anakku\b|sebagai orang ?tua\b)",
        "guru": r"\b(?:(?:saya|aku|gue|gw) (?:seorang )?guru|sebagai guru|kami (?:para )?guru)\b",
        "siswa_mahasiswa": (
            r"\b(?:sekolahku|sekolah (?:saya|aku|gue|gw)\b|"
            r"(?:saya|aku|gue|gw) (?:masih )?(?:siswa|pelajar|mahasiswa))\b"
        ),
        "pengelola_sppg": (
            # first person only: "relawan/mitra sppg" alone matched news reports (0/10 in v2 check)
            r"(?<!sodara )(?<!saudara )(?<!temen )(?<!teman )\b(?:saya|aku|gue|gw) "
            r"(?:kerja|bekerja|relawan|staf|staff|jadi relawan|mitra|kepala) (?:di |dari )?(?:sppg|dapur)\b"
        ),
    },
    "bio": {
        "guru": r"\bguru\b|\bpengajar\b|\bpendidik\b|\bdosen\b|\bteacher\b|\blecturer\b",
        "orang_tua": (
            r"\b(?:ibu|ayah|bapak) (?:dari )?(?:\d+|satu|dua|tiga|empat|lima) (?:anak|putra|putri)|"
            r"ibu rumah tangga|\bibu-ibu\b|\bibu & istri|seorang (?:suami, )?ayah|\bsuami,? ayah|"
            r"\bayah sambung|\bmom of\b|\bproud mom\b|\bwife (?:&|and) (?:a )?mom|single parent|\bparents?\b"
        ),
        "siswa_mahasiswa": r"\bsiswa\b|\bpelajar\b|\bstudents?\b|\bmahasiswa\b",
        "tenaga_kesehatan_gizi": (
            r"\bdokter\b|\bperawat\b|\bbidan\b|\bnakes\b|ahli gizi|nutrisionis|nutritionist|dietisien|dietitian"
        ),
        "media_jurnalis": r"jurnalis|wartawan|journalist|reporter|redaksi|\bmedia\b|\bnews\b|\bberita\b",
        "politisi": r"politisi|anggota dprd?\b|\bpartai\b|\bcaleg\b",
    },
}

# Phrases removed from the bio before a role's rule is tested. Found by reading every bio that
# matched a rule (v1 rules) plus the 60-post manual check: metaphors, negations, organisations.
BIO_EXCLUDE = {
    "guru": r"guru (?:bangsa|terbaik|spiritual|kehidupan|digugu)|(?:kata|cari terus|abah|teman|profesi) guru",
    "orang_tua": r"",
    "siswa_mahasiswa": (
        r"students? (?:of|at) (?:university of )?life|"
        r"(?:pers|base|ikatan|info|autobase|edukasi|calon|para calon maba,|mantan) mahasiswa|"
        r"mahasiswa (?:atau|dan alumni)|graduated .{0,40}student|helping \w+ students|"
        r"[\d,.+]+ pelajar"
    ),
    "tenaga_kesehatan_gizi": r"bukan dokter|resep dokter|melibatkan ahli gizi",
    "media_jurnalis": (
        r"social media|media sosial|sosial media|(?:cek|stalk|my) media|media lain|"
        r"berita hoa[xk]s?|pembasmi berita|berita kinerja"
    ),
    "politisi": (
        r"(?:bukan|non|anti|tidak mewakili)[\s\-]*(?:\S+\s+){0,3}?(?:partai|politisi)|"
        r"(?:pendukung|simpatisan) .{0,40}partai|(?:percaya|suka kalau) politisi"
    ),
}

# Quoted speech is someone else's words ("anak saya" inside a quote), so strip it before text rules.
_QUOTE_RE = re.compile(r"[\"“”][^\"“”]{0,400}[\"“”]")

_COMPILED_RULES = {
    source: {role: re.compile(pattern) for role, pattern in rules.items()}
    for source, rules in STAKEHOLDER_RULES.items()
}
_COMPILED_EXCLUDE = {role: re.compile(p) for role, p in BIO_EXCLUDE.items() if p}

_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)


def _is_standin_path(path: Path) -> bool:
    s = str(path).lower()
    return "fake" in path.name.lower() or "standin" in path.name.lower() or "/tmp/" in s


def resolve_topic_paths() -> tuple[Path, Path, bool]:
    """Resolve topics and labels CSV paths from env vars or defaults."""
    topics_env = os.environ.get("RQ2_TOPICS")
    labels_env = os.environ.get("RQ2_LABELS")
    topics_path = Path(topics_env) if topics_env else DEFAULT_TOPICS_PATH
    labels_path = Path(labels_env) if labels_env else DEFAULT_LABELS_PATH

    missing = []
    if not topics_path.exists():
        missing.append(
            f"topics file '{topics_path}' (default: {DEFAULT_TOPICS_PATH}, env: RQ2_TOPICS; "
            "expected columns: topic_document_id, Topic)"
        )
    if not labels_path.exists():
        missing.append(
            f"labels file '{labels_path}' (default: {DEFAULT_LABELS_PATH}, env: RQ2_LABELS; "
            "expected columns: Topic, topic_label, is_kendala)"
        )
    if missing:
        raise FileNotFoundError("Missing required topic input(s): " + "; ".join(missing))

    is_provisional = _is_standin_path(topics_path) or _is_standin_path(labels_path)
    return topics_path, labels_path, is_provisional


def _coerce_bool(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)
    mapping = {"true": True, "1": True, "yes": True, "false": False, "0": False, "no": False}
    return series.astype(str).str.strip().str.lower().map(mapping).fillna(False).astype(bool)


def _strip_urls(text: str) -> str:
    cleaned = _URL_RE.sub("", str(text or ""))
    return re.sub(r"\s+", " ", cleaned).strip()


def load_stopwords(path: Path = STOPWORDS_PATH) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_bios(raw_path: Path = RAW_PATH) -> dict[str, str]:
    """Read only id and bio from raw JSONL for in-memory stakeholder detection."""
    bios: dict[str, str] = {}
    with raw_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            bios[str(row["id"])] = str(row.get("bio") or "")
    return bios


def merge_posts_topics(
    posts_df: pd.DataFrame,
    topics_df: pd.DataFrame,
    labels_df: pd.DataFrame,
) -> pd.DataFrame:
    """Left-join posts with topic assignments and labels, filling missing as Outlier (-1)."""
    req_topics = {"topic_document_id", "Topic"}
    if not req_topics.issubset(topics_df.columns):
        raise ValueError(f"Topics table must contain columns {sorted(req_topics)}")
    req_labels = {"Topic", "topic_label", "is_kendala"}
    if not req_labels.issubset(labels_df.columns):
        raise ValueError(f"Labels table must contain columns {sorted(req_labels)}")

    topics_clean = topics_df[["topic_document_id", "Topic"]].drop_duplicates("topic_document_id").copy()
    topics_clean["topic_document_id"] = topics_clean["topic_document_id"].astype(str)

    labels_clean = labels_df[["Topic", "topic_label", "is_kendala"]].drop_duplicates("Topic").copy()
    labels_clean["Topic"] = labels_clean["Topic"].astype(int)
    labels_clean["is_kendala"] = _coerce_bool(labels_clean["is_kendala"])

    merged = posts_df.copy()
    merged["topic_document_id"] = merged["topic_document_id"].fillna("").astype(str)
    merged = merged.merge(topics_clean, on="topic_document_id", how="left", validate="many_to_one")
    merged["Topic"] = merged["Topic"].fillna(-1).astype(int)

    merged = merged.merge(labels_clean, on="Topic", how="left", validate="many_to_one")
    merged.loc[merged["Topic"] == -1, "topic_label"] = "Outlier"
    merged.loc[merged["Topic"] == -1, "is_kendala"] = False

    missing_lbl = merged["topic_label"].isna()
    if missing_lbl.any():
        merged.loc[missing_lbl, "topic_label"] = "Topic " + merged.loc[missing_lbl, "Topic"].astype(str)
    merged["is_kendala"] = _coerce_bool(merged["is_kendala"])

    for col in ("likes", "retweets", "replies", "quotes"):
        merged[col] = pd.to_numeric(merged[col], errors="coerce").fillna(0)
    merged["engagement"] = merged["likes"] + merged["retweets"] + merged["replies"] + merged["quotes"]
    return merged


def load_and_merge_data() -> tuple[pd.DataFrame, bool, list[str]]:
    """Load posts, topics, labels, stopwords; merge and print coverage summary."""
    topics_path, labels_path, is_provisional = resolve_topic_paths()
    if is_provisional:
        print("=" * 72)
        print("PROVISIONAL: stand-in topics (not final BERTopic output)")
        print(f"  topics: {topics_path}")
        print(f"  labels: {labels_path}")
        print("=" * 72)

    posts_df = pd.read_csv(
        POSTS_PATH,
        dtype={"id": str, "parent_id": str, "topic_document_id": str},
    )
    topics_df = pd.read_csv(topics_path, dtype={"topic_document_id": str})
    if "Topic" not in topics_df and "topic_id" in topics_df:  # topik_mbg.py's dokumen_bertopik.csv
        topics_df = topics_df.rename(columns={"topic_id": "Topic"})
    labels_df = pd.read_csv(labels_path)
    stopwords = load_stopwords()

    df = merge_posts_topics(posts_df, topics_df, labels_df)
    total = len(df)
    n_outlier = int((df["Topic"] == -1).sum())
    pct_outlier = 100.0 * n_outlier / total if total else 0.0
    print(f"Merge coverage: {total:,} posts | outlier (-1): {n_outlier:,} ({pct_outlier:.2f}%)")
    cov = (
        df.groupby(["Topic", "topic_label", "is_kendala"], dropna=False)
        .size()
        .reset_index(name="n_posts")
        .sort_values("Topic")
    )
    cov["share_%"] = (100.0 * cov["n_posts"] / total).round(2)
    print(cov.to_string(index=False))
    return df, is_provisional, stopwords


def compute_topic_characteristics(
    df: pd.DataFrame,
    stopwords: list[str],
    out_dir: Path = OUTPUT_DIR,
) -> pd.DataFrame:
    """Compute per-topic volume, composition, engagement stats, and c-TF-IDF terms/bigrams."""
    out_dir.mkdir(parents=True, exist_ok=True)
    total_posts = len(df)

    grouped = list(df.groupby(["Topic", "topic_label", "is_kendala"], sort=True))
    topic_docs = [" ".join(g["text_topic"].fillna("").astype(str)) for _, g in grouped]

    min_df = 2 if len(topic_docs) >= 2 else 1
    vectorizer = TfidfVectorizer(
        stop_words=stopwords,
        ngram_range=(1, 2),
        min_df=min_df,
        sublinear_tf=True,
    )
    tfidf_mat = vectorizer.fit_transform(topic_docs)
    feature_names = np.array(vectorizer.get_feature_names_out())
    is_bigram = np.array([" " in term for term in feature_names])

    rows = []
    for idx, ((topic, label, is_kendala), g) in enumerate(grouped):
        n_posts = len(g)
        types = g["type"].value_counts()
        mw = g.loc[g["pull_batch"] == "month_wide", "engagement"]
        ss = g.loc[g["pull_batch"] == "slot_sample", "engagement"]

        scores = tfidf_mat[idx].toarray().ravel()
        pos_idx = np.where(scores > 0)[0]
        top_term_idx = pos_idx[np.argsort(scores[pos_idx])[::-1][:8]]
        top_terms = ", ".join(feature_names[top_term_idx])

        bigram_pos = pos_idx[is_bigram[pos_idx]]
        top_bi_idx = bigram_pos[np.argsort(scores[bigram_pos])[::-1][:5]]
        top_bigrams = ", ".join(feature_names[top_bi_idx])

        rows.append(
            {
                "Topic": topic,
                "topic_label": label,
                "is_kendala": bool(is_kendala),
                "n_posts": n_posts,
                "share_%": round(100.0 * n_posts / total_posts, 2) if total_posts else 0.0,
                "n_unique_users": int(g["user_hash"].nunique()),
                "pct_original": round(100.0 * types.get("original", 0) / n_posts, 2),
                "pct_reply": round(100.0 * types.get("reply", 0) / n_posts, 2),
                "pct_quote": round(100.0 * types.get("quote", 0) / n_posts, 2),
                "mean_likes": round(float(g["likes"].mean()), 2),
                "median_likes": round(float(g["likes"].median()), 2),
                "mean_retweets": round(float(g["retweets"].mean()), 2),
                "median_retweets": round(float(g["retweets"].median()), 2),
                "mean_replies": round(float(g["replies"].mean()), 2),
                "median_replies": round(float(g["replies"].median()), 2),
                "mean_quotes": round(float(g["quotes"].mean()), 2),
                "median_quotes": round(float(g["quotes"].median()), 2),
                "mean_engagement": round(float(g["engagement"].mean()), 2),
                "median_engagement": round(float(g["engagement"].median()), 2),
                "median_engagement_month_wide": round(float(mw.median()), 2) if len(mw) else np.nan,
                "median_engagement_slot_sample": round(float(ss.median()), 2) if len(ss) else np.nan,
                "top_terms": top_terms,
                "top_bigrams": top_bigrams,
            }
        )

    chars_df = pd.DataFrame(rows)
    chars_df.to_csv(out_dir / "topic_characteristics.csv", index=False)
    return chars_df


def analyze_engagement(
    df: pd.DataFrame,
    chars_df: pd.DataFrame,
    out_dir: Path = OUTPUT_DIR,
    is_provisional: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute batch-stratified engagement stats, Kruskal-Wallis tests, and figures."""
    out_dir.mkdir(parents=True, exist_ok=True)
    title_prefix = "[PROVISIONAL: stand-in topics] " if is_provisional else ""

    by_batch = (
        df.groupby(["Topic", "topic_label", "is_kendala", "pull_batch"], sort=True)["engagement"]
        .agg(
            n="count",
            median="median",
            mean="mean",
            p90=lambda s: float(np.percentile(s, 90)),
        )
        .reset_index()
    )
    by_batch["mean"] = by_batch["mean"].round(2)
    by_batch["p90"] = by_batch["p90"].round(2)
    by_batch.to_csv(out_dir / "engagement_by_batch.csv", index=False)

    kendala_df = df[df["is_kendala"]].copy()
    test_rows = []
    for batch in sorted(df["pull_batch"].dropna().unique()):
        sub = kendala_df[kendala_df["pull_batch"] == batch]
        groups = [np.log1p(g["engagement"].to_numpy()) for _, g in sub.groupby("Topic") if len(g) > 0]
        k = len(groups)
        n = sum(len(g) for g in groups)
        if k >= 2 and n > k:
            h_stat, p_val = kruskal(*groups)
            eps_sq = (h_stat - k + 1) / (n - k)
        else:
            h_stat, p_val, eps_sq = np.nan, np.nan, np.nan
        test_rows.append(
            {
                "pull_batch": batch,
                "H": round(float(h_stat), 4) if pd.notna(h_stat) else np.nan,
                "p": float(p_val) if pd.notna(p_val) else np.nan,
                "n": int(n),
                "k_topics": int(k),
                "epsilon_squared": round(float(eps_sq), 6) if pd.notna(eps_sq) else np.nan,
            }
        )
    tests_df = pd.DataFrame(test_rows)
    tests_df.to_csv(out_dir / "engagement_tests.csv", index=False)

    # Figure 1: Side-by-side boxplot (log scale) for kendala topics per batch
    kendala_topics = (
        kendala_df[["Topic", "topic_label"]].drop_duplicates().sort_values("Topic")
    )
    if len(kendala_topics):
        n_topics = len(kendala_topics)
        fig, ax = plt.subplots(figsize=(max(9, n_topics * 1.4), 5.5))
        batches = ["month_wide", "slot_sample"]
        colors = {"month_wide": "#4c72b0", "slot_sample": "#dd8452"}
        offsets = {"month_wide": -0.18, "slot_sample": 0.18}

        for batch in batches:
            positions = np.arange(n_topics) + offsets[batch]
            data = [
                kendala_df.loc[
                    (kendala_df["Topic"] == t) & (kendala_df["pull_batch"] == batch),
                    "engagement",
                ].to_numpy()
                + 1.0
                for t in kendala_topics["Topic"]
            ]
            bp = ax.boxplot(
                data,
                positions=positions,
                widths=0.32,
                patch_artist=True,
                showfliers=False,
                medianprops={"color": "black", "linewidth": 1.4},
            )
            for patch in bp["boxes"]:
                patch.set_facecolor(colors[batch])
                patch.set_alpha(0.75)
            ax.plot([], [], color=colors[batch], linewidth=8, alpha=0.75, label=batch)

        ax.set_yscale("log")
        ax.set_xticks(np.arange(n_topics))
        ax.set_xticklabels(
            [textwrap.fill(f"T{t}: {lbl}", 18) for t, lbl in zip(kendala_topics["Topic"], kendala_topics["topic_label"])],
            rotation=0,
            ha="center",
            fontsize=8,
        )
        ax.set_ylabel("Engagement + 1 (log scale)")
        ax.set_title(f"{title_prefix}Distribusi Engagement Topik Kendala per Batch")
        ax.legend(title="pull_batch")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        fig.tight_layout()
        fig.savefig(out_dir / "fig_engagement_box.png", dpi=150)
        plt.close(fig)

    # Figure 2: Volume (share_%) vs Median Engagement (slot_sample) for kendala topics
    k_chars = chars_df[chars_df["is_kendala"]].dropna(subset=["median_engagement_slot_sample"]).copy()
    if len(k_chars):
        k_chars = k_chars.sort_values(["share_%", "median_engagement_slot_sample", "Topic"]).reset_index(drop=True)
        fig, ax = plt.subplots(figsize=(13.0, 5.5))
        ax.scatter(
            k_chars["share_%"],
            k_chars["median_engagement_slot_sample"],
            s=85,
            color="#2b5c8f",
            alpha=0.85,
        )
        for _, row in k_chars.iterrows():
            ax.annotate(f"T{int(row['Topic'])}", (row["share_%"], row["median_engagement_slot_sample"]),
                        textcoords="offset points", xytext=(5, 4), fontsize=8)
        key = "\n".join(f"T{int(r.Topic)}: {r.topic_label}" for r in k_chars.sort_values("Topic").itertuples())
        ax.text(1.02, 1.0, key, transform=ax.transAxes, va="top", fontsize=7.5)
        y_span = max(float(k_chars["median_engagement_slot_sample"].max() - k_chars["median_engagement_slot_sample"].min()), 1.0)
        ax.set_xlim(left=0, right=float(k_chars["share_%"].max()) * 1.18)
        y_min, y_max = float(k_chars["median_engagement_slot_sample"].min()), float(k_chars["median_engagement_slot_sample"].max())
        ax.set_ylim(bottom=max(0.0, y_min - 0.12 * y_span), top=y_max + 0.15 * y_span)
        ax.set_xlabel("Share of Total Posts (%)")
        ax.set_ylabel("Median Engagement (slot_sample)")
        ax.set_title(f"{title_prefix}Volume vs Median Engagement (slot_sample) — Topik Kendala")
        ax.grid(True, linestyle="--", alpha=0.4)
        fig.tight_layout()
        fig.savefig(out_dir / "fig_volume_vs_engagement.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    return by_batch, tests_df


def classify_stakeholder_row(text: str, bio: str) -> tuple[str, str]:
    """Classify a single post using text self-ID first, then bio rules."""
    text_l = _QUOTE_RE.sub(" ", str(text or "").lower())
    for role, pattern in _COMPILED_RULES["text"].items():
        if pattern.search(text_l):
            return role, "text"

    bio_l = str(bio or "").lower()
    for role, pattern in _COMPILED_RULES["bio"].items():
        excl = _COMPILED_EXCLUDE.get(role)
        if pattern.search(excl.sub(" ", bio_l) if excl else bio_l):
            return role, "bio"

    return "unknown", "none"


def classify_stakeholders(df: pd.DataFrame, bios: dict[str, str]) -> pd.DataFrame:
    """Attach stakeholder_role and stakeholder_rule_source without storing bio."""
    roles = []
    sources = []
    for pid, text in zip(df["id"].astype(str), df["text"].fillna("")):
        role, src = classify_stakeholder_row(text, bios.get(pid, ""))
        roles.append(role)
        sources.append(src)
    out = df.copy()
    out["stakeholder_role"] = roles
    out["stakeholder_rule_source"] = sources
    return out


def analyze_stakeholders(
    df: pd.DataFrame,
    out_dir: Path = OUTPUT_DIR,
    is_provisional: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summarize stakeholder distribution by topic, plot heatmap, and export check sample."""
    out_dir.mkdir(parents=True, exist_ok=True)
    title_prefix = "[PROVISIONAL: stand-in topics] " if is_provisional else ""

    total = len(df)
    identified_mask = df["stakeholder_role"] != "unknown"
    n_identified = int(identified_mask.sum())
    id_rate = 100.0 * n_identified / total if total else 0.0
    n_text = int((df["stakeholder_rule_source"] == "text").sum())
    n_bio = int((df["stakeholder_rule_source"] == "bio").sum())
    print(
        f"Stakeholder identification rate: {n_identified:,}/{total:,} ({id_rate:.2f}%) "
        f"[text={n_text:,}, bio={n_bio:,}]"
    )
    print("Role counts:", df["stakeholder_role"].value_counts().to_dict())

    counts = pd.crosstab(df["Topic"], df["stakeholder_role"])
    for role in STAKEHOLDER_ROLES:
        if role not in counts.columns:
            counts[role] = 0
    counts = counts[STAKEHOLDER_ROLES]

    meta = (
        df[["Topic", "topic_label", "is_kendala"]]
        .drop_duplicates("Topic")
        .sort_values("Topic")
        .set_index("Topic")
    )
    result = meta.copy()
    result["n_posts"] = counts.sum(axis=1)
    result["n_identified"] = result["n_posts"] - counts["unknown"]
    for role in STAKEHOLDER_ROLES:
        result[f"n_{role}"] = counts[role]
    for role in STAKEHOLDER_ROLES:
        result[f"pct_{role}"] = (100.0 * counts[role] / result["n_posts"]).round(2)
    result = result.reset_index()
    result.to_csv(out_dir / "stakeholder_by_topic.csv", index=False)

    # Heatmap: kendala topics only, unknown excluded, row % of identified roles, annotate with n
    id_roles = [r for r in STAKEHOLDER_ROLES if r != "unknown"]
    k_res = result[result["is_kendala"]].copy()
    id_roles = [r for r in id_roles if k_res[f"n_{r}"].sum() > 0]  # e.g. pengelola_sppg has no posts
    if len(k_res):
        n_mat = k_res[[f"n_{r}" for r in id_roles]].to_numpy(dtype=float)
        denom = np.where(k_res["n_identified"].to_numpy(dtype=float)[:, None] > 0, k_res["n_identified"].to_numpy(dtype=float)[:, None], 1.0)
        pct_mat = 100.0 * n_mat / denom

        fig, ax = plt.subplots(figsize=(10, max(4.5, len(k_res) * 0.65)))
        im = ax.imshow(pct_mat, aspect="auto", cmap="YlGnBu", vmin=0, vmax=max(100.0, float(pct_mat.max())))
        ax.set_xticks(np.arange(len(id_roles)))
        ax.set_xticklabels(id_roles, rotation=25, ha="right", fontsize=9)
        ax.set_yticks(np.arange(len(k_res)))
        ax.set_yticklabels(
            [f"T{int(t)}: {lbl}" for t, lbl in zip(k_res["Topic"], k_res["topic_label"])],
            fontsize=9,
        )
        thresh = pct_mat.max() * 0.55 if pct_mat.size else 50.0
        for i in range(pct_mat.shape[0]):
            for j in range(pct_mat.shape[1]):
                val_n = int(n_mat[i, j])
                val_p = pct_mat[i, j]
                color = "white" if val_p > thresh else "black"
                ax.text(j, i, f"{val_p:.1f}%\n(n={val_n})", ha="center", va="center", color=color, fontsize=8)

        cbar = fig.colorbar(im, ax=ax)
        cbar.set_label("Row % of Identified Roles")
        ax.set_title(f"{title_prefix}Proporsi Stakeholder Teridentifikasi per Topik Kendala")
        fig.tight_layout()
        fig.savefig(out_dir / "fig_stakeholder_heatmap.png", dpi=150)
        plt.close(fig)

    identified_df = df[identified_mask]
    sample_n = min(60, len(identified_df))
    check_sample = (
        identified_df.sample(n=sample_n, random_state=42)[
            ["id", "stakeholder_role", "stakeholder_rule_source", "text"]
        ]
        .rename(columns={"stakeholder_role": "role", "stakeholder_rule_source": "rule_source"})
    )
    check_sample.to_csv(out_dir / "stakeholder_check_sample.csv", index=False)
    return result, check_sample


def build_representative_posts(df: pd.DataFrame, out_dir: Path = OUTPUT_DIR) -> pd.DataFrame:
    """Select top 5 slot_sample originals, top 5 month_wide originals, and 5 random posts per topic."""
    out_dir.mkdir(parents=True, exist_ok=True)
    parts = []
    for (topic, label, is_kendala), g in df.groupby(["Topic", "topic_label", "is_kendala"], sort=True):
        orig = g[g["type"] == "original"]
        top_ss = (
            orig[orig["pull_batch"] == "slot_sample"]
            .sort_values(["engagement", "created_at", "id"], ascending=[False, True, True])
            .head(5)
            .assign(selection="top_slot_sample")
        )
        top_mw = (
            orig[orig["pull_batch"] == "month_wide"]
            .sort_values(["engagement", "created_at", "id"], ascending=[False, True, True])
            .head(5)
            .assign(selection="top_month_wide")
        )
        rand_5 = g.sample(n=min(5, len(g)), random_state=42).assign(selection="random")

        block = pd.concat([top_ss, top_mw, rand_5], ignore_index=True)
        block["topic"] = topic
        block["topic_label"] = label
        block["is_kendala"] = bool(is_kendala)
        block["text"] = block["text"].map(_strip_urls)
        parts.append(
            block[["topic", "topic_label", "is_kendala", "selection", "created_at", "engagement", "text"]]
        )

    rep_df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
        columns=["topic", "topic_label", "is_kendala", "selection", "created_at", "engagement", "text"]
    )
    rep_df.to_csv(out_dir / "representative_posts.csv", index=False)
    return rep_df


def build_coding_sheets(df: pd.DataFrame, out_dir: Path = OUTPUT_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate manual validation and sub-issue coding sheets for kendala topics."""
    out_dir.mkdir(parents=True, exist_ok=True)
    kendala = df[df["is_kendala"]].copy()

    val_src = kendala[~kendala["is_duplicate_text"].astype(bool)]
    val_parts = []
    for (topic, label), g in val_src.groupby(["Topic", "topic_label"], sort=True):
        samp = g.sample(n=min(25, len(g)), random_state=42).copy()
        samp["topic"] = topic
        samp["topic_label"] = label
        samp["annotator_A_sesuai"] = ""
        samp["annotator_B_sesuai"] = ""
        samp["catatan"] = ""
        val_parts.append(
            samp[["topic", "topic_label", "id", "text", "annotator_A_sesuai", "annotator_B_sesuai", "catatan"]]
        )
    val_df = pd.concat(val_parts, ignore_index=True) if val_parts else pd.DataFrame(
        columns=["topic", "topic_label", "id", "text", "annotator_A_sesuai", "annotator_B_sesuai", "catatan"]
    )
    val_df.to_csv(out_dir / "validation_sheet.csv", index=False)

    sub_parts = []
    for (topic, label), g in kendala.groupby(["Topic", "topic_label"], sort=True):
        samp = g.sample(n=min(30, len(g)), random_state=43).copy()
        samp["topic"] = topic
        samp["topic_label"] = label
        samp["subisu"] = ""
        samp["sudut_pandang"] = ""
        samp["catatan"] = ""
        sub_parts.append(
            samp[["topic", "topic_label", "id", "text", "subisu", "sudut_pandang", "catatan"]]
        )
    sub_df = pd.concat(sub_parts, ignore_index=True) if sub_parts else pd.DataFrame(
        columns=["topic", "topic_label", "id", "text", "subisu", "sudut_pandang", "catatan"]
    )
    sub_df.to_csv(out_dir / "subissue_coding_sheet.csv", index=False)
    return val_df, sub_df


def score_validation(path: str | Path, out_path: str | Path | None = None) -> pd.DataFrame:
    """Score filled validation sheet per topic (% sesuai, % agreement, Cohen's kappa)."""
    sheet = pd.read_csv(path, dtype={"id": str})
    sheet["a"] = pd.to_numeric(sheet["annotator_A_sesuai"], errors="coerce")
    sheet["b"] = pd.to_numeric(sheet["annotator_B_sesuai"], errors="coerce")
    filled = sheet.dropna(subset=["a", "b"]).copy()

    rows = []
    for (topic, label), g in filled.groupby(["topic", "topic_label"], sort=True):
        a = g["a"].astype(int).to_numpy()
        b = g["b"].astype(int).to_numpy()
        kappa = 1.0 if len(set(a) | set(b)) <= 1 else float(cohen_kappa_score(a, b))
        rows.append(
            {
                "topic": topic,
                "topic_label": label,
                "n": len(g),
                "pct_sesuai_A": round(100.0 * float((a == 1).mean()), 2),
                "pct_sesuai_B": round(100.0 * float((b == 1).mean()), 2),
                "pct_agreement": round(100.0 * float((a == b).mean()), 2),
                "cohen_kappa": round(kappa, 4),
            }
        )

    scores_df = pd.DataFrame(
        rows,
        columns=["topic", "topic_label", "n", "pct_sesuai_A", "pct_sesuai_B", "pct_agreement", "cohen_kappa"],
    )
    dest = Path(out_path) if out_path else OUTPUT_DIR / "validation_scores.csv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    scores_df.to_csv(dest, index=False)
    return scores_df


def summarize_subissues(path: str | Path, out_path: str | Path | None = None) -> pd.DataFrame:
    """Summarize filled sub-issue and perspective annotations per topic."""
    sheet = pd.read_csv(path, dtype={"id": str})
    rows = []
    for dim in ("subisu", "sudut_pandang"):
        vals = sheet[dim].astype(str).str.strip()
        valid = sheet[sheet[dim].notna() & (vals != "") & (vals.str.lower() != "nan")].copy()
        valid[dim] = valid[dim].astype(str).str.strip()
        for (topic, label), g in valid.groupby(["topic", "topic_label"], sort=True):
            total = len(g)
            for cat, cnt in g[dim].value_counts().items():
                rows.append(
                    {
                        "topic": topic,
                        "topic_label": label,
                        "dimension": dim,
                        "category": cat,
                        "n": int(cnt),
                        "pct": round(100.0 * cnt / total, 2),
                    }
                )

    summary_df = pd.DataFrame(rows, columns=["topic", "topic_label", "dimension", "category", "n", "pct"])
    dest = Path(out_path) if out_path else OUTPUT_DIR / "subissue_summary.csv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(dest, index=False)
    return summary_df


def main() -> None:
    """Run the full RQ2 content analysis pipeline."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df, is_provisional, stopwords = load_and_merge_data()
    chars_df = compute_topic_characteristics(df, stopwords, out_dir=OUTPUT_DIR)
    analyze_engagement(df, chars_df, out_dir=OUTPUT_DIR, is_provisional=is_provisional)

    bios = load_bios()
    df = classify_stakeholders(df, bios)
    del bios
    analyze_stakeholders(df, out_dir=OUTPUT_DIR, is_provisional=is_provisional)

    build_representative_posts(df, out_dir=OUTPUT_DIR)
    build_coding_sheets(df, out_dir=OUTPUT_DIR)
    print(f"Done. Outputs written to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
