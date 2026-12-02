"""Assert-based unit tests for RQ2 stakeholder classifier and topic merge."""

import pandas as pd

from rq2_content import classify_stakeholder_row, classify_stakeholders, merge_posts_topics


def test_stakeholder_text_precedence() -> None:
    role, src = classify_stakeholder_row("Anak saya dapat makanan basi di sekolah", "Guru SD Negeri")
    assert (role, src) == ("orang_tua", "text"), f"Expected orang_tua/text, got {(role, src)}"

    role, src = classify_stakeholder_row("Sebagai guru kami kewalahan mendata", "Jurnalis lepas")
    assert (role, src) == ("guru", "text"), f"Expected guru/text, got {(role, src)}"

    role, src = classify_stakeholder_row("Saya masih mahasiswa ikut mengawal", "Dokter umum")
    assert (role, src) == ("siswa_mahasiswa", "text"), f"Expected siswa_mahasiswa/text, got {(role, src)}"

    role, src = classify_stakeholder_row("Gue kerja di sppg belum dibayar", "Ibu rumah tangga")
    assert (role, src) == ("pengelola_sppg", "text"), f"Expected pengelola_sppg/text, got {(role, src)}"


def test_stakeholder_bio_rules_and_boundaries() -> None:
    assert classify_stakeholder_row("Program MBG perlu dievaluasi", "Pengajar matematika") == ("guru", "bio")
    assert classify_stakeholder_row("Semoga segera diperbaiki", "Proud parents of two") == ("orang_tua", "bio")
    assert classify_stakeholder_row("Menu hari ini kurang layak", "Mahasiswa tingkat akhir") == (
        "siswa_mahasiswa",
        "bio",
    )
    assert classify_stakeholder_row("Asupan protein harus cukup", "Ahli gizi puskesmas") == (
        "tenaga_kesehatan_gizi",
        "bio",
    )
    assert classify_stakeholder_row("Laporan lapangan pagi ini", "Wartawan ekonomi") == (
        "media_jurnalis",
        "bio",
    )
    assert classify_stakeholder_row("Kami dukung pengawasan anggaran", "Anggota DPRD Jawa Barat") == (
        "politisi",
        "bio",
    )
    # "social media"/"media sosial" is not a news outlet; a real outlet still is
    for b in ["influencer social Media", "Pegiat Media Sosial", "suka sosial media", "mediasosial addict"]:
        assert classify_stakeholder_row("x", b) == ("unknown", "none"), b
    assert classify_stakeholder_row("x", "Portal media berita digital") == ("media_jurnalis", "bio")
    assert classify_stakeholder_row("x", "Media online nomor 1") == ("media_jurnalis", "bio")
    # v2 exclusions: substrings, metaphors, negations, organisations
    cases = {
        "Aktivis pendidikan dan politik": "unknown",  # pendidik inside pendidikan
        "Akun resmi bidang humas": "unknown",  # bidan inside bidang
        "Setiap hari membawa pelajaran": "unknown",  # pelajar inside pelajaran
        "Hidup karena doa ibu dan ayah": "unknown",  # not about own children
        "Supporting calm parenting tips": "unknown",
        "Guru terbaik adalah pengalaman": "unknown",  # metaphor
        "I am a student of life": "unknown",
        "Lembaga pers mahasiswa FISIP": "unknown",  # organisation
        "Bukan orang partai, warga biasa": "unknown",  # negation
        "Non-partai, single fighter": "unknown",
        "Hindari berita hoax saring dulu": "unknown",
        "Bukan dokter medis, info saham": "unknown",
        "Ibu 2 anak, suka kucing": "orang_tua",
        "Mom of two": "orang_tua",
        "Guru sejarah | penulis opini": "guru",
        "Dosen ilmu komunikasi": "guru",
        "Mahasiswa hukum semester 8": "siswa_mahasiswa",
        "Dokter umum, suka sharing": "tenaga_kesehatan_gizi",
        "Anggota DPR RI Fraksi PKS": "politisi",
        "Akun resmi Partai Demokrat": "politisi",
        "Portal berita online Lampung": "media_jurnalis",
        "Bukan sekedar berita, ini #SuaraKita": "media_jurnalis",  # Suara.com
    }
    for b, want in cases.items():
        got = classify_stakeholder_row("x", b)[0]
        assert got == want, f"{b!r}: expected {want}, got {got}"
    # quoted speech is someone else's words
    assert classify_stakeholder_row('Kata seorang ibu, "anak saya sakit setelah makan"', "") == ("unknown", "none")
    # SPPG staff: first person only; news about "mitra SPPG" or a friend's job does not count
    assert classify_stakeholder_row("Gue kerja di sppg belum dibayar", "")[0] == "pengelola_sppg"
    assert classify_stakeholder_row("Kejagung memanggil mitra SPPG sebagai saksi", "")[0] == "unknown"
    assert classify_stakeholder_row("Relawan SPPG di Bandung mengeluh", "")[0] == "unknown"
    assert classify_stakeholder_row("Temen gue kepala sppg sering ke hotel", "")[0] == "unknown"
    # Word boundary check: "berguru" should not match \bguru\b
    assert classify_stakeholder_row("Saya sedang berguru", "Suka membaca") == ("unknown", "none")


def test_classify_stakeholders_no_bio_column() -> None:
    df = pd.DataFrame(
        {
            "id": ["101", "102"],
            "text": ["Anakku tidak cocok menunya", "Berita terbaru hari ini"],
        }
    )
    bios = {"101": "Reporter TV", "102": "Redaksi berita"}
    out = classify_stakeholders(df, bios)
    assert "bio" not in out.columns
    assert list(out["stakeholder_role"]) == ["orang_tua", "media_jurnalis"]
    assert list(out["stakeholder_rule_source"]) == ["text", "bio"]


def test_merge_outlier_fill() -> None:
    posts = pd.DataFrame(
        {
            "id": ["1", "2", "3", "4"],
            "topic_document_id": ["doc_a", "doc_b", "doc_missing", None],
            "likes": [10, 2, 0, 5],
            "retweets": [1, 0, 0, 1],
            "replies": [2, 1, 0, 0],
            "quotes": [0, 0, 1, 0],
        }
    )
    topics = pd.DataFrame(
        {
            "topic_document_id": ["doc_a", "doc_b"],
            "Topic": [0, -1],
        }
    )
    labels = pd.DataFrame(
        {
            "Topic": [0, 1],
            "topic_label": ["keracunan_menu", "anggaran_dapur"],
            "is_kendala": [True, False],
        }
    )

    merged = merge_posts_topics(posts, topics, labels)
    assert len(merged) == 4
    assert list(merged["Topic"]) == [0, -1, -1, -1]
    assert list(merged["topic_label"]) == ["keracunan_menu", "Outlier", "Outlier", "Outlier"]
    assert list(merged["is_kendala"]) == [True, False, False, False]
    assert list(merged["engagement"]) == [13, 3, 1, 6]


if __name__ == "__main__":
    test_stakeholder_text_precedence()
    test_stakeholder_bio_rules_and_boundaries()
    test_classify_stakeholders_no_bio_column()
    test_merge_outlier_fill()
    print("All RQ2 unit tests passed!")
