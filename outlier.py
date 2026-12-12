"""
outlier.py
Deteksi paragraf outlier dengan 7 langkah metode Tukey (median, Q1, Q3, IQR, inner & outer fence).
"""
from stilometri import FITUR, TANDA_BACA

# Threshold: jumlah minimal fitur menyimpang agar paragraf dianggap outlier
MIN_FITUR_DEFAULT = 1
TINGKAT = {"diabaikan": 0, "normal": 1, "mild": 2, "extreme": 3}


def median(data):
    """Langkah 1-2: Urutkan data dan cari nilai median."""
    s = sorted(data)
    n = len(s)
    if n == 0:
        return 0.0
    mid = n // 2
    return s[mid] if n % 2 else (s[mid - 1] + s[mid]) / 2


def kuartil(data):
    """Langkah 3: Cari Q1 (median separuh bawah) dan Q3 (median separuh atas)."""
    s = sorted(data)
    n = len(s)
    if n == 0:
        return 0.0, 0.0
    if n == 1:
        return s[0], s[0]
    bawah = s[: n // 2]
    atas = s[(n + 1) // 2 :]
    return median(bawah), median(atas)


def hitung_fence(nilai):
    """Langkah 4-6: Hitung IQR, Inner Fence (1.5 x IQR), dan Outer Fence (3 x IQR)."""
    med = median(nilai)
    q1, q3 = kuartil(nilai)
    iqr = q3 - q1
    return {
        "median": med,
        "q1": q1,
        "q3": q3,
        "iqr": iqr,
        "inner_bawah": q1 - 1.5 * iqr,
        "inner_atas": q3 + 1.5 * iqr,
        "outer_bawah": q1 - 3.0 * iqr,
        "outer_atas": q3 + 3.0 * iqr,
    }


def status_nilai(x, f):
    """Langkah 7: Klasifikasikan nilai sebagai normal, mild outlier, atau extreme outlier."""
    if x < f["outer_bawah"] or x > f["outer_atas"]:
        return "extreme"
    if x < f["inner_bawah"] or x > f["inner_atas"]:
        return "mild"
    return "normal"


def deteksi_outlier(baris_paragraf, min_fitur=MIN_FITUR_DEFAULT, abaikan_iqr_nol=True):
    """
    Deteksi paragraf outlier dari kumpulan paragraf.
    - min_fitur       : paragraf dianggap outlier jika >= min_fitur fitur melewati inner fence.
    - abaikan_iqr_nol : nilai dengan IQR = 0 (mis. ';' atau '&' selalu 0) dapat diabaikan
                        agar kemunculan tunggal tidak otomatis dianggap outlier.

    Fitur "tanda_baca" berupa list: fence dihitung per tanda (per kolom), tetapi
    seluruhnya dihitung sebagai satu fitur dengan status elemen terparah.
    """
    def dipakai(fn):
        return fn["iqr"] > 0 or not abaikan_iqr_nol

    def nilai_status(x, fn):
        return status_nilai(x, fn) if dipakai(fn) else "diabaikan"

    fence = {f: hitung_fence([b[f] for b in baris_paragraf]) for f in FITUR if f != "tanda_baca"}
    # list of lists (paragraf x tanda), lalu dibalik menjadi per tanda
    matriks = [b["tanda_baca"] for b in baris_paragraf]
    fence["tanda_baca"] = [hitung_fence(list(kolom)) for kolom in zip(*matriks)] or [
        hitung_fence([]) for _ in TANDA_BACA
    ]
    aktif = [
        f for f in FITUR
        if (any(map(dipakai, fence[f])) if f == "tanda_baca" else dipakai(fence[f]))
    ]

    hasil = []
    for b in baris_paragraf:
        status_tanda = [nilai_status(x, fn) for x, fn in zip(b["tanda_baca"], fence["tanda_baca"])]
        status = {
            f: (max(status_tanda, key=TINGKAT.get) if f == "tanda_baca" else nilai_status(b[f], fence[f]))
            for f in FITUR
        }
        n_mild = sum(1 for f in aktif if status[f] in ("mild", "extreme"))
        n_ext = sum(1 for f in aktif if status[f] == "extreme")
        is_out = n_mild >= min_fitur
        level = "extreme" if (is_out and n_ext > 0) else ("mild" if is_out else "normal")

        hasil.append({
            **b,
            "status": status,
            "status_tanda": status_tanda,
            "n_fitur_outlier": n_mild,
            "n_fitur_extreme": n_ext,
            "is_outlier": is_out,
            "level_outlier": level,
        })
    return hasil, fence, aktif