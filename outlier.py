"""
outlier.py
Deteksi paragraf outlier dengan inner fence & outer fence (metode Tukey, berbasis median).
"""
from stilometri import FITUR


def median(data):
    s = sorted(data)
    n = len(s)
    if n == 0:
        return 0.0
    mid = n // 2
    return s[mid] if n % 2 else (s[mid - 1] + s[mid]) / 2


def kuartil(data):
    """Q1 & Q3 = median separuh bawah / separuh atas (median tidak ikut dihitung jika n ganjil)."""
    s = sorted(data)
    n = len(s)
    bawah = s[: n // 2]
    atas = s[(n + 1) // 2:]
    return median(bawah), median(atas)


def hitung_fence(nilai):
    """Langkah-langkah: median -> Q1,Q3 -> IQR -> inner fence (1.5xIQR) & outer fence (3xIQR)."""
    med = median(nilai)
    q1, q3 = kuartil(nilai)
    iqr = q3 - q1
    return {
        "median": med, "q1": q1, "q3": q3, "iqr": iqr,
        "inner_bawah": q1 - 1.5 * iqr, "inner_atas": q3 + 1.5 * iqr,
        "outer_bawah": q1 - 3.0 * iqr, "outer_atas": q3 + 3.0 * iqr,
    }


def status_nilai(x, f):
    """'normal' | 'mild' (di luar inner fence) | 'extreme' (di luar outer fence)."""
    if x < f["outer_bawah"] or x > f["outer_atas"]:
        return "extreme"
    if x < f["inner_bawah"] or x > f["inner_atas"]:
        return "mild"
    return "normal"


def deteksi_outlier(baris_paragraf, min_fitur=1):
    """
    baris_paragraf : list dict dari stilometri.proses_dokumen()
    min_fitur      : paragraf dianggap outlier jika >= min_fitur fitur berada di luar inner fence
    Fitur dengan IQR = 0 (hampir semua paragraf bernilai sama, mis. '&' selalu 0)
    diabaikan, karena fence-nya runtuh dan setiap nilai beda akan otomatis jadi outlier.
    """
    fence = {f: hitung_fence([b[f] for b in baris_paragraf]) for f in FITUR}
    aktif = [f for f in FITUR if fence[f]["iqr"] > 0]

    hasil = []
    for b in baris_paragraf:
        status = {f: (status_nilai(b[f], fence[f]) if f in aktif else "diabaikan") for f in FITUR}
        n_mild = sum(1 for f in aktif if status[f] in ("mild", "extreme"))
        n_ext = sum(1 for f in aktif if status[f] == "extreme")
        hasil.append({
            **b,
            "status": status,
            "n_fitur_outlier": n_mild,
            "n_fitur_extreme": n_ext,
            "is_outlier": n_mild >= min_fitur,
        })
    return hasil, fence, aktif