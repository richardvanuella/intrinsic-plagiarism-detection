"""
stilometri.py
Tahap pra-pemrosesan dan ekstraksi 7 fitur stilometri per paragraf (Tugas B).
Alur: baca file -> normalisasi huruf kecil -> pecah paragraf -> pecah kalimat -> hitung 7 fitur.
"""
import re
from pathlib import Path

# 7 fitur stilometri sesuai ketentuan Tugas B
FITUR = [
    "freq_koma",              # frekuensi relatif tanda koma (,)
    "freq_titik_koma",        # frekuensi relatif tanda titik koma (;)
    "freq_seru",              # frekuensi relatif tanda seru (!)
    "freq_dan_simbol",        # frekuensi relatif tanda '&'
    "rata_panjang_kalimat",   # rata-rata jumlah kata per kalimat
    "rata_panjang_paragraf",  # jumlah kalimat dalam paragraf
    "type_token_ratio",       # rasio kata unik terhadap total kata
]

POLA_TOKEN = re.compile(r"[^\W_]+(?:['’][^\W_]+)*")
POLA_KALIMAT = re.compile(
    r"(?<!\bdr\.)(?<!\bprof\.)(?<!\brp\.)(?<!\bpt\.)(?<!\bno\.)(?<!\bdll\.)(?<!\.\.)(?<=[.!?])\s+"
)


def baca_dokumen(path):
    """Baca file .txt berformat UTF-8."""
    return Path(path).read_text(encoding="utf-8-sig", errors="replace")


def normalisasi(teks):
    """Sesuai soal: hanya mengubah huruf besar menjadi huruf kecil."""
    return teks.lower()


def pecah_paragraf(teks):
    """Memisahkan teks menjadi paragraf berdasarkan baris kosong (fallback ke enter tunggal)."""
    teks = teks.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not teks:
        return []
    paragraf = [p.strip() for p in re.split(r"\n\s*\n", teks) if p.strip()]
    if len(paragraf) == 1 and "\n" in paragraf[0]:
        paragraf = [p.strip() for p in paragraf[0].split("\n") if p.strip()]
    return paragraf


def pecah_kalimat(paragraf):
    """Memisahkan satu paragraf menjadi daftar kalimat."""
    return [k.strip() for k in POLA_KALIMAT.split(paragraf) if k.strip()]


def tokenisasi(teks):
    """Mengambil seluruh kata (token) dari teks."""
    return POLA_TOKEN.findall(teks)


def ekstrak_fitur(paragraf):
    """Menghitung 7 fitur stilometri untuk satu paragraf yang sudah huruf kecil."""
    token = tokenisasi(paragraf)
    kalimat = pecah_kalimat(paragraf)
    n_token = max(len(token), 1)
    n_kalimat = max(len(kalimat), 1)
    n_char = max(len(paragraf), 1)

    return {
        "freq_koma": paragraf.count(",") / n_char,
        "freq_titik_koma": paragraf.count(";") / n_char,
        "freq_seru": paragraf.count("!") / n_char,
        "freq_dan_simbol": paragraf.count("&") / n_char,
        "rata_panjang_kalimat": len(token) / n_kalimat,
        "rata_panjang_paragraf": float(len(kalimat)),
        "type_token_ratio": len(set(token)) / n_token,
    }


def proses_teks(teks):
    """Menjalankan seluruh tahap ekstraksi fitur dari teks dokumen."""
    paragraf_norm = pecah_paragraf(normalisasi(teks))
    paragraf_asli = pecah_paragraf(teks)

    hasil = []
    for i, p_norm in enumerate(paragraf_norm, start=1):
        p_asli = paragraf_asli[i - 1] if i - 1 < len(paragraf_asli) else p_norm
        baris = {
            "paragraf": i,
            "jumlah_kata": len(tokenisasi(p_norm)),
            "teks": p_asli,
        }
        baris.update(ekstrak_fitur(p_norm))
        hasil.append(baris)
    return hasil


def proses_dokumen(path):
    """Menjalankan seluruh tahap ekstraksi fitur dari path file .txt."""
    return proses_teks(baca_dokumen(path))