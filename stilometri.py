"""
stilometri.py
Tahap: normalisasi -> segmentasi paragraf -> segmentasi kalimat -> ekstraksi 7 fitur.
"""
import re
from pathlib import Path

# 7 fitur stilometri (urutan tetap, dipakai juga oleh outlier.py & app.py)
FITUR = [
    "freq_koma",        # relatif frekuensi ','
    "freq_titik_koma",  # relatif frekuensi ';'
    "freq_seru",        # relatif frekuensi '!'
    "freq_dan_simbol",  # relatif frekuensi '&'
    "rata_panjang_kalimat",    # rata-rata kata per kalimat
    "rata_panjang_paragraf",   # rata-rata kalimat per paragraf (lihat catatan)
    "type_token_ratio",
]

# token = deretan huruf/angka; apostrof di tengah kata tetap satu token (mis. "mak'e")
POLA_TOKEN = re.compile(r"[^\W_]+(?:['’][^\W_]+)*")
POLA_KALIMAT = re.compile(r"(?<=[.!?])\s+")


def baca_dokumen(path):
    """Baca file .txt (UTF-8). Tahan terhadap BOM dan newline Windows (CRLF)."""
    return Path(path).read_text(encoding="utf-8-sig", errors="replace")


def normalisasi(teks):
    """Sesuai soal: hanya ubah huruf besar -> kecil."""
    return teks.lower()


def pecah_paragraf(teks):
    """Paragraf dipisahkan satu baris kosong atau lebih."""
    teks = teks.replace("\r\n", "\n").replace("\r", "\n")
    return [p.strip() for p in re.split(r"\n\s*\n", teks) if p.strip()]


def pecah_kalimat(paragraf):
    return [k.strip() for k in POLA_KALIMAT.split(paragraf) if k.strip()]


def tokenisasi(teks):
    return POLA_TOKEN.findall(teks)


def ekstrak_fitur(paragraf):
    """Hitung 7 fitur untuk SATU paragraf (paragraf sudah dinormalisasi)."""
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
        "rata_panjang_kalimat": len(token) / n_kalimat,   # kata / kalimat
        "rata_panjang_paragraf": float(len(kalimat)),      # kalimat / paragraf
        "type_token_ratio": len(set(token)) / n_token,
    }


def proses_dokumen(path):
    """Kembalikan list dict: satu dict per paragraf (id, teks, kata, fitur...)."""
    asli = pecah_paragraf(baca_dokumen(path))
    hasil = []
    for i, p_asli in enumerate(asli, start=1):
        p = normalisasi(p_asli)
        baris = {
            "paragraf": i,
            "jumlah_kata": len(tokenisasi(p)),
            "teks": p_asli,   # teks asli (belum lowercase) untuk ditampilkan
        }
        baris.update(ekstrak_fitur(p))
        hasil.append(baris)
    return hasil