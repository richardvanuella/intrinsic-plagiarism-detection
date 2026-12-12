"""
python app.py, buka http://127.0.0.1:5000
"""
import hashlib
import re
from pathlib import Path

from flask import Flask, render_template, request

from outlier import MIN_FITUR_DEFAULT, deteksi_outlier
from stilometri import FITUR, TANDA_BACA, normalisasi, pecah_kalimat, proses_teks, tokenisasi

app = Flask(__name__)

FOLDER_KORPUS = Path(__file__).parent / "korpus"

LABEL_FITUR = {
    "tanda_baca": "Tanda Baca",
    "rata_panjang_kalimat": "Panjang Kalimat (kata)",
    "rata_panjang_paragraf": "Panjang Paragraf (kalimat)",
    "type_token_ratio": "Type-Token Ratio (TTR)",
}


LABEL_TANDA = ["Koma (,)", "Titik Koma (;)", "Tanda Seru (!)", "Simbol '&'", "Tanda Tanya (?)"]


def baris_fence(fence):
    """Ratakan fence (tanda_baca berupa list) menjadi (label, fitur, indeks, batas)."""
    for f in FITUR:
        if f == "tanda_baca":
            for i, batas in enumerate(fence[f]):
                yield f"{LABEL_FITUR[f]}: {LABEL_TANDA[i]}", f, i, batas
        else:
            yield LABEL_FITUR[f], f, None, fence[f]


def urut_alami(nama):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", nama)]


def muat_korpus(file_upload):
    """Baca file .txt dari upload form, atau otomatis dari folder 'korpus'."""
    mentah = {}
    uploads = [f for f in file_upload if f and f.filename]
    if uploads:
        for f in uploads:
            data = f.read()
            teks = data.decode("utf-8-sig", errors="replace")
            mentah[f.filename] = (teks, hashlib.md5(data).hexdigest())
    elif FOLDER_KORPUS.exists():
        for p in FOLDER_KORPUS.glob("*.txt"):
            data = p.read_bytes()
            teks = data.decode("utf-8-sig", errors="replace")
            mentah[p.name] = (teks, hashlib.md5(data).hexdigest())
    return {k: mentah[k] for k in sorted(mentah, key=urut_alami)}


def jelaskan_penyimpangan(nilai, status_f, batas):
    if status_f == "extreme":
        if nilai > batas["outer_atas"]:
            return f"{nilai:.4f} (di atas Outer Fence atas {batas['outer_atas']:.4f})"
        return f"{nilai:.4f} (di bawah Outer Fence bawah {batas['outer_bawah']:.4f})"
    if status_f == "mild":
        if nilai > batas["inner_atas"]:
            return f"{nilai:.4f} (di atas Inner Fence atas {batas['inner_atas']:.4f})"
        return f"{nilai:.4f} (di bawah Inner Fence bawah {batas['inner_bawah']:.4f})"
    return f"{nilai:.4f} (Normal)"


def susun_dokumen(nama, hasil, fence, aktif):
    """Siapkan semua data yang dibutuhkan template untuk 1 dokumen."""
    outliers = []
    for h in hasil:
        if h["is_outlier"]:
            fitur_out = []
            for label, f, i, batas in baris_fence(fence):
                nilai = h[f] if i is None else h[f][i]
                st = h["status"][f] if i is None else h["status_tanda"][i]
                if st in ("mild", "extreme"):
                    fitur_out.append((label, jelaskan_penyimpangan(nilai, st, batas)))
            outliers.append({"h": h, "fitur_out": fitur_out})

    inspeksi = []
    for h in hasil:
        lower = normalisasi(h["teks"])
        kalimat = pecah_kalimat(lower)
        token = tokenisasi(lower)
        inspeksi.append({
            "h": h,
            "lower": lower,
            "kalimat": kalimat,
            "n_token": len(token),
            "n_unik": len(set(token)),
        })

    return {
        "nama": nama,
        "hasil": hasil,
        "fence": fence,
        "aktif": aktif,
        "n_total": len(hasil),
        "n_out": sum(h["is_outlier"] for h in hasil),
        "n_mild": sum(h["level_outlier"] == "mild" for h in hasil),
        "n_ext": sum(h["level_outlier"] == "extreme" for h in hasil),
        "outliers": outliers,
        "inspeksi": inspeksi,
    }


@app.route("/", methods=["GET", "POST"])
def index():
    mode = request.form.get("mode", "Per dokumen")
    try:
        min_fitur = int(request.form.get("min_fitur", MIN_FITUR_DEFAULT))
    except ValueError:
        min_fitur = MIN_FITUR_DEFAULT
    min_fitur = max(1, min(min_fitur, len(FITUR)))
    abaikan_iqr_nol = request.method == "GET" or "abaikan_iqr_nol" in request.form

    dokumen = muat_korpus(request.files.getlist("files"))

    # peringatan dokumen identik
    hash_ke_nama = {}
    for nama, (_, h_md5) in dokumen.items():
        hash_ke_nama.setdefault(h_md5, []).append(nama)
    duplikat = [v for v in hash_ke_nama.values() if len(v) > 1]

    docs = []
    fence_g = aktif_g = None

    if dokumen:
        semua = {nama: proses_teks(dokumen[nama][0]) for nama in dokumen}

        if mode == "Per dokumen":
            for n, b in semua.items():
                hasil, fence, aktif = deteksi_outlier(
                    b, min_fitur=min_fitur, abaikan_iqr_nol=abaikan_iqr_nol
                )
                docs.append(susun_dokumen(n, hasil, fence, aktif))
        else:
            gabung = [{**b, "dokumen": n} for n, bs in semua.items() for b in bs]
            hasil_g, fence_g, aktif_g = deteksi_outlier(
                gabung, min_fitur=min_fitur, abaikan_iqr_nol=abaikan_iqr_nol
            )
            for n in semua:
                docs.append(susun_dokumen(
                    n, [h for h in hasil_g if h["dokumen"] == n], fence_g, aktif_g
                ))

    return render_template(
        "index.html",
        docs=docs,
        duplikat=duplikat,
        mode=mode,
        min_fitur=min_fitur,
        abaikan_iqr_nol=abaikan_iqr_nol,
        FITUR=FITUR,
        LABEL_TANDA=LABEL_TANDA,
        baris_fence=baris_fence,
        MIN_FITUR_DEFAULT=MIN_FITUR_DEFAULT,
        LABEL=LABEL_FITUR,
        fence_g=fence_g,
        aktif_g=aktif_g,
        n_dok=len(docs),
        total_par=sum(d["n_total"] for d in docs),
        total_out=sum(d["n_out"] for d in docs),
        dok_ada_out=sum(1 for d in docs if d["n_out"] > 0),
    )


if __name__ == "__main__":
    app.run(debug=False, use_reloader=False)