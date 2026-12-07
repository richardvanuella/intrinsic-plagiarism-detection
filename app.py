"""
app.py - Antarmuka (Streamlit) Tugas B: Internal Author Verification / Intrinsic Plagiarism Detection
Jalankan:  streamlit run app.py
"""
import hashlib
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from stilometri import FITUR, proses_dokumen
from outlier import deteksi_outlier

st.set_page_config(page_title="Deteksi Paragraf Outlier", page_icon="🕵️", layout="wide")

FOLDER_KORPUS = Path(__file__).parent / "korpus"
WARNA = {"extreme": "#f4a3a3", "mild": "#fde3a7"}


# ---------- fungsi bantu ----------
def muat_korpus(file_upload):
    """Return dict {nama_dokumen: path}."""
    dokumen = {}
    if file_upload:
        tmp = Path(tempfile.mkdtemp())
        for f in file_upload:
            p = tmp / f.name
            p.write_bytes(f.getvalue())
            dokumen[f.name] = p
    else:
        for p in sorted(FOLDER_KORPUS.glob("*.txt")):
            dokumen[p.name] = p
    return dokumen


def md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def tabel_hasil(hasil):
    df = pd.DataFrame([{"paragraf": h["paragraf"], "jumlah_kata": h["jumlah_kata"],
                        **{f: h[f] for f in FITUR},
                        "fitur_outlier": h["n_fitur_outlier"],
                        "outlier": "YA" if h["is_outlier"] else ""} for h in hasil])
    return df


def warnai(hasil):
    """Styler: sel yang melewati inner fence = kuning, outer fence = merah."""
    df = tabel_hasil(hasil)

    def gaya(_):
        s = pd.DataFrame("", index=df.index, columns=df.columns)
        for i, h in enumerate(hasil):
            for f in FITUR:
                if h["status"][f] in WARNA:
                    s.loc[i, f] = f"background-color: {WARNA[h['status'][f]]}; color: #111"
            if h["is_outlier"]:
                s.loc[i, "outlier"] = "background-color: #f4a3a3; color: #111; font-weight: 700"
        return s

    return df.style.apply(gaya, axis=None).format({f: "{:.4f}" for f in FITUR})


def tampilkan_dokumen(judul, hasil, fence, aktif, tampil_teks=True):
    n_out = sum(h["is_outlier"] for h in hasil)
    c1, c2, c3 = st.columns(3)
    c1.metric("Jumlah paragraf", len(hasil))
    c2.metric("Paragraf outlier", n_out)
    c3.metric("Persentase outlier", f"{100 * n_out / max(len(hasil), 1):.1f}%")

    ignored = [f for f in FITUR if f not in aktif]
    if ignored:
        st.caption("Fitur diabaikan (IQR = 0, hampir semua paragraf bernilai sama): " + ", ".join(ignored))

    st.markdown("**Tabel fitur per paragraf** (kuning = di luar *inner fence*, merah = di luar *outer fence*)")
    st.dataframe(warnai(hasil), hide_index=True)

    st.markdown("**Jumlah fitur yang menyimpang per paragraf**")
    chart = pd.DataFrame({"paragraf": [str(h["paragraf"]) for h in hasil],
                          "fitur_outlier": [h["n_fitur_outlier"] for h in hasil]}).set_index("paragraf")
    st.bar_chart(chart)

    with st.expander("Nilai median, kuartil, inner fence & outer fence"):
        st.dataframe(pd.DataFrame(fence).T.round(5))

    if tampil_teks:
        outliers = [h for h in hasil if h["is_outlier"]]
        st.markdown("**Isi paragraf outlier**")
        if not outliers:
            st.success("Tidak ada paragraf outlier - gaya penulisan konsisten.")
        for h in outliers:
            fitur = [f for f in FITUR if h["status"][f] in ("mild", "extreme")]
            with st.expander(f"Paragraf {h['paragraf']} - menyimpang pada: {', '.join(fitur)}"):
                st.write(h["teks"])


# ---------- sidebar ----------
st.sidebar.title("Pengaturan")
upload = st.sidebar.file_uploader("Upload dokumen .txt (opsional)", type="txt", accept_multiple_files=True,
                                  help="Kosongkan untuk memakai folder 'korpus'.")
mode = st.sidebar.radio("Mode analisis", ["Per dokumen", "Gabungan semua dokumen penulis"],
                        help="Per dokumen: fence dihitung dari paragraf dokumen itu saja. "
                             "Gabungan: fence dihitung dari paragraf semua dokumen penulis.")
min_fitur = st.sidebar.slider("Paragraf outlier jika ≥ ... fitur menyimpang", 1, 7, 1)

# ---------- konten ----------
st.title("Internal Author Verification")
st.caption("Deteksi paragraf outlier berbasis fitur stilometri (inner & outer fence). Forensic Text IT9443")

dokumen = muat_korpus(upload)
if not dokumen:
    st.warning("Belum ada dokumen. Taruh file .txt di folder 'korpus' atau upload lewat sidebar.")
    st.stop()

# peringatan dokumen duplikat
hash_ke_nama = {}
for nama, p in dokumen.items():
    hash_ke_nama.setdefault(md5(p), []).append(nama)
for nama_list in hash_ke_nama.values():
    if len(nama_list) > 1:
        st.warning("Isi dokumen identik: " + ", ".join(nama_list) + ". Cek apakah ini tidak sengaja ter-upload dua kali.")

semua = {nama: proses_dokumen(p) for nama, p in dokumen.items()}

tab_ringkas, tab_detail = st.tabs(["Ringkasan", "Detail dokumen"])

if mode == "Per dokumen":
    analisis = {n: deteksi_outlier(b, min_fitur) for n, b in semua.items()}
else:
    gabung = [{**b, "dokumen": n} for n, bs in semua.items() for b in bs]
    hasil_g, fence_g, aktif_g = deteksi_outlier(gabung, min_fitur)
    analisis = {n: ([h for h in hasil_g if h["dokumen"] == n], fence_g, aktif_g) for n in semua}

with tab_ringkas:
    st.subheader(f"{len(dokumen)} dokumen dianalisis")
    ringkas = pd.DataFrame([{
        "dokumen": n,
        "paragraf": len(h),
        "outlier": sum(x["is_outlier"] for x in h),
        "no_paragraf_outlier": ", ".join(str(x["paragraf"]) for x in h if x["is_outlier"]) or "-",
    } for n, (h, _, _) in analisis.items()])
    st.dataframe(ringkas, hide_index=True)
    if mode != "Per dokumen":
        st.subheader("Fence gabungan")
        st.dataframe(pd.DataFrame(fence_g).T.round(5))

with tab_detail:
    pilih = st.selectbox("Pilih dokumen", list(dokumen))
    h, f, a = analisis[pilih]
    tampilkan_dokumen(pilih, h, f, a)