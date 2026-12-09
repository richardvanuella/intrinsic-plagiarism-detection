"""
app.py - Antarmuka (Streamlit) Tugas B: Internal Author Verification / Intrinsic Plagiarism Detection
Jalankan:  streamlit run app.py
"""
import hashlib
import re
from pathlib import Path

import pandas as pd
import streamlit as st

from outlier import deteksi_outlier
from stilometri import FITUR, normalisasi, pecah_kalimat, proses_teks, tokenisasi

st.set_page_config(
    page_title="Internal Author Verification — Tugas B ForTex",
    page_icon="🕵️",
    layout="wide",
)

FOLDER_KORPUS = Path(__file__).parent / "korpus"
WARNA = {"extreme": "#f4a3a3", "mild": "#fde3a7"}

# Label yang lebih mudah dibaca untuk 7 fitur stilometri wajib
LABEL_FITUR = {
    "freq_koma": "Koma (,)",
    "freq_titik_koma": "Titik Koma (;)",
    "freq_seru": "Tanda Seru (!)",
    "freq_dan_simbol": "Simbol '&'",
    "rata_panjang_kalimat": "Panjang Kalimat (kata)",
    "rata_panjang_paragraf": "Panjang Paragraf (kalimat)",
    "type_token_ratio": "Type-Token Ratio (TTR)",
}


def urut_alami(nama):
    """Urutkan nama file berdasarkan angka (mis. dokumen_1, dokumen_4, dokumen_8, dokumen_13)."""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", nama)]


def muat_korpus(file_upload):
    """Baca file .txt dari upload sidebar atau otomatis dari folder 'korpus'."""
    mentah = {}
    if file_upload:
        for f in file_upload:
            data = f.getvalue()
            teks = data.decode("utf-8-sig", errors="replace")
            mentah[f.name] = (teks, hashlib.md5(data).hexdigest())
    elif FOLDER_KORPUS.exists():
        for p in FOLDER_KORPUS.glob("*.txt"):
            data = p.read_bytes()
            teks = data.decode("utf-8-sig", errors="replace")
            mentah[p.name] = (teks, hashlib.md5(data).hexdigest())

    return {k: mentah[k] for k in sorted(mentah, key=urut_alami)}


def jelaskan_penyimpangan(nilai, status_f, batas):
    """Susun penjelasan angka mengapa sebuah fitur dianggap mild/extreme outlier."""
    if status_f == "extreme":
        if nilai > batas["outer_atas"]:
            return f"`{nilai:.4f}` (di atas Outer Fence atas `{batas['outer_atas']:.4f}`)"
        return f"`{nilai:.4f}` (di bawah Outer Fence bawah `{batas['outer_bawah']:.4f}`)"
    if status_f == "mild":
        if nilai > batas["inner_atas"]:
            return f"`{nilai:.4f}` (di atas Inner Fence atas `{batas['inner_atas']:.4f}`)"
        return f"`{nilai:.4f}` (di bawah Inner Fence bawah `{batas['inner_bawah']:.4f}`)"
    return f"`{nilai:.4f}` (Normal)"


def tabel_fitur_df(hasil):
    label_status = {"extreme": "EXTREME", "mild": "MILD", "normal": "Normal"}
    return pd.DataFrame([
        {
            "Paragraf": f"P{h['paragraf']}",
            "Kata": h["jumlah_kata"],
            **{LABEL_FITUR[f]: h[f] for f in FITUR},
            "Fitur Menyimpang": h["n_fitur_outlier"],
            "Status": label_status[h["level_outlier"]],
        }
        for h in hasil
    ])


def warnai_tabel_fitur(hasil):
    """Kuning = melewati Inner Fence (Mild), merah = melewati Outer Fence (Extreme)."""
    df = tabel_fitur_df(hasil)

    def gaya(_):
        s = pd.DataFrame("", index=df.index, columns=df.columns)
        for i, h in enumerate(hasil):
            for f in FITUR:
                if h["status"][f] in WARNA:
                    s.loc[i, LABEL_FITUR[f]] = f"background-color: {WARNA[h['status'][f]]}; color: #111"
            if h["level_outlier"] in WARNA:
                s.loc[i, "Status"] = (
                    f"background-color: {WARNA[h['level_outlier']]}; color: #111; font-weight: 700"
                )
        return s

    return df.style.apply(gaya, axis=None).format({LABEL_FITUR[f]: "{:.4f}" for f in FITUR})


def tabel_fence_df(fence, aktif):
    """Susun tabel rincian 7 langkah Tukey dengan label fitur dan kolom yang rapi."""
    baris = []
    for f in FITUR:
        d = fence[f]
        baris.append({
            "Fitur Stilometri": LABEL_FITUR[f],
            "Status Fitur": "Aktif" if f in aktif else "Diabaikan (IQR=0)",
            "Median": d["median"],
            "Q1": d["q1"],
            "Q3": d["q3"],
            "IQR": d["iqr"],
            "Inner Bawah": d["inner_bawah"],
            "Inner Atas": d["inner_atas"],
            "Outer Bawah": d["outer_bawah"],
            "Outer Atas": d["outer_atas"],
        })
    return pd.DataFrame(baris)


def tampilkan_analisis_dokumen(judul, hasil, fence, aktif):
    n_total = len(hasil)
    n_out = sum(h["is_outlier"] for h in hasil)
    n_normal = n_total - n_out
    n_mild = sum(h["level_outlier"] == "mild" for h in hasil)
    n_ext = sum(h["level_outlier"] == "extreme" for h in hasil)

    # Ringkasan kesimpulan cepat dokumen
    if n_out == 0:
        st.success(
            f"**{judul}** — Tidak ditemukan paragraf outlier dari {n_total} paragraf. "
            "Gaya penulisan dokumen dinilai konsisten."
        )
    else:
        daftar_p = ", ".join(f"P{h['paragraf']}" for h in hasil if h["is_outlier"])
        st.warning(
            f"**{judul}** — Terdeteksi **{n_out} paragraf outlier** ({100 * n_out / max(n_total, 1):.1f}%) "
            f"dari {n_total} paragraf, yaitu: **{daftar_p}**."
        )

    # Kartu metrik utama
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Paragraf", n_total)
    c2.metric("Paragraf Normal", n_normal)
    c3.metric("Mild Outlier (Inner Fence)", n_mild)
    c4.metric("Extreme Outlier (Outer Fence)", n_ext)

    ignored = [LABEL_FITUR[f] for f in FITUR if f not in aktif]
    if ignored:
        st.caption(
            "Catatan: fitur berikut memiliki IQR = 0 (hampir seluruh paragraf bernilai sama) sehingga diabaikan: "
            + ", ".join(ignored)
        )

    st.divider()

    # 1. SOROTAN UTAMA: Paragraf Outlier Terdeteksi
    st.subheader("1. Temuan Paragraf Outlier")
    outliers = [h for h in hasil if h["is_outlier"]]
    if not outliers:
        st.info("Semua paragraf berada di dalam batas normal (Inner Fence).")
    else:
        for h in outliers:
            level = h["level_outlier"].upper()
            fitur_out = [f for f in FITUR if h["status"][f] in ("mild", "extreme")]
            judul_exp = (
                f"Paragraf {h['paragraf']} [{level}] — "
                f"{len(fitur_out)} fitur menyimpang: "
                + ", ".join(LABEL_FITUR[f] for f in fitur_out)
            )
            with st.expander(judul_exp, expanded=(len(outliers) <= 3)):
                st.markdown("**Alasan terdeteksi outlier:**")
                for f in fitur_out:
                    penjelasan = jelaskan_penyimpangan(h[f], h["status"][f], fence[f])
                    st.markdown(f"- **{LABEL_FITUR[f]}**: {penjelasan}")
                st.markdown("**Isi paragraf:**")
                st.info(h["teks"])

    st.divider()

    # 2. TABEL 7 FITUR STILOMETRI PER PARAGRAF
    st.subheader("2. Tabel 7 Fitur Stilometri per Paragraf")
    hanya_outlier = st.checkbox(
        "Tampilkan hanya paragraf outlier",
        value=False,
        key=f"filter_out_{judul}",
    )
    data_tampil = [h for h in hasil if h["is_outlier"]] if hanya_outlier else hasil
    st.caption(
        "Keterangan warna: Kuning = Mild Outlier (di luar Inner Fence), "
        "Merah = Extreme Outlier (di luar Outer Fence)."
    )
    if data_tampil:
        st.dataframe(warnai_tabel_fitur(data_tampil), hide_index=True, use_container_width=True)
    else:
        st.info("Tidak ada paragraf outlier untuk ditampilkan.")

    st.divider()

    # 3. PERHITUNGAN 7 LANGKAH TUKEY (INNER & OUTER FENCE)
    st.subheader("3. Perhitungan Batas Outlier (7 Langkah Tukey)")
    st.caption(
        "Batas dihitung dari Median → Q1 & Q3 → IQR (Q3 - Q1) → "
        "Inner Fence (1.5 × IQR) & Outer Fence (3 × IQR)."
    )
    df_fence = tabel_fence_df(fence, aktif)
    kolom_angka = ["Median", "Q1", "Q3", "IQR", "Inner Bawah", "Inner Atas", "Outer Bawah", "Outer Atas"]
    st.dataframe(
        df_fence.style.format({k: "{:.5f}" for k in kolom_angka}),
        hide_index=True,
        use_container_width=True,
    )

    st.divider()

    # 4. GRAFIK SEBARAN PENYIMPANGAN
    st.subheader("4. Grafik Jumlah Fitur Menyimpang per Paragraf")
    lebar = max(2, len(str(n_total)))
    chart = pd.DataFrame({
        "Paragraf": [f"P{h['paragraf']:0{lebar}d}" for h in hasil],
        "Jumlah Fitur Outlier": [h["n_fitur_outlier"] for h in hasil],
    }).set_index("Paragraf")
    st.bar_chart(chart)


# ======================== SIDEBAR ========================
st.sidebar.title("Pengaturan Analisis")
upload = st.sidebar.file_uploader(
    "Upload dokumen .txt (opsional)",
    type="txt",
    accept_multiple_files=True,
    help="Kosongkan untuk membaca seluruh file .txt otomatis dari folder 'korpus'.",
)

st.sidebar.markdown("---")
mode = st.sidebar.radio(
    "Cakupan perhitungan Fence",
    ["Per dokumen", "Gabungan dokumen penulis"],
    help="Per dokumen: batas outlier dihitung dari paragraf di dokumen itu sendiri. "
         "Gabungan: batas outlier dihitung dari kumpulan dokumen milik 1 penulis tunggal.",
)
min_fitur = st.sidebar.slider(
    "Batas minimal fitur menyimpang",
    min_value=1,
    max_value=len(FITUR),
    value=1,
    help="Paragraf ditandai outlier jika minimal sebanyak ini fitur melewati Inner Fence.",
)
abaikan_iqr_nol = st.sidebar.checkbox(
    "Abaikan fitur ber-IQR = 0",
    value=True,
    help="Mencegah tanda baca yang hampir tidak pernah dipakai (';', '!', '&') langsung memicu outlier pada 1 kemunculan.",
)

# ======================== HEADER & ALUR PROGRAM ========================
st.title("🕵️ Internal Author Verification")
st.caption("Deteksi Paragraf Outlier (Intrinsic Plagiarism Detection) — Tugas Akhir Forensic Text (IT9443)")

# Sorotan alur utama Tugas B agar langsung terlihat saat aplikasi dibuka
st.markdown("**Alur Kerja Program (Ketentuan Tugas B):**")
a1, a2, a3, a4 = st.columns(4)
a1.info("**1. Normalisasi**\n\nMengubah seluruh huruf besar menjadi huruf kecil saja.")
a2.info("**2. Segmentasi**\n\nMemecah teks dokumen menjadi unit per paragraf.")
a3.info("**3. Ekstraksi 7 Fitur**\n\nFrekuensi `,` `;` `!` `&`, panjang kalimat, panjang paragraf, dan TTR.")
a4.info("**4. Deteksi Outlier**\n\n7 langkah Tukey (Median, Q1–Q3, IQR, Inner & Outer Fence).")

# ======================== MUAT KORPUS ========================
dokumen = muat_korpus(upload)
if not dokumen:
    st.warning("Belum ada dokumen. Simpan file .txt di folder 'korpus' atau upload lewat sidebar.")
    st.stop()

# Peringatan jika ada dokumen yang isinya identik
hash_ke_nama = {}
for nama, (_, h_md5) in dokumen.items():
    hash_ke_nama.setdefault(h_md5, []).append(nama)
for nama_list in hash_ke_nama.values():
    if len(nama_list) > 1:
        st.warning("Isi dokumen identik: " + ", ".join(nama_list) + ". Cek apakah terupload ganda.")

daftar_nama = list(dokumen.keys())

if mode == "Gabungan dokumen penulis":
    terpilih = st.sidebar.multiselect(
        "Pilih dokumen dari 1 penulis yang sama",
        options=daftar_nama,
        default=daftar_nama,
    )
    if not terpilih:
        st.info("Pilih minimal satu dokumen di sidebar.")
        st.stop()
else:
    terpilih = daftar_nama

semua = {nama: proses_teks(dokumen[nama][0]) for nama in terpilih}

if mode == "Per dokumen":
    analisis = {
        n: deteksi_outlier(b, min_fitur=min_fitur, abaikan_iqr_nol=abaikan_iqr_nol)
        for n, b in semua.items()
    }
    fence_g = None
    aktif_g = None
else:
    gabung = [{**b, "dokumen": n} for n, bs in semua.items() for b in bs]
    hasil_g, fence_g, aktif_g = deteksi_outlier(
        gabung, min_fitur=min_fitur, abaikan_iqr_nol=abaikan_iqr_nol
    )
    analisis = {
        n: ([h for h in hasil_g if h["dokumen"] == n], fence_g, aktif_g)
        for n in semua
    }

# ======================== 3 TAB UTAMA ========================
tab_ringkas, tab_analisis, tab_proses = st.tabs([
    "📋 Ringkasan Korpus",
    "🔍 Analisis Dokumen (7 Fitur & Outlier)",
    "⚙️ Inspeksi Proses per Paragraf",
])

with tab_ringkas:
    total_par = sum(len(h) for h, _, _ in analisis.values())
    total_out = sum(sum(x["is_outlier"] for x in h) for h, _, _ in analisis.values())
    dok_ada_out = sum(1 for h, _, _ in analisis.values() if any(x["is_outlier"] for x in h))

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Dokumen Dianalisis", len(terpilih))
    m2.metric("Total Paragraf", total_par)
    m3.metric("Dokumen dengan Outlier", f"{dok_ada_out} / {len(terpilih)}")
    m4.metric("Total Paragraf Outlier", total_out)

    st.subheader("Hasil Deteksi Seluruh Dokumen")
    ringkas = pd.DataFrame([
        {
            "Dokumen": n,
            "Jumlah Paragraf": len(h),
            "Mild Outlier": sum(x["level_outlier"] == "mild" for x in h),
            "Extreme Outlier": sum(x["level_outlier"] == "extreme" for x in h),
            "Total Outlier": sum(x["is_outlier"] for x in h),
            "Status Gaya": "Ada Outlier" if any(x["is_outlier"] for x in h) else "Konsisten",
            "Nomor Paragraf Outlier": ", ".join(f"P{x['paragraf']}" for x in h if x["is_outlier"]) or "-",
        }
        for n, (h, _, _) in analisis.items()
    ])
    st.dataframe(ringkas, hide_index=True, use_container_width=True)

    if fence_g is not None:
        st.subheader("Batas Outlier Gabungan (Mode Gabungan Penulis)")
        df_fg = tabel_fence_df(fence_g, aktif_g)
        kolom_angka = ["Median", "Q1", "Q3", "IQR", "Inner Bawah", "Inner Atas", "Outer Bawah", "Outer Atas"]
        st.dataframe(
            df_fg.style.format({k: "{:.5f}" for k in kolom_angka}),
            hide_index=True,
            use_container_width=True,
        )

with tab_analisis:
    pilih_dok = st.selectbox("Pilih dokumen untuk dianalisis detail:", terpilih, key="pilih_analisis")
    h, f, a = analisis[pilih_dok]
    tampilkan_analisis_dokumen(pilih_dok, h, f, a)

with tab_proses:
    st.subheader("Inspeksi Langkah Kerja untuk 1 Paragraf")
    st.caption(
        "Gunakan tab ini untuk menunjukkan secara langsung proses normalisasi huruf kecil, "
        "segmentasi kalimat, dan pengecekan 7 fitur terhadap Inner & Outer Fence."
    )

    col_p1, col_p2 = st.columns([2, 1])
    with col_p1:
        dok_inspeksi = st.selectbox("Pilih dokumen:", terpilih, key="pilih_inspeksi_dok")
    h_ins, f_ins, a_ins = analisis[dok_inspeksi]

    with col_p2:
        daftar_par = [
            f"Paragraf {x['paragraf']} ({x['level_outlier'].upper() if x['is_outlier'] else 'Normal'})"
            for x in h_ins
        ]
        idx_par = st.selectbox("Pilih paragraf:", range(len(h_ins)), format_func=lambda i: daftar_par[i])

    item = h_ins[idx_par]
    teks_asli = item["teks"]
    teks_lower = normalisasi(teks_asli)
    kalimat_list = pecah_kalimat(teks_lower)
    token_list = tokenisasi(teks_lower)

    # Langkah 1: Normalisasi
    st.markdown("**Tahap 1 — Normalisasi Teks (Huruf Besar → Huruf Kecil)**")
    k1, k2 = st.columns(2)
    with k1:
        st.caption("Teks Asli Paragraf")
        st.text_area("asli", teks_asli, height=140, disabled=True, label_visibility="collapsed")
    with k2:
        st.caption("Hasil Normalisasi (lowercase)")
        st.text_area("lower", teks_lower, height=140, disabled=True, label_visibility="collapsed")

    # Langkah 2: Segmentasi kalimat & token
    st.markdown("**Tahap 2 — Hasil Segmentasi Kalimat & Tokenisasi**")
    s1, s2, s3 = st.columns(3)
    s1.metric("Jumlah Kalimat", len(kalimat_list))
    s2.metric("Jumlah Kata (Token)", len(token_list))
    s3.metric("Jumlah Kata Unik (Type)", len(set(token_list)))

    with st.expander(f"Lihat daftar {len(kalimat_list)} kalimat hasil segmentasi"):
        for idx_k, kal in enumerate(kalimat_list, start=1):
            st.markdown(f"{idx_k}. {kal}")

    # Langkah 3 & 4: Ekstraksi 7 fitur vs batas fence
    st.markdown("**Tahap 3 & 4 — Nilai 7 Fitur Stilometri vs Batas Inner & Outer Fence**")
    cek_baris = []
    for fit in FITUR:
        d = f_ins[fit]
        cek_baris.append({
            "Fitur Stilometri": LABEL_FITUR[fit],
            "Nilai Paragraf": item[fit],
            "Inner Bawah": d["inner_bawah"],
            "Inner Atas": d["inner_atas"],
            "Outer Bawah": d["outer_bawah"],
            "Outer Atas": d["outer_atas"],
            "Status": item["status"][fit].upper(),
        })
    df_cek = pd.DataFrame(cek_baris)
    st.dataframe(
        df_cek.style.format({
            "Nilai Paragraf": "{:.5f}",
            "Inner Bawah": "{:.5f}",
            "Inner Atas": "{:.5f}",
            "Outer Bawah": "{:.5f}",
            "Outer Atas": "{:.5f}",
        }),
        hide_index=True,
        use_container_width=True,
    )