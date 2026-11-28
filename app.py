"""
UrbanSound8K Audio Classification
Dashboard Analisis dan Klasifikasi Suara Lingkungan Menggunakan Machine Learning

Penelitian : "Perbandingan Kinerja Algoritma Machine Learning dalam Klasifikasi Suara
              Lingkungan Menggunakan Ekstraksi Fitur MFCC dan Fitur Spektral"

Aplikasi ini TIDAK melatih ulang model apa pun. Semua angka evaluasi dibaca dari file
hasil eksperimen (folder `hasil/`) yang diekspor dari notebook penelitian. Prediksi audio
baru memakai model deployment E3-SVM (`model_urbansound8k_deployment.joblib`).

Jalankan:  streamlit run app.py
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import warnings
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import soundfile as sf
import streamlit as st
from joblib import load as joblib_load

# =====================================================================
# KONFIGURASI
# =====================================================================
st.set_page_config(
    page_title="UrbanSound8K Audio Classification",
    page_icon="🔊",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
HASIL_DIR = BASE_DIR / "hasil"
MODEL_PATH = BASE_DIR / "model_urbansound8k_deployment.joblib"

# --- Parameter audio (identik dengan Cell 1.3 notebook) ---
SAMPLE_RATE = 22050
N_FFT = 2048
HOP_LENGTH = 512
N_MFCC = 40
N_FEATURES_E3 = 84
MAX_DURASI_DETIK = 600  # pengaman teknis aplikasi (bukan bagian penelitian)

CLASS_NAMES = {
    0: "Air Conditioner",
    1: "Car Horn",
    2: "Children Playing",
    3: "Dog Bark",
    4: "Drilling",
    5: "Engine Idling",
    6: "Gun Shot",
    7: "Jackhammer",
    8: "Siren",
    9: "Street Music",
}
CLASS_ORDER = list(CLASS_NAMES.values())

SKENARIO = ["E1", "E2", "E3", "E4"]
SKENARIO_LABEL = {
    "E1": "E1: MFCC",
    "E2": "E2: MFCC + ZCR",
    "E3": "E3: MFCC + ZCR + RMS",
    "E4": "E4: MFCC + ZCR + RMS + Fitur Spektral",
}
MODEL_URUT = ["KNN", "SVM", "RF"]
MODEL_LABEL = {"KNN": "KNN", "SVM": "SVM (RBF)", "RF": "Random Forest"}
KONDISI_NOISE = ["Asli", "20 dB", "10 dB", "0 dB"]

# --- Palet warna konsisten ---
C_PRIMARY = "#2563EB"
WARNA_MODEL = {"KNN": "#F59E0B", "SVM": "#2563EB", "RF": "#10B981"}
WARNA_SKENARIO = {"E1": "#64748B", "E2": "#0EA5E9", "E3": "#2563EB", "E4": "#8B5CF6"}
WARNA_SALIENCE = {"Foreground": "#2563EB", "Background": "#F97316"}

METRIK_OPSI = {
    "Accuracy": ("accuracy_mean", "accuracy_std"),
    "Precision (macro)": ("precision_macro_mean", "precision_macro_std"),
    "Recall (macro)": ("recall_macro_mean", "recall_macro_std"),
    "Macro F1-score": ("f1_macro_mean", "f1_macro_std"),
    "Weighted F1-score": ("f1_weighted_mean", "f1_weighted_std"),
    "Waktu pelatihan (detik/fold)": ("t_latih_mean", "t_latih_std"),
    "Waktu prediksi (detik/fold)": ("t_prediksi_mean", "t_prediksi_std"),
    "Waktu total (detik/fold)": ("t_total_mean", "t_total_std"),
}

FILE_HASIL = {
    "bagian12_ringkasan_angka.json": "Ringkasan angka (Beranda)",
    "bagian9_model_terbaik.json": "Model terbaik & toleransi",
    "bagian9_hasil_12_eksperimen.csv": "Hasil 12 eksperimen",
    "bagian9_tabel_laporan.csv": "Tabel laporan (mean ± std)",
    "bagian9_metrik_per_fold.csv": "Metrik per fold",
    "bagian9_cm_model_terbaik.csv": "Confusion matrix model terbaik",
    "bagian9_laporan_per_kelas_terbaik.csv": "Laporan per kelas model terbaik",
    "bagian9_pengaruh_fitur.csv": "Pengaruh penambahan fitur",
    "bagian6_skenario_eksperimen.csv": "Definisi skenario fitur",
    "distribusi_kelas.csv": "Distribusi kelas",
    "bagian11A_salience_12_kondisi.csv": "Foreground/background (12 kondisi)",
    "bagian11A_salience_per_kategori.csv": "Foreground/background per kategori",
    "bagian11B_tabel_laporan.csv": "Noise: tabel laporan",
    "bagian11B_penurunan_vs_asli.csv": "Noise: penurunan vs asli",
    "bagian11B_recall_per_kelas.csv": "Noise: recall per kelas",
    "bagian11B_distribusi_prediksi.csv": "Noise: distribusi prediksi (opsional)",
    "bagian11C_pasangan_kelas.csv": "Pasangan kelas tertukar",
    "bagian11D_sensitivitas_fsid.csv": "Sensitivitas fsID",
}

GALERI_PNG = {
    "bagian2_distribusi_dasar.png": "Distribusi dasar dataset",
    "bagian2_salience_per_kelas.png": "Salience per kelas",
    "bagian3_waveform_per_kelas.png": "Waveform per kelas",
    "bagian3_melspectrogram_per_kelas.png": "Mel-spectrogram per kelas",
    "bagian5_boxplot_fitur_per_kelas.png": "Boxplot fitur per kelas",
    "bagian7_skema_cross_validation.png": "Skema cross-validation",
    "bagian10_bar_accuracy.png": "Accuracy 12 kondisi",
    "bagian10_bar_macro_f1.png": "Macro F1 12 kondisi",
    "bagian10_perbandingan_kombinasi_fitur.png": "Perbandingan kombinasi fitur",
    "bagian10_performa_per_fold.png": "Performa per fold",
    "bagian10_cm_model_terbaik.png": "Confusion matrix model terbaik",
    "bagian11A_foreground_background.png": "Foreground vs background",
    "bagian11B_performa_vs_noise.png": "Performa vs noise",
    "bagian11C_analisis_kesalahan.png": "Analisis kesalahan klasifikasi",
}

MENU = [
    "🏠 Beranda",
    "📊 Perbandingan Model",
    "🧩 Analisis Kombinasi Fitur",
    "🎯 Evaluasi Klasifikasi",
    "🔬 Analisis Tambahan",
    "🎧 Prediksi Audio",
]

# =====================================================================
# STYLE
# =====================================================================
st.markdown(
    """
    <style>
    .block-container {padding-top: 1.6rem; max-width: 1280px;}
    .hero {padding: 1.5rem 1.8rem; border-radius: 16px; color: #ffffff;
           background: linear-gradient(135deg, #1E3A8A 0%, #2563EB 60%, #38BDF8 100%);
           margin-bottom: 1.2rem;}
    .hero .judul {font-size: 1.9rem; font-weight: 700; line-height: 1.25; margin: 0;}
    .hero .sub {font-size: 1.02rem; opacity: .93; margin-top: .35rem;}
    .hero .peneliti {font-size: .86rem; opacity: .85; margin-top: .7rem;}
    [data-testid="stMetric"] {background: rgba(148,163,184,.12);
        border: 1px solid rgba(148,163,184,.30); padding: .75rem 1rem; border-radius: 12px;}
    .hasil-card {border-radius: 16px; padding: 1.3rem 1.6rem; color: #ffffff;
        background: linear-gradient(135deg, #065F46 0%, #10B981 100%); margin: .6rem 0 1rem 0;}
    .hasil-card .lbl {font-size: .85rem; opacity: .9; letter-spacing: .04em; text-transform: uppercase;}
    .hasil-card .kategori {font-size: 2.4rem; font-weight: 800; letter-spacing: .02em; margin: .1rem 0 .5rem 0;}
    .hasil-card .meta {font-size: .95rem; line-height: 1.7;}
    .catatan {font-size: .86rem; opacity: .85;}
    </style>
    """,
    unsafe_allow_html=True,
)

# =====================================================================
# UTILITAS FORMAT
# =====================================================================


def idn(x, d: int = 4) -> str:
    """Format angka gaya Indonesia (koma desimal)."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    return f"{x:.{d}f}".replace(".", ",")


def sgn(x, d: int = 4) -> str:
    """Angka bertanda gaya Indonesia, mis. +0,0052."""
    return f"{x:+.{d}f}".replace(".", ",")


def pct(x, d: int = 1) -> str:
    return f"{x * 100:.{d}f}%".replace(".", ",")


def idn_int(x) -> str:
    return f"{int(x):,}".replace(",", ".")


def tata(fig: go.Figure, tinggi: int = 420, judul: str | None = None) -> go.Figure:
    fig.update_layout(
        height=tinggi,
        title=dict(text=judul, x=0, font=dict(size=16)) if judul else None,
        margin=dict(l=10, r=10, t=50 if judul else 20, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        separators=",.",
    )
    return fig


def tampil_plot(fig: go.Figure, **kw) -> None:
    st.plotly_chart(fig, width="stretch", **kw)


# =====================================================================
# PEMUATAN FILE HASIL (cache; tidak ada data pengganti)
# =====================================================================


def _mtime(path: Path) -> float:
    return path.stat().st_mtime if path.exists() else -1.0


@st.cache_data(show_spinner=False)
def _baca_csv(path: str, mtime: float, **kw) -> pd.DataFrame | None:
    """Kunci cache = path + waktu modifikasi, sehingga file yang diganti otomatis dimuat ulang."""
    p = Path(path)
    return pd.read_csv(p, **kw) if p.exists() else None


@st.cache_data(show_spinner=False)
def _baca_json(path: str, mtime: float) -> dict | None:
    p = Path(path)
    if not p.exists():
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def muat_csv(nama: str, **kw) -> pd.DataFrame | None:
    p = HASIL_DIR / nama
    return _baca_csv(str(p), _mtime(p), **kw)


def muat_json(nama: str) -> dict | None:
    p = HASIL_DIR / nama
    return _baca_json(str(p), _mtime(p))


def butuh(*nama_file: str, opsional: bool = False) -> bool:
    """True jika semua file ada. Jika tidak, tampilkan peringatan jelas (tanpa data pengganti)."""
    hilang = [n for n in nama_file if not (HASIL_DIR / n).exists()]
    if hilang and not opsional:
        st.warning(
            "File hasil penelitian berikut tidak ditemukan di folder `hasil/`, sehingga bagian ini "
            "tidak dapat ditampilkan:\n\n" + "\n".join(f"- `{n}`" for n in hilang)
        )
    return not hilang


def pilah_kondisi(df: pd.DataFrame, kolom: str = "kondisi") -> pd.DataFrame:
    df = df.copy()
    if kolom in df.columns and "skenario" not in df.columns:
        df["skenario"] = df[kolom].str.split("-").str[0]
        df["model"] = df[kolom].str.split("-").str[1]
    return df


def urut_hasil12(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["skenario"] = pd.Categorical(df["skenario"], SKENARIO, ordered=True)
    df["model"] = pd.Categorical(df["model"], MODEL_URUT, ordered=True)
    return df.sort_values(["skenario", "model"]).reset_index(drop=True)


def parse_pm(teks: str) -> tuple[float, float]:
    """'0.6798 ± 0.0534' -> (0.6798, 0.0534)."""
    m = re.match(r"\s*([0-9.]+)\s*±\s*([0-9.]+)", str(teks))
    if not m:
        return (np.nan, np.nan)
    return float(m.group(1)), float(m.group(2))


def model_terbaik_dari_hasil(h12: pd.DataFrame) -> str:
    return h12.loc[h12["f1_macro_mean"].idxmax(), "kondisi"]


# =====================================================================
# AUDIO: PREPROCESSING & EKSTRAKSI FITUR
# (salinan IDENTIK dari notebook: Cell 4.1 `muat_audio` dan Cell 5.1 `ekstrak_fitur_sinyal`)
# =====================================================================

FITUR_MFCC = [f"mfcc_mean_{i:02d}" for i in range(1, N_MFCC + 1)] + [
    f"mfcc_std_{i:02d}" for i in range(1, N_MFCC + 1)
]
FITUR_ZCR = ["zcr_mean", "zcr_std"]
FITUR_RMS = ["rms_mean", "rms_std"]
FITUR_CENTROID = ["centroid_mean", "centroid_std"]
FITUR_BANDWIDTH = ["bandwidth_mean", "bandwidth_std"]
FITUR_ROLLOFF = ["rolloff_mean", "rolloff_std"]
FITUR_TAMBAHAN = FITUR_ZCR + FITUR_RMS + FITUR_CENTROID + FITUR_BANDWIDTH + FITUR_ROLLOFF
NAMA_FITUR = FITUR_MFCC + FITUR_TAMBAHAN  # 90 fitur, urutan ekstraksi di notebook
NAMA_FITUR_E3 = FITUR_MFCC + FITUR_ZCR + FITUR_RMS  # 84 fitur skenario E3


class AudioTidakValid(Exception):
    """Dilempar jika sinyal audio kosong atau mengandung NaN/Inf."""

    pass


def muat_audio(path, sr=SAMPLE_RATE, panjang_min=N_FFT):
    """
    Memuat dan memvalidasi satu file audio.
      1. Baca WAV -> mono -> resample ke `sr` (librosa.load), float32.
      2. Validasi: tidak kosong, tidak ada NaN/Inf.
      3. Zero-padding HANYA jika panjang sinyal < `panjang_min`.
      4. TIDAK ada normalisasi amplitudo (RMS dipakai sebagai fitur).
    Return : (y, info)
    """
    y, _ = librosa.load(path, sr=sr, mono=True)

    if y.size == 0:
        raise AudioTidakValid("sinyal kosong (0 sampel)")
    if not np.isfinite(y).all():
        raise AudioTidakValid("sinyal mengandung NaN atau Inf")

    n_asli = int(y.size)
    dipad = False
    if y.size < panjang_min:
        y = np.pad(y, (0, panjang_min - y.size), mode="constant")
        dipad = True

    y = np.ascontiguousarray(y, dtype=np.float32)
    info = {
        "n_sampel_proses": n_asli,
        "n_sampel_akhir": int(y.size),
        "dipad": dipad,
        "senyap_total": bool(np.max(np.abs(y)) == 0.0),
    }
    return y, info


def ekstrak_fitur_sinyal(y, sr=SAMPLE_RATE):
    """
    Mengubah satu sinyal audio (mono, float32) menjadi vektor 90 fitur.
    Urutan hasil mengikuti NAMA_FITUR. Std memakai ddof=0.
    """
    S = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP_LENGTH))

    mel = librosa.feature.melspectrogram(S=S**2, sr=sr, n_mels=128)
    mfcc = librosa.feature.mfcc(S=librosa.power_to_db(mel), n_mfcc=N_MFCC)

    zcr = librosa.feature.zero_crossing_rate(y, frame_length=N_FFT, hop_length=HOP_LENGTH)
    rms = librosa.feature.rms(y=y, frame_length=N_FFT, hop_length=HOP_LENGTH)

    cen = librosa.feature.spectral_centroid(S=S, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH)
    bw = librosa.feature.spectral_bandwidth(S=S, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH)
    rol = librosa.feature.spectral_rolloff(S=S, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH)

    ringkas = []
    for f in (zcr, rms, cen, bw, rol):
        ringkas += [float(f.mean()), float(f.std())]

    vektor = np.concatenate([mfcc.mean(axis=1), mfcc.std(axis=1), ringkas]).astype(np.float64)
    return vektor


def fitur_e3_dari_vektor(vektor90: np.ndarray, nama_fitur_model: list[str]) -> np.ndarray:
    """Ambil 84 fitur skenario E3 sesuai URUTAN nama fitur yang tersimpan di model."""
    idx = {n: i for i, n in enumerate(NAMA_FITUR)}
    return vektor90[[idx[n] for n in nama_fitur_model]]


# =====================================================================
# MODEL DEPLOYMENT
# =====================================================================


@st.cache_resource(show_spinner="Memuat model deployment...")
def _muat_model_cached(path: str, mtime: float):
    """Return (artefak, pesan_error, daftar_peringatan). Model dimuat sekali dengan Joblib."""
    if not MODEL_PATH.exists():
        return None, f"File model `{MODEL_PATH.name}` tidak ditemukan di folder project.", []
    peringatan: list[str] = []
    try:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            artefak = joblib_load(MODEL_PATH)
        for item in w:
            if "version" in str(item.message).lower():
                peringatan.append(str(item.message))
    except Exception as e:  # noqa: BLE001
        return None, f"Model gagal dimuat: {type(e).__name__}: {e}", []

    try:
        pipe = artefak["pipeline"]
        nama = list(artefak["feature_names"])
        assert len(nama) == N_FEATURES_E3 == pipe.n_features_in_, "jumlah fitur model != 84"
        assert nama == NAMA_FITUR_E3, "urutan/nama fitur model tidak sama dengan skenario E3"
        assert list(pipe.classes_) == list(CLASS_NAMES.keys()), "urutan kelas model tidak sesuai"
        cfg = artefak.get("audio_config", {})
        for k, v in {"sample_rate": SAMPLE_RATE, "n_fft": N_FFT, "hop_length": HOP_LENGTH,
                     "n_mfcc": N_MFCC}.items():
            assert cfg.get(k, v) == v, f"parameter audio model ({k}) berbeda dengan aplikasi"
    except Exception as e:  # noqa: BLE001
        return None, f"Model tidak valid: {e}", []
    return artefak, None, peringatan


def muat_model():
    return _muat_model_cached(str(MODEL_PATH), _mtime(MODEL_PATH))


# =====================================================================
# HALAMAN 1 - BERANDA
# =====================================================================


def halaman_beranda() -> None:
    st.markdown(
        """
        <div class="hero">
          <div class="judul">UrbanSound8K Audio Classification</div>
          <div class="sub">Dashboard Analisis dan Klasifikasi Suara Lingkungan Menggunakan Machine Learning</div>
          <div class="peneliti"><b>Perbandingan Kinerja Algoritma Machine Learning dalam Klasifikasi Suara
          Lingkungan Menggunakan Ekstraksi Fitur MFCC dan Fitur Spektral</b></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    h12 = muat_csv("bagian9_hasil_12_eksperimen.csv")
    dist = muat_csv("distribusi_kelas.csv")

    total_audio = idn_int(dist["jumlah"].sum()) if dist is not None else "—"
    n_kelas = str(dist["classID"].nunique()) if dist is not None else "—"
    n_algo = str(h12["model"].nunique()) if h12 is not None else "—"
    n_kond = str(len(h12)) if h12 is not None else "—"

    c = st.columns(5)
    c[0].metric("Dataset", "UrbanSound8K")
    c[1].metric("Jumlah audio", total_audio)
    c[2].metric("Kategori suara", n_kelas)
    c[3].metric("Algoritma", n_algo)
    c[4].metric("Kondisi eksperimen", n_kond)
    st.caption(
        "Sampling rate 22.050 Hz · 40 koefisien MFCC · evaluasi 10-fold cross-validation "
        "berdasarkan predefined folds."
    )

    # ------------------ ringkasan hasil ------------------
    st.subheader("Ringkasan Hasil Penelitian")
    ringkas = muat_json("bagian12_ringkasan_angka.json")
    if ringkas and "metrik_model_terbaik" in ringkas:
        kode = ringkas["model_terbaik_macro_f1"]
        m = ringkas["metrik_model_terbaik"]
        nilai = {k: (v[0], v[1]) for k, v in m.items()}
        sumber = "bagian12_ringkasan_angka.json"
    elif h12 is not None:
        kode = model_terbaik_dari_hasil(h12)
        r = h12.set_index("kondisi").loc[kode]
        nilai = {
            "accuracy": (r["accuracy_mean"], r["accuracy_std"]),
            "precision_macro": (r["precision_macro_mean"], r["precision_macro_std"]),
            "recall_macro": (r["recall_macro_mean"], r["recall_macro_std"]),
            "f1_macro": (r["f1_macro_mean"], r["f1_macro_std"]),
            "f1_weighted": (r["f1_weighted_mean"], r["f1_weighted_std"]),
        }
        sumber = "bagian9_hasil_12_eksperimen.csv"
    else:
        st.warning(
            "File `bagian12_ringkasan_angka.json` dan `bagian9_hasil_12_eksperimen.csv` tidak ditemukan. "
            "Ringkasan hasil tidak dapat ditampilkan."
        )
        nilai, kode, sumber = None, None, None

    if nilai:
        skn, algo = kode.split("-")
        a, b = st.columns(2)
        a.metric("Algoritma terbaik (macro F1)", MODEL_LABEL.get(algo, algo))
        b.metric("Skenario fitur terbaik", SKENARIO_LABEL.get(skn, skn))
        cols = st.columns(5)
        for col, (kunci, nama) in zip(
            cols,
            [("accuracy", "Accuracy"), ("f1_macro", "Macro F1-score"), ("f1_weighted", "Weighted F1-score"),
             ("precision_macro", "Precision (macro)"), ("recall_macro", "Recall (macro)")],
        ):
            col.metric(nama, idn(nilai[kunci][0]))
            col.caption(f"± {idn(nilai[kunci][1])} (std antar fold)")
        st.caption(
            f"Model terbaik **{kode}** berdasarkan rata-rata macro F1 pada 10 fold. "
            f"Seluruh angka dibaca dari `{sumber}`."
        )

        if h12 is not None:
            h = urut_hasil12(pilah_kondisi(h12))
            kedua = h.sort_values("f1_macro_mean", ascending=False).iloc[1]
            selisih = h["f1_macro_mean"].max() - kedua["f1_macro_mean"]
            st.info(
                f"**Catatan interpretasi:** peringkat kedua adalah **{kedua['kondisi']}** dengan macro F1 "
                f"{idn(kedua['f1_macro_mean'])} (selisih {idn(selisih)}). Selisih sekecil ini jauh di bawah "
                "variasi antar fold, sehingga model-model teratas sebaiknya dibaca sebagai **setara**, "
                "bukan sebagai bukti satu algoritma pasti lebih baik."
            )

    # ------------------ distribusi kategori ------------------
    st.subheader("Distribusi Sepuluh Kategori Suara")
    if butuh("distribusi_kelas.csv"):
        d = dist.copy()
        d["Kategori"] = d["classID"].map(CLASS_NAMES)
        d = d.sort_values("classID")
        fig = px.bar(
            d, x="Kategori", y="jumlah", text="jumlah", category_orders={"Kategori": CLASS_ORDER},
            color_discrete_sequence=[C_PRIMARY], hover_data={"persen": ":.2f", "classID": True},
            labels={"jumlah": "Jumlah audio", "persen": "Persentase (%)", "classID": "Class ID"},
        )
        fig.update_traces(textposition="outside")
        tampil_plot(tata(fig, 380))
        kecil = d.nsmallest(3, "jumlah")
        st.caption(
            "Distribusi kelas **tidak seimbang**: kelas dengan audio paling sedikit adalah "
            + ", ".join(f"{r.Kategori} ({idn_int(r.jumlah)})" for r in kecil.itertuples())
            + ". Karena itu macro F1 dipakai sebagai kriteria utama pemilihan model."
        )

    # ------------------ tujuan & manfaat ------------------
    st.subheader("Tujuan dan Manfaat Penelitian")
    t1, t2 = st.columns(2)
    with t1:
        st.markdown(
            """
            **Tujuan**
            - Membandingkan KNN, SVM (RBF), dan Random Forest pada klasifikasi suara lingkungan.
            - Menguji pengaruh penambahan ZCR, RMS, dan fitur spektral terhadap MFCC.
            - Mengidentifikasi kategori suara yang mudah dan sulit dikenali.
            - Menganalisis foreground/background, noise, dan pasangan kelas yang sering tertukar.
            """
        )
    with t2:
        st.markdown(
            """
            **Manfaat**
            - Dasar pemilihan algoritma dan kombinasi fitur untuk klasifikasi suara lingkungan.
            - Gambaran batas kemampuan model klasik berbasis fitur ringkas (mean dan std).
            - Aplikasi demonstrasi untuk mencoba klasifikasi audio baru secara interaktif.
            """
        )

    # ------------------ galeri PNG ------------------
    tersedia = {k: v for k, v in GALERI_PNG.items() if (HASIL_DIR / k).exists()}
    with st.expander("🖼️ Galeri visualisasi hasil penelitian (gambar dari notebook)"):
        if tersedia:
            pilih = st.selectbox("Pilih gambar", list(tersedia), format_func=lambda k: tersedia[k])
            st.image(str(HASIL_DIR / pilih), width="stretch")
        else:
            st.info("Tidak ada file PNG hasil penelitian di folder `hasil/`.")


# =====================================================================
# HALAMAN 2 - PERBANDINGAN MODEL
# =====================================================================


def _grafik_metrik(df: pd.DataFrame, nama_metrik: str, log_y: bool = False, tinggi: int = 430) -> go.Figure:
    kol_m, kol_s = METRIK_OPSI[nama_metrik]
    fig = px.bar(
        df, x="skenario", y=kol_m, color="model", barmode="group", error_y=kol_s,
        color_discrete_map=WARNA_MODEL,
        category_orders={"skenario": SKENARIO, "model": MODEL_URUT},
        labels={kol_m: nama_metrik, "skenario": "Skenario fitur", "model": "Algoritma"},
        text=df[kol_m].map(lambda v: idn(v, 3)),
    )
    fig.update_traces(textposition="outside", cliponaxis=False)
    if log_y:
        fig.update_yaxes(type="log")
    elif not nama_metrik.startswith("Waktu"):
        fig.update_yaxes(range=[0, 1])
    return tata(fig, tinggi)


def halaman_perbandingan() -> None:
    st.title("📊 Perbandingan Model")
    st.caption("Perbandingan KNN, SVM (RBF), dan Random Forest pada empat skenario fitur (10-fold CV).")
    if not butuh("bagian9_hasil_12_eksperimen.csv"):
        return

    h12 = urut_hasil12(pilah_kondisi(muat_csv("bagian9_hasil_12_eksperimen.csv")))
    laporan = muat_csv("bagian9_tabel_laporan.csv")
    n_fitur = {}
    if laporan is not None and {"Kondisi", "Jml fitur"} <= set(laporan.columns):
        n_fitur = dict(zip(laporan["Kondisi"], laporan["Jml fitur"]))

    # ---------------- kontrol ----------------
    k1, k2 = st.columns([2, 2])
    pilih_skn = k1.multiselect("Filter skenario fitur", SKENARIO, default=SKENARIO,
                               format_func=lambda s: SKENARIO_LABEL[s])
    metrik = k2.selectbox("Metrik yang dibandingkan", list(METRIK_OPSI), index=3)
    if not pilih_skn:
        st.info("Pilih minimal satu skenario fitur.")
        return
    df = h12[h12["skenario"].isin(pilih_skn)]

    # ---------------- tabel ----------------
    st.subheader("Tabel Hasil Eksperimen")
    tampil_std = st.checkbox("Tampilkan ± standard deviasi antar fold", value=True)

    peringkat = h12["f1_macro_mean"].rank(ascending=False, method="min").astype(int)
    peringkat.index = h12["kondisi"]

    def pm(m, s, d=4):
        return f"{idn(m, d)} ± {idn(s, d)}" if tampil_std else idn(m, d)

    tabel = pd.DataFrame(
        {
            "Peringkat (macro F1)": df["kondisi"].map(peringkat),
            "Algoritma": df["model"].astype(str).map(MODEL_LABEL),
            "Skenario": df["skenario"].astype(str),
            "Jml fitur": df["kondisi"].map(n_fitur) if n_fitur else "—",
            "Accuracy": [pm(a, b) for a, b in zip(df["accuracy_mean"], df["accuracy_std"])],
            "Precision": [pm(a, b) for a, b in zip(df["precision_macro_mean"], df["precision_macro_std"])],
            "Recall": [pm(a, b) for a, b in zip(df["recall_macro_mean"], df["recall_macro_std"])],
            "Macro F1": [pm(a, b) for a, b in zip(df["f1_macro_mean"], df["f1_macro_std"])],
            "Weighted F1": [pm(a, b) for a, b in zip(df["f1_weighted_mean"], df["f1_weighted_std"])],
            "Waktu latih (dtk/fold)": [pm(a, b, 3) for a, b in zip(df["t_latih_mean"], df["t_latih_std"])],
            "Waktu prediksi (dtk/fold)": [pm(a, b, 3) for a, b in zip(df["t_prediksi_mean"], df["t_prediksi_std"])],
        }
    )
    st.dataframe(tabel, width="stretch", hide_index=True)
    st.caption(
        "Precision dan recall memakai macro average. Peringkat dihitung dari seluruh 12 kondisi. "
        "Waktu diukur pada CPU Kaggle (RF memakai 4 core, KNN dan SVM 1 core), sehingga angka absolut "
        "bergantung perangkat."
    )

    # ---------------- grafik ----------------
    st.subheader("Visualisasi Perbandingan")
    tabs = st.tabs(["Metrik pilihan", "Accuracy", "Macro F1", "Weighted F1", "Waktu komputasi"])
    with tabs[0]:
        is_waktu = metrik.startswith("Waktu")
        log_y = st.checkbox("Skala logaritmik", value=is_waktu, key="log_pilihan") if is_waktu else False
        tampil_plot(_grafik_metrik(df, metrik, log_y), key="pilihan")
    with tabs[1]:
        tampil_plot(_grafik_metrik(df, "Accuracy"), key="acc")
    with tabs[2]:
        tampil_plot(_grafik_metrik(df, "Macro F1-score"), key="f1m")
    with tabs[3]:
        tampil_plot(_grafik_metrik(df, "Weighted F1-score"), key="f1w")
    with tabs[4]:
        pilih_w = st.radio("Komponen waktu", ["Waktu total (detik/fold)", "Waktu pelatihan (detik/fold)",
                                              "Waktu prediksi (detik/fold)"], horizontal=True)
        log_w = st.checkbox("Skala logaritmik", value=True, key="log_waktu")
        tampil_plot(_grafik_metrik(df, pilih_w, log_w), key="waktu")
    st.caption(
        "Error bar = standard deviasi antar 10 fold. Error bar yang tumpang tindih **tidak** boleh dibaca "
        "sebagai perbedaan nyata."
    )

    # ---------------- interpretasi ----------------
    st.subheader("Model dengan Performa Terbaik")
    urut = h12.sort_values("f1_macro_mean", ascending=False).reset_index(drop=True)
    terbaik, kedua = urut.iloc[0], urut.iloc[1]
    selisih = terbaik["f1_macro_mean"] - kedua["f1_macro_mean"]
    json_best = muat_json("bagian9_model_terbaik.json") or {}
    toleransi = json_best.get("toleransi_f1", 0.01)

    teks = [
        f"**{terbaik['kondisi']}** memiliki macro F1 tertinggi: {idn(terbaik['f1_macro_mean'])} "
        f"± {idn(terbaik['f1_macro_std'])} (accuracy {idn(terbaik['accuracy_mean'])}).",
        f"Peringkat kedua: **{kedua['kondisi']}** ({idn(kedua['f1_macro_mean'])}); selisih {idn(selisih)}"
        + (f", masih di bawah toleransi kesetaraan {idn(toleransi, 2)}." if selisih < toleransi else "."),
    ]
    mf = muat_csv("bagian9_metrik_per_fold.csv")
    if mf is not None:
        a_s, a_m = terbaik["skenario"], terbaik["model"]
        b_s, b_m = kedua["skenario"], kedua["model"]
        fa = mf[(mf.skenario == a_s) & (mf.model == a_m)].sort_values("fold")["f1_macro"].to_numpy()
        fb = mf[(mf.skenario == b_s) & (mf.model == b_m)].sort_values("fold")["f1_macro"].to_numpy()
        if len(fa) == len(fb) and len(fa):
            menang = int((fa > fb).sum())
            teks.append(
                f"{terbaik['kondisi']} lebih tinggi dari {kedua['kondisi']} hanya pada {menang} dari {len(fa)} fold, "
                "sehingga keunggulannya tidak konsisten."
            )
    rentang = h12.groupby("model", observed=True)["f1_macro_mean"].agg(["min", "max"])
    if {"KNN", "SVM", "RF"} <= set(rentang.index):
        teks.append(
            f"KNN paling rendah (macro F1 {idn(rentang.loc['KNN','min'],3)}–{idn(rentang.loc['KNN','max'],3)}), "
            f"sedangkan SVM ({idn(rentang.loc['SVM','min'],3)}–{idn(rentang.loc['SVM','max'],3)}) dan Random Forest "
            f"({idn(rentang.loc['RF','min'],3)}–{idn(rentang.loc['RF','max'],3)}) berada pada kisaran yang berdekatan."
        )
    if json_best.get("paling_efisien"):
        teks.append(
            f"Kondisi paling efisien dalam toleransi {idn(toleransi,2)} dari macro F1 terbaik: "
            f"**{json_best['paling_efisien']}**; tercepat mutlak: {json_best.get('tercepat','—')}."
        )
    st.success("\n\n".join(f"- {t}" for t in teks))
    st.caption(
        "Model tidak dituning (hyperparameter tetap) dan dipilih dari 12 kandidat pada CV yang sama dengan yang "
        "dilaporkan. Hasil di halaman ini dibaca langsung dari file eksperimen, tidak dihitung ulang."
    )


# =====================================================================
# HALAMAN 3 - ANALISIS KOMBINASI FITUR
# =====================================================================


def halaman_fitur() -> None:
    st.title("🧩 Analisis Kombinasi Fitur")
    st.caption("Apakah penambahan ZCR, RMS, dan fitur spektral benar-benar meningkatkan performa?")
    if not butuh("bagian9_hasil_12_eksperimen.csv", "bagian9_pengaruh_fitur.csv"):
        return

    h12 = urut_hasil12(pilah_kondisi(muat_csv("bagian9_hasil_12_eksperimen.csv")))
    efek = muat_csv("bagian9_pengaruh_fitur.csv")

    # ---------------- tabel jumlah fitur ----------------
    st.subheader("Empat Skenario Kombinasi Fitur")
    skn = muat_csv("bagian6_skenario_eksperimen.csv")
    if skn is not None and {"Skenario", "Kelompok fitur", "Jumlah fitur"} <= set(skn.columns):
        t = skn[["Skenario", "Kelompok fitur", "Jumlah fitur"]].copy()
        t["Penambahan dari skenario sebelumnya"] = t["Jumlah fitur"].diff().fillna(0).astype(int).map(
            lambda v: "—" if v == 0 else f"+{v}"
        )
        t["Kelompok fitur"] = t["Kelompok fitur"].str.replace("CENTROID + BANDWIDTH + ROLLOFF",
                                                              "Spectral (Centroid, Bandwidth, Rolloff)")
        st.dataframe(t, width="stretch", hide_index=True)
    else:
        laporan = muat_csv("bagian9_tabel_laporan.csv")
        if laporan is not None and "Jml fitur" in laporan.columns:
            t = laporan.assign(Skenario=laporan["Kondisi"].str[:2])[["Skenario", "Jml fitur"]].drop_duplicates()
            st.dataframe(t, width="stretch", hide_index=True)
        else:
            st.warning("File `bagian6_skenario_eksperimen.csv` tidak ditemukan; tabel jumlah fitur tidak dapat ditampilkan.")

    # ---------------- grafik perubahan ----------------
    metrik_pilih = st.radio("Metrik", ["Macro F1-score", "Accuracy"], horizontal=True)
    kol = METRIK_OPSI[metrik_pilih][0]

    g1, g2 = st.columns(2)
    with g1:
        rata = h12.groupby("skenario", observed=True)[kol].mean().reset_index()
        fig = go.Figure()
        for m in MODEL_URUT:
            s = h12[h12["model"] == m]
            fig.add_trace(go.Scatter(x=s["skenario"].astype(str), y=s[kol], mode="lines+markers",
                                     name=MODEL_LABEL[m], line=dict(color=WARNA_MODEL[m], width=2.5)))
        fig.add_trace(go.Scatter(x=rata["skenario"].astype(str), y=rata[kol], mode="lines+markers",
                                 name="Rata-rata 3 algoritma",
                                 line=dict(color="#94A3B8", width=2.5, dash="dash")))
        fig.update_yaxes(title=metrik_pilih)
        fig.update_xaxes(title="Skenario fitur", categoryorder="array", categoryarray=SKENARIO)
        tampil_plot(tata(fig, 400, f"Perubahan {metrik_pilih} per skenario"))
    with g2:
        pv = h12.pivot(index="model", columns="skenario", values=kol).reindex(MODEL_URUT)
        fig = px.imshow(pv.values, x=[str(c) for c in pv.columns], y=[MODEL_LABEL[m] for m in pv.index],
                        text_auto=".4f", aspect="auto", color_continuous_scale="Blues",
                        labels=dict(x="Skenario fitur", y="Algoritma", color=metrik_pilih))
        fig.update_xaxes(side="bottom")
        tampil_plot(tata(fig, 400, f"Perbandingan KNN, SVM, RF ({metrik_pilih})"))

    # ---------------- peningkatan / penurunan ----------------
    st.subheader("Peningkatan atau Penurunan Macro F1 Setelah Penambahan Fitur")
    e = efek.copy()
    e["Perubahan"] = e["perubahan"].str.replace("->", "→", regex=False)
    e["Penambahan"] = e["perubahan"].map({"E1->E2": "+ZCR", "E2->E3": "+RMS", "E3->E4": "+Centroid, Bandwidth, Rolloff"})
    e["Algoritma"] = e["model"].map(MODEL_LABEL)
    fig = px.bar(
        e, x="Perubahan", y="selisih_rata2", color="model", barmode="group", error_y="std",
        color_discrete_map=WARNA_MODEL, category_orders={"model": MODEL_URUT},
        text=[f"{n}/10 fold naik" for n in e["fold_naik"]],
        hover_data={"Penambahan": True, "fold_naik": True, "fold_turun": True, "std": ":.4f"},
        labels={"selisih_rata2": "Selisih macro F1 (rata-rata 10 fold)", "model": "Algoritma"},
    )
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.add_hline(y=0, line_color="#64748B", line_width=1)
    tampil_plot(tata(fig, 420))
    st.caption("Error bar = standard deviasi selisih antar fold. Teks pada batang = jumlah fold yang naik.")

    ef_tampil = e[["Algoritma", "Perubahan", "Penambahan", "selisih_rata2", "std", "fold_naik", "fold_turun"]].copy()
    ef_tampil["selisih_rata2"] = ef_tampil["selisih_rata2"].map(sgn)
    ef_tampil["std"] = ef_tampil["std"].map(lambda v: idn(v))
    ef_tampil.columns = ["Algoritma", "Perubahan skenario", "Fitur yang ditambahkan", "Selisih rata-rata",
                         "Std selisih", "Fold naik", "Fold turun"]
    with st.expander("Lihat tabel lengkap pengaruh penambahan fitur"):
        st.dataframe(ef_tampil, width="stretch", hide_index=True)

    # ---------------- interpretasi ----------------
    st.subheader("Interpretasi")
    poin = []
    for perubahan, nama in [("E1->E2", "ZCR (E1→E2)"), ("E2->E3", "RMS (E2→E3)"),
                            ("E3->E4", "tiga fitur spektral (E3→E4)")]:
        s = efek[efek["perubahan"] == perubahan]
        if s.empty:
            continue
        rincian = ", ".join(f"{r.model} {sgn(r.selisih_rata2)}" for r in s.itertuples())
        poin.append(f"Penambahan **{nama}**: {rincian}.")
    kecil = int((efek["selisih_rata2"].abs() < efek["std"]).sum())
    poin.append(
        f"Pada **{kecil} dari {len(efek)}** perubahan, besar selisih rata-rata lebih kecil daripada standard deviasi "
        "antar fold. Selisih sekecil ini kecil dibanding variasi antar fold dan **tidak dapat disebut signifikan**."
    )
    konsisten = efek[(efek["fold_turun"] >= 8) | (efek["fold_naik"] >= 8)]
    for r in konsisten.itertuples():
        arah = "turun" if r.fold_turun >= 8 else "naik"
        n = r.fold_turun if arah == "turun" else r.fold_naik
        poin.append(
            f"**{r.model} {r.perubahan.replace('->', '→')}** {arah} pada {n} dari 10 fold "
            f"(rata-rata {sgn(r.selisih_rata2)})."
        )
    rata_skn = h12.groupby("skenario", observed=True)["f1_macro_mean"].mean()
    poin.append(
        "Rata-rata macro F1 tiga algoritma tertinggi pada skenario **"
        + str(rata_skn.idxmax()) + "** (" + idn(rata_skn.max()) + ")."
    )
    st.info("\n\n".join(f"- {p}" for p in poin))
    st.caption(
        "Tiga fitur spektral (centroid, bandwidth, rolloff) ditambahkan sekaligus pada E4, sehingga efek "
        "masing-masing fitur tidak dapat dipisahkan. Penjelasan penyebab (misalnya redundansi dengan MFCC) "
        "belum diuji dalam penelitian."
    )


# =====================================================================
# HALAMAN 4 - EVALUASI KLASIFIKASI
# =====================================================================


def halaman_evaluasi() -> None:
    st.title("🎯 Evaluasi Klasifikasi")
    json_best = muat_json("bagian9_model_terbaik.json") or {}
    h12 = muat_csv("bagian9_hasil_12_eksperimen.csv")
    nama_model = json_best.get("terbaik_macro_f1") or (model_terbaik_dari_hasil(h12) if h12 is not None else "model terbaik")
    st.caption(f"Model terbaik: **{nama_model}** · prediksi gabungan out-of-fold dari 10-fold cross-validation.")

    if not butuh("bagian9_cm_model_terbaik.csv", "bagian9_laporan_per_kelas_terbaik.csv"):
        return

    # ---------------- confusion matrix ----------------
    cm_df = muat_csv("bagian9_cm_model_terbaik.csv", index_col=0)
    cm_df.index = [i.replace("benar: ", "") for i in cm_df.index]
    cm_df.columns = [c.replace("pred: ", "") for c in cm_df.columns]
    cm = cm_df.to_numpy()
    total, benar = int(cm.sum()), int(np.trace(cm))
    salah = total - benar

    m = st.columns(4)
    m[0].metric("Total audio", idn_int(total))
    m[1].metric("Prediksi benar", idn_int(benar))
    m[2].metric("Prediksi salah", idn_int(salah))
    m[3].metric("Accuracy gabungan", idn(benar / total))
    st.caption(
        "Accuracy gabungan dihitung dari seluruh 8.732 prediksi out-of-fold. Angka utama laporan adalah "
        "rata-rata per fold (lihat halaman Perbandingan Model), sehingga dapat berbeda tipis."
    )

    st.subheader("Confusion Matrix")
    mode = st.radio("Tampilan", ["Jumlah audio", "Proporsi per kelas aktual (recall)"], horizontal=True)
    if mode == "Jumlah audio":
        z, teks_fmt = cm, "d"
    else:
        z, teks_fmt = cm / cm.sum(axis=1, keepdims=True), ".2f"
    fig = px.imshow(z, x=list(cm_df.columns), y=list(cm_df.index), text_auto=teks_fmt, aspect="auto",
                    color_continuous_scale="Blues",
                    labels=dict(x="Kelas prediksi", y="Kelas aktual", color="Nilai"))
    fig.update_xaxes(tickangle=-35, side="bottom")
    tampil_plot(tata(fig, 640))

    # ---------------- laporan per kelas ----------------
    st.subheader("Classification Report per Kelas")
    lap = muat_csv("bagian9_laporan_per_kelas_terbaik.csv", index_col=0)
    kelas_df = lap.loc[[i for i in lap.index if i in CLASS_ORDER]].copy()
    ringkas_df = lap.loc[[i for i in lap.index if i not in CLASS_ORDER]].copy()

    tampil = lap.copy()
    for c in ["precision", "recall", "f1-score"]:
        tampil[c] = tampil[c].map(idn)
    tampil["support"] = tampil["support"].map(idn_int)
    tampil.index.name = "Kelas"
    tampil.columns = ["Precision", "Recall", "F1-score", "Support"]
    st.dataframe(tampil, width="stretch")

    long = kelas_df.reset_index().rename(columns={"index": "Kelas"}).melt(
        id_vars="Kelas", value_vars=["precision", "recall", "f1-score"], var_name="Metrik", value_name="Nilai")
    long["Metrik"] = long["Metrik"].map({"precision": "Precision", "recall": "Recall", "f1-score": "F1-score"})
    fig = px.bar(long, x="Kelas", y="Nilai", color="Metrik", barmode="group",
                 category_orders={"Kelas": CLASS_ORDER},
                 color_discrete_map={"Precision": "#F59E0B", "Recall": "#2563EB", "F1-score": "#10B981"})
    fig.update_yaxes(range=[0, 1])
    fig.update_xaxes(tickangle=-25)
    tampil_plot(tata(fig, 400, "Precision, Recall, dan F1-score per kelas"))

    # ---------------- analisis ----------------
    st.subheader("Analisis Singkat")
    rec_max, rec_min = kelas_df["recall"].idxmax(), kelas_df["recall"].idxmin()
    f1_max, f1_min = kelas_df["f1-score"].idxmax(), kelas_df["f1-score"].idxmin()
    urut_f1 = kelas_df["f1-score"].sort_values(ascending=False)
    urut_rec = kelas_df["recall"].sort_values()
    st.info(
        "\n\n".join(
            [
                f"- **Recall tertinggi:** {rec_max} ({idn(kelas_df.loc[rec_max, 'recall'])}).",
                f"- **Recall terendah:** {rec_min} ({idn(kelas_df.loc[rec_min, 'recall'])}); "
                f"disusul {urut_rec.index[1]} ({idn(urut_rec.iloc[1])}).",
                f"- **Paling mudah dikenali (F1 tertinggi):** {f1_max} ({idn(kelas_df.loc[f1_max, 'f1-score'])}), "
                f"lalu {urut_f1.index[1]} ({idn(urut_f1.iloc[1])}) dan {urut_f1.index[2]} ({idn(urut_f1.iloc[2])}).",
                f"- **Paling sulit dikenali (F1 terendah):** {f1_min} ({idn(kelas_df.loc[f1_min, 'f1-score'])}), "
                f"lalu {urut_f1.index[-2]} ({idn(urut_f1.iloc[-2])}).",
            ]
        )
    )
    st.caption(
        "\"Sulit\" dapat dibaca menurut recall atau F1; keduanya ditampilkan agar tidak ambigu. "
        "Pola kelas yang saling tertukar dibahas pada halaman Analisis Tambahan (bagian C)."
    )


# =====================================================================
# HALAMAN 5 - ANALISIS TAMBAHAN
# =====================================================================


def _bagian_salience() -> None:
    if not butuh("bagian11A_salience_12_kondisi.csv", "bagian11A_salience_per_kategori.csv"):
        return
    sal = muat_csv("bagian11A_salience_12_kondisi.csv")
    sal = pilah_kondisi(sal)
    kat = muat_csv("bagian11A_salience_per_kategori.csv")
    ringkas = muat_json("bagian12_ringkasan_angka.json") or {}
    kode = ringkas.get("model_terbaik_macro_f1", "E3-SVM")

    pilih = st.selectbox("Kondisi untuk detail", list(sal["kondisi"].unique()),
                         index=list(sal["kondisi"].unique()).index(kode) if kode in set(sal["kondisi"]) else 0)
    s = sal[sal["kondisi"] == pilih].set_index("salience")
    if {"Foreground", "Background"} <= set(s.index):
        c = st.columns(4)
        c[0].metric("Foreground — accuracy", idn(s.loc["Foreground", "accuracy"]), help=f"n = {idn_int(s.loc['Foreground','n'])}")
        c[1].metric("Background — accuracy", idn(s.loc["Background", "accuracy"]), help=f"n = {idn_int(s.loc['Background','n'])}")
        c[2].metric("Foreground — macro F1", idn(s.loc["Foreground", "f1_macro"]))
        c[3].metric("Background — macro F1", idn(s.loc["Background", "f1_macro"]))
        st.caption(f"Jumlah audio: Foreground {idn_int(s.loc['Foreground','n'])}, Background {idn_int(s.loc['Background','n'])}.")

    t1, t2, t3 = st.tabs(["Accuracy (12 kondisi)", "Macro F1 (12 kondisi)", "Per kategori suara"])
    for tab, kol, nama in [(t1, "accuracy", "Accuracy"), (t2, "f1_macro", "Macro F1-score")]:
        with tab:
            urut = [f"{s_}-{m_}" for s_ in SKENARIO for m_ in MODEL_URUT]
            fig = px.bar(sal, x="kondisi", y=kol, color="salience", barmode="group",
                         color_discrete_map=WARNA_SALIENCE, category_orders={"kondisi": urut},
                         text=sal[kol].map(lambda v: idn(v, 2)),
                         labels={"kondisi": "Kondisi eksperimen", kol: nama, "salience": "Jenis suara"})
            fig.update_traces(textposition="outside", cliponaxis=False)
            fig.update_yaxes(range=[0, 1])
            tampil_plot(tata(fig, 420, f"{nama}: Foreground vs Background"), key=f"sal_{kol}")
    with t3:
        k = kat.copy()
        long = k.melt(id_vars=["kategori"], value_vars=["recall_Foreground", "recall_Background"],
                      var_name="Jenis", value_name="Recall")
        long["Jenis"] = long["Jenis"].str.replace("recall_", "", regex=False)
        n_map = {("Foreground", r.kategori): r.n_Foreground for r in k.itertuples()}
        n_map.update({("Background", r.kategori): r.n_Background for r in k.itertuples()})
        long["n"] = [n_map[(j, c)] for j, c in zip(long["Jenis"], long["kategori"])]
        fig = px.bar(long, x="kategori", y="Recall", color="Jenis", barmode="group",
                     color_discrete_map=WARNA_SALIENCE, category_orders={"kategori": CLASS_ORDER},
                     text=long["Recall"].map(lambda v: idn(v, 2)), hover_data={"n": True},
                     labels={"kategori": "Kategori suara"})
        fig.update_traces(textposition="outside", cliponaxis=False)
        fig.update_yaxes(range=[0, 1.08])
        fig.update_xaxes(tickangle=-25)
        tampil_plot(tata(fig, 440, f"Recall per kategori ({kode})"), key="sal_kat")
        tk = k[["kategori", "n_Foreground", "recall_Foreground", "n_Background", "recall_Background", "selisih_fg_bg"]].copy()
        for c_ in ["recall_Foreground", "recall_Background"]:
            tk[c_] = tk[c_].map(idn)
        tk["selisih_fg_bg"] = tk["selisih_fg_bg"].map(lambda v: sgn(v, 3))
        if "catatan" in k.columns:
            tk["catatan"] = k["catatan"].fillna("")
        tk.columns = ["Kategori", "n Foreground", "Recall Foreground", "n Background", "Recall Background",
                      "Selisih (FG − BG)"] + (["Catatan"] if "catatan" in k.columns else [])
        st.dataframe(tk, width="stretch", hide_index=True)

    # interpretasi
    poin = []
    pivot = sal.pivot(index="kondisi", columns="salience", values="accuracy")
    pivot_f1 = sal.pivot(index="kondisi", columns="salience", values="f1_macro")
    if {"Foreground", "Background"} <= set(pivot.columns):
        n_acc = int((pivot["Foreground"] > pivot["Background"]).sum())
        n_f1 = int((pivot_f1["Foreground"] > pivot_f1["Background"]).sum())
        poin.append(f"Foreground lebih tinggi daripada background pada **{n_acc} dari {len(pivot)}** kondisi (accuracy) "
                    f"dan **{n_f1} dari {len(pivot_f1)}** kondisi (macro F1).")
    fb = ringkas.get("foreground_background")
    if fb:
        lo, hi = fb["ci95_bootstrap"]
        poin.append(
            f"Pada {kode}, selisih accuracy foreground − background = {sgn(fb['selisih_acc'], 3)} dengan interval "
            f"bootstrap 95% per fsID [{sgn(lo, 3)}, {sgn(hi, 3)}]. Arah selisih konsisten, tetapi besarnya cukup tidak pasti."
        )
    unggul = int((kat["selisih_fg_bg"] > 0).sum())
    pengecualian = kat[kat["selisih_fg_bg"] <= 0]["kategori"].tolist()
    poin.append(
        f"Dalam kategori yang sama, foreground lebih tinggi pada **{unggul} dari {len(kat)}** kategori"
        + (f" (pengecualian: {', '.join(pengecualian)})." if pengecualian else ".")
    )
    besar = kat.nlargest(3, "selisih_fg_bg")
    poin.append("Selisih terbesar: " + ", ".join(f"{r.kategori} ({sgn(r.selisih_fg_bg, 3)})" for r in besar.itertuples()) + ".")
    kecil_n = kat[kat[["n_Foreground", "n_Background"]].min(axis=1) < 100]
    if len(kecil_n):
        poin.append("Hati-hati menafsirkan kategori dengan sampel kecil: " +
                    ", ".join(f"{r.kategori} (n background {int(r.n_Background)})" for r in kecil_n.itertuples()) + ".")
    st.info("\n\n".join(f"- {p}" for p in poin))
    st.caption(
        "Dugaan bahwa audio background lebih sulit karena suara target tertutup suara lain **belum diuji** "
        "dalam penelitian; angka di atas hanya menunjukkan selisih performanya."
    )


def _bagian_noise() -> None:
    if not butuh("bagian11B_tabel_laporan.csv", "bagian11B_penurunan_vs_asli.csv", "bagian11B_recall_per_kelas.csv"):
        return
    lap = muat_csv("bagian11B_tabel_laporan.csv")
    turun = muat_csv("bagian11B_penurunan_vs_asli.csv")
    rec = muat_csv("bagian11B_recall_per_kelas.csv", index_col=0)
    ringkas = muat_json("bagian12_ringkasan_angka.json") or {}
    baseline = (ringkas.get("noise") or {}).get("tebakan_satu_kelas")

    st.markdown(
        "Model **dilatih pada audio asli** lalu **diuji pada audio yang diberi white Gaussian noise**. "
        "SNR = 10·log₁₀(P_sinyal / P_noise), sehingga **semakin kecil nilai SNR, semakin kuat noise relatif terhadap sinyal**: "
        "20 dB = noise ringan, 10 dB = sedang, 0 dB = daya noise sama besar dengan daya sinyal."
    )

    # parse tabel laporan
    baris = []
    for _, r in lap.iterrows():
        a, a_s = parse_pm(r["Accuracy"])
        f, f_s = parse_pm(r["Macro F1"])
        baris.append({"Model": r["Model"], "Kondisi": r["Kondisi uji"], "Accuracy": a, "Acc_std": a_s,
                      "Macro F1": f, "F1_std": f_s})
    d = pd.DataFrame(baris)
    d["Kondisi"] = pd.Categorical(d["Kondisi"], KONDISI_NOISE, ordered=True)
    d = d.sort_values(["Model", "Kondisi"])

    model_utama = ringkas.get("model_terbaik_macro_f1", d["Model"].iloc[0])
    warna_n = {model_utama: "#2563EB"}
    for mm in d["Model"].unique():
        warna_n.setdefault(mm, "#10B981")

    g1, g2 = st.columns(2)
    for col, (kol, std, nama, kunci) in zip(
        (g1, g2), [("Accuracy", "Acc_std", "Accuracy", "accuracy"), ("Macro F1", "F1_std", "Macro F1-score", "f1_macro")]
    ):
        with col:
            fig = go.Figure()
            for mm in d["Model"].unique():
                s = d[d["Model"] == mm]
                fig.add_trace(go.Scatter(x=s["Kondisi"].astype(str), y=s[kol], mode="lines+markers+text",
                                         error_y=dict(type="data", array=s[std], visible=True),
                                         text=[idn(v, 3) for v in s[kol]], textposition="top center",
                                         name=mm, line=dict(color=warna_n[mm], width=2.5)))
            if baseline and kunci in baseline:
                fig.add_hline(y=baseline[kunci], line_dash="dash", line_color="#94A3B8",
                              annotation_text="menebak satu kelas", annotation_position="bottom right")
            fig.update_xaxes(title="Kondisi data uji (noise makin kuat →)", categoryorder="array", categoryarray=KONDISI_NOISE)
            fig.update_yaxes(title=nama, range=[0, 1])
            tampil_plot(tata(fig, 400, f"{nama} vs tingkat noise"), key=f"noise_{kunci}")
    st.caption("Error bar = standard deviasi antar 10 fold. Model yang dilatih pada audio asli, tanpa augmentasi noise.")

    t1, t2, t3 = st.tabs(["Penurunan vs audio asli", "Recall per kelas", "Distribusi prediksi"])
    with t1:
        t = turun.copy()
        t["metrik"] = t["metrik"].map({"accuracy": "Accuracy", "f1_macro": "Macro F1"})
        t["Selisih"] = t["selisih_rata2"].map(sgn)
        t["Penurunan relatif"] = t["penurunan_relatif_%"].map(lambda v: f"{v:.1f}%".replace(".", ","))
        t["Fold turun"] = t["fold_turun"].astype(int).astype(str) + " / 10"
        t["asli"] = t["asli"].map(idn)
        t["ber_noise"] = t["ber_noise"].map(idn)
        t = t[["model", "kondisi", "metrik", "asli", "ber_noise", "Selisih", "Penurunan relatif", "Fold turun"]]
        t.columns = ["Model", "Kondisi", "Metrik", "Asli", "Ber-noise", "Selisih", "Penurunan relatif", "Fold turun"]
        st.dataframe(t, width="stretch", hide_index=True)
    with t2:
        r = rec.copy()
        r = r[[c for c in KONDISI_NOISE if c in r.columns]]
        fig = px.imshow(r.values, x=list(r.columns), y=list(r.index), text_auto=".2f", aspect="auto",
                        zmin=0, zmax=1, color_continuous_scale="Viridis",
                        labels=dict(x="Kondisi data uji", y="", color="Recall"))
        tampil_plot(tata(fig, 450, f"Recall per kategori vs kondisi uji ({model_utama})"), key="noise_rec")
    with t3:
        if butuh("bagian11B_distribusi_prediksi.csv", opsional=True):
            dp = muat_csv("bagian11B_distribusi_prediksi.csv", index_col=0)
            kol = [c for c in ["proporsi_sebenarnya"] + KONDISI_NOISE if c in dp.columns]
            dp = dp[kol].rename(columns={"proporsi_sebenarnya": "Proporsi sebenarnya"})
            fig = px.imshow(dp.values, x=list(dp.columns), y=list(dp.index), text_auto=".2f", aspect="auto",
                            zmin=0, zmax=1, color_continuous_scale="Blues",
                            labels=dict(x="", y="", color="Proporsi"))
            tampil_plot(tata(fig, 450, "Proporsi prediksi per kategori"), key="noise_dist")
            st.caption("Kolom 'Proporsi sebenarnya' adalah porsi tiap kelas pada data; bandingkan dengan proporsi prediksi.")
        else:
            st.info("File `bagian11B_distribusi_prediksi.csv` (opsional) tidak ditemukan.")

    # interpretasi (semua angka dari file)
    poin = []
    ts = turun[(turun["model"] == model_utama) & (turun["metrik"] == "accuracy")].set_index("kondisi")
    if not ts.empty:
        rinci = ", ".join(f"{k} ({sgn(v, 3)})" for k, v in ts["selisih_rata2"].items())
        f_min, f_max = int(ts["fold_turun"].min()), int(ts["fold_turun"].max())
        rentang_fold = f"{f_min}" if f_min == f_max else f"{f_min}–{f_max}"
        poin.append(f"Accuracy {model_utama} turun makin dalam seiring noise menguat: {rinci}; "
                    f"penurunan terjadi di {rentang_fold} dari 10 fold pada tiap tingkat noise.")
    sv = d[(d["Model"] == model_utama) & (d["Kondisi"] == "0 dB")]
    if len(sv) and baseline:
        poin.append(
            f"Pada 0 dB accuracy {model_utama} {idn(sv['Accuracy'].iloc[0])} dan macro F1 {idn(sv['Macro F1'].iloc[0])}, "
            f"hanya sedikit di atas patokan menebak satu kelas (accuracy {idn(baseline['accuracy'])}, "
            f"macro F1 {idn(baseline['f1_macro'])}): model praktis tidak berfungsi."
        )
    if d["Model"].nunique() > 1:
        lain = [m for m in d["Model"].unique() if m != model_utama][0]
        acc = d.pivot(index="Kondisi", columns="Model", values="Accuracy")
        unggul = [str(k) for k in KONDISI_NOISE if k in acc.index and acc.loc[k, model_utama] > acc.loc[k, lain]]
        kalah = [str(k) for k in KONDISI_NOISE if k in acc.index and acc.loc[k, model_utama] <= acc.loc[k, lain]]
        poin.append(
            f"Dibanding {lain}, accuracy {model_utama} lebih tinggi pada: {', '.join(unggul) if unggul else '—'}"
            + (f"; lebih rendah pada: {', '.join(kalah)}." if kalah else ".")
            + (" Tidak ada algoritma yang unggul di semua tingkat noise." if unggul and kalah else "")
        )
    if {"Asli", "0 dB"} <= set(rec.columns):
        k_top = rec["Asli"].idxmax()
        poin.append(
            f"Kategori dengan recall tertinggi pada audio asli ({k_top}) turun dari {idn(rec.loc[k_top, 'Asli'], 3)} "
            f"menjadi {idn(rec.loc[k_top, '0 dB'], 3)} pada 0 dB."
        )
    if (HASIL_DIR / "bagian11B_distribusi_prediksi.csv").exists():
        dp = muat_csv("bagian11B_distribusi_prediksi.csv", index_col=0)
        if "0 dB" in dp.columns:
            penyerap = dp["0 dB"].idxmax()
            poin.append(
                f"Pada 0 dB, **{penyerap}** menyerap {pct(dp.loc[penyerap, '0 dB'])} prediksi (proporsi sebenarnya "
                f"{pct(dp.loc[penyerap, 'proporsi_sebenarnya'])}). Naiknya recall {penyerap} di sana **bukan ketahanan**, "
                "melainkan model menjawab kelas itu untuk hampir semua audio."
            )
    poin = [p for p in poin if p]
    st.info("\n\n".join(f"- {p}" for p in poin))
    st.caption(
        "Precision macro tidak stabil pada 0 dB karena kelas yang tidak pernah diprediksi mendapat precision 0. "
        "Penjelasan penyebab (mis. kerapuhan Gun Shot karena sinyal impulsif) adalah dugaan yang belum diuji. "
        "Noise hanya white Gaussian, satu realisasi per file per SNR."
    )


def _bagian_kesalahan() -> None:
    if not butuh("bagian11C_pasangan_kelas.csv"):
        return
    p = muat_csv("bagian11C_pasangan_kelas.csv")
    ringkas = muat_json("bagian12_ringkasan_angka.json") or {}
    top = p.sort_values("total", ascending=False).head(5).copy()

    def pecah(row):
        a, b = row["pasangan"].split(" <-> ")
        return pd.Series({"A": a, "B": b})

    top[["A", "B"]] = top.apply(pecah, axis=1)
    top["Label"] = top["A"] + " ↔ " + top["B"]
    top["arah_ab"] = top["A"] + " → " + top["B"]
    top["arah_ba"] = top["B"] + " → " + top["A"]

    fig = go.Figure()
    fig.add_trace(go.Bar(y=top["Label"], x=top["i_ke_j"], orientation="h", name="Arah pertama (A → B)",
                         marker_color="#2563EB", customdata=top["arah_ab"],
                         hovertemplate="%{customdata}: %{x}<extra></extra>"))
    fig.add_trace(go.Bar(y=top["Label"], x=top["j_ke_i"], orientation="h", name="Arah kebalikan (B → A)",
                         marker_color="#F97316", customdata=top["arah_ba"],
                         hovertemplate="%{customdata}: %{x}<extra></extra>"))
    fig.update_layout(barmode="stack")
    fig.update_yaxes(autorange="reversed", title="")
    fig.update_xaxes(title="Jumlah audio yang tertukar")
    for r in top.itertuples():
        fig.add_annotation(x=r.total, y=r.Label, text=f" {int(r.total)} ({pct(r.laju_tertukar)})",
                           showarrow=False, xanchor="left")
    tampil_plot(tata(fig, 400, "Lima pasangan kategori dengan kesalahan terbanyak"))
    st.caption("Angka di ujung batang = total tertukar dua arah (laju tertukar terhadap total audio kedua kelas). Model: E3-SVM.")

    t = top[["Label", "i_ke_j", "j_ke_i", "total", "laju_tertukar", "fitur_pembeda_teratas"]].copy()
    t["arah"] = top["arah_ab"] + " | " + top["arah_ba"]
    t["laju_tertukar"] = t["laju_tertukar"].map(pct)
    t = t[["Label", "arah", "i_ke_j", "j_ke_i", "total", "laju_tertukar", "fitur_pembeda_teratas"]]
    t.columns = ["Pasangan", "Arah (A→B | B→A)", "A → B", "B → A", "Total", "Laju tertukar", "Fitur pembeda teratas"]
    st.dataframe(t, width="stretch", hide_index=True)

    poin = []
    r1 = top.iloc[0]
    poin.append(f"Pasangan paling sering tertukar adalah **{r1['Label']}** ({int(r1['total'])} kesalahan, laju {pct(r1['laju_tertukar'])}).")
    asim = top.assign(selisih=(top["i_ke_j"] - top["j_ke_i"]).abs()).sort_values("selisih", ascending=False).iloc[0]
    arah_besar = asim["arah_ab"] if asim["i_ke_j"] >= asim["j_ke_i"] else asim["arah_ba"]
    poin.append(f"Kesalahan tidak simetris: pada {asim['Label']}, arah **{arah_besar}** lebih sering "
                f"({int(max(asim['i_ke_j'], asim['j_ke_i']))} vs {int(min(asim['i_ke_j'], asim['j_ke_i']))}). Ini pengamatan; penyebabnya tidak diuji.")
    sp = ringkas.get("spearman_kemiripan_vs_tertukar")
    if sp:
        poin.append(f"Korelasi Spearman antara kemiripan fitur dan laju tertukar (45 pasangan): ρ = {idn(sp['rho'], 3)}, p = {idn(sp['p'], 3)}. "
                    "Pasangan yang fiturnya lebih mirip cenderung lebih sering tertukar, tetapi hubungannya lemah sampai sedang.")
    st.info("\n\n".join(f"- {x}" for x in poin))
    st.caption(
        "Penjelasan mengapa pasangan tertentu tertukar (misalnya hilangnya pola temporal pada ringkasan mean dan std) "
        "merupakan dugaan yang belum diuji dalam penelitian ini."
    )


def _bagian_fsid() -> None:
    if not butuh("bagian11D_sensitivitas_fsid.csv"):
        return
    s = muat_csv("bagian11D_sensitivitas_fsid.csv")
    ringkas = muat_json("bagian12_ringkasan_angka.json") or {}
    n_out = (ringkas.get("sensitivitas_fsid") or {}).get("n_dikeluarkan")
    st.markdown(
        "Analisis sensitivitas: bagaimana hasil berubah bila observasi dari fsID yang muncul di lebih dari satu fold "
        "dikeluarkan dari evaluasi. Pembagian resmi UrbanSound8K **tidak diubah** pada hasil utama."
        + (f" Jumlah observasi yang dikeluarkan: **{idn_int(n_out)}**." if n_out else "")
    )
    long = s.melt(id_vars="kondisi", value_vars=["f1m_penuh", "f1m_bersih"], var_name="Data", value_name="Macro F1")
    long["Data"] = long["Data"].map({"f1m_penuh": "Data penuh", "f1m_bersih": "Tanpa fsID lintas fold"})
    urut = [f"{a}-{b}" for a in SKENARIO for b in MODEL_URUT]
    fig = px.bar(long, x="kondisi", y="Macro F1", color="Data", barmode="group", category_orders={"kondisi": urut},
                 color_discrete_map={"Data penuh": "#64748B", "Tanpa fsID lintas fold": "#2563EB"})
    fig.update_yaxes(range=[0, 1])
    tampil_plot(tata(fig, 400, "Macro F1 gabungan: data penuh vs tanpa fsID lintas fold"))
    t = s[["kondisi", "acc_penuh", "acc_bersih", "delta_acc", "f1m_penuh", "f1m_bersih", "delta_f1m"]].copy()
    for c in t.columns[1:]:
        t[c] = t[c].map(lambda v, c=c: idn(v) if "delta" not in c else sgn(v))
    t.columns = ["Kondisi", "Acc penuh", "Acc bersih", "Δ Acc", "Macro F1 penuh", "Macro F1 bersih", "Δ Macro F1"]
    st.dataframe(t, width="stretch", hide_index=True)
    naik = int((s["delta_f1m"] > 0).sum())
    terbaik = s.loc[s["f1m_bersih"].idxmax(), "kondisi"]
    st.info(
        f"- Setelah observasi tersebut dikeluarkan, macro F1 **naik pada {naik} dari {len(s)}** kondisi.\n\n"
        f"- Kondisi terbaik pada data bersih: **{terbaik}**.\n\n"
        + ("- Karena performa tidak turun, tidak ada bukti bahwa isu fsID menggelembungkan hasil utama." if naik == len(s) else
           "- Periksa kolom Δ untuk melihat kondisi yang menurun.")
    )
    st.caption("Dugaan bahwa fsID tersebut memuat lebih dari satu kelas dalam satu rekaman sumber belum diuji.")


def halaman_tambahan() -> None:
    st.title("🔬 Analisis Tambahan")
    st.caption("Foreground/background, pengaruh noise, kesalahan klasifikasi, dan sensitivitas fsID (model utama E3-SVM).")
    tabs = st.tabs(["A. Foreground vs Background", "B. Pengaruh Noise", "C. Kesalahan Klasifikasi", "D. Sensitivitas fsID"])
    with tabs[0]:
        _bagian_salience()
    with tabs[1]:
        _bagian_noise()
    with tabs[2]:
        _bagian_kesalahan()
    with tabs[3]:
        _bagian_fsid()


# =====================================================================
# HALAMAN 6 - PREDIKSI AUDIO
# =====================================================================


def _grafik_waveform(y: np.ndarray, sr: int) -> go.Figure:
    n = len(y)
    if n > 8000:  # envelope min/max agar impuls pendek tidak hilang
        blok = int(np.ceil(n / 4000))
        pad = (-n) % blok
        yy = np.pad(y, (0, pad), mode="edge").reshape(-1, blok)
        t = (np.arange(yy.shape[0]) * blok + blok / 2) / sr
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=t, y=yy.max(axis=1), line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=t, y=yy.min(axis=1), fill="tonexty", line=dict(width=0),
                                 fillcolor="rgba(37,99,235,0.55)", showlegend=False, hoverinfo="skip"))
    else:
        fig = go.Figure(go.Scatter(x=np.arange(n) / sr, y=y, line=dict(color=C_PRIMARY, width=1), showlegend=False))
    fig.update_xaxes(title="Waktu (detik)")
    fig.update_yaxes(title="Amplitudo")
    return tata(fig, 280, "Waveform")


def _grafik_melspec(y: np.ndarray, sr: int) -> go.Figure:
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=128)
    mel_db = librosa.power_to_db(mel, ref=np.max)  # hanya untuk tampilan
    waktu = librosa.frames_to_time(np.arange(mel_db.shape[1]), sr=sr, hop_length=HOP_LENGTH)
    freq = librosa.mel_frequencies(n_mels=128, fmax=sr / 2)
    fig = go.Figure(go.Heatmap(z=mel_db, x=waktu, y=freq, colorscale="Magma",
                               colorbar=dict(title="dB"), zmin=-80, zmax=0))
    fig.update_xaxes(title="Waktu (detik)")
    fig.update_yaxes(title="Frekuensi (Hz)")
    return tata(fig, 360, "Mel-spectrogram (hanya visualisasi; fitur model dihitung terpisah)")


def _proses_audio(data: bytes, artefak: dict) -> dict:
    """Preprocessing -> ekstraksi fitur -> prediksi. Mengembalikan dict hasil."""
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    try:
        tmp.write(data)
        tmp.close()
        try:
            info_file = sf.info(tmp.name)
        except Exception as e:  # noqa: BLE001
            raise AudioTidakValid(f"file bukan WAV yang valid atau rusak ({e})") from e
        if info_file.frames == 0:
            raise AudioTidakValid("file audio kosong (0 sampel)")
        if info_file.duration > MAX_DURASI_DETIK:
            raise AudioTidakValid(
                f"durasi {info_file.duration:.0f} detik melebihi batas aplikasi ({MAX_DURASI_DETIK} detik)"
            )
        y, info = muat_audio(tmp.name)
    finally:
        try:
            os.unlink(tmp.name)
        except OSError:
            pass

    v90 = ekstrak_fitur_sinyal(y)
    if v90.shape[0] != len(NAMA_FITUR) or not np.isfinite(v90).all():
        raise AudioTidakValid("fitur hasil ekstraksi tidak valid (NaN/Inf)")
    x = fitur_e3_dari_vektor(v90, artefak["feature_names"])
    assert x.shape == (N_FEATURES_E3,), f"dimensi fitur {x.shape} != ({N_FEATURES_E3},)"

    pipe = artefak["pipeline"]
    X = x.reshape(1, -1)
    kelas = int(pipe.predict(X)[0])
    skor = pipe.decision_function(X)[0]
    return {
        "y": y, "info": info, "fitur": x, "kelas": kelas, "skor": skor,
        "sr_asli": int(info_file.samplerate), "kanal": int(info_file.channels),
        "durasi_asli": float(info_file.duration), "subtype": info_file.subtype,
    }


def halaman_prediksi() -> None:
    st.title("🎧 Prediksi Audio")
    st.caption("Unggah rekaman WAV untuk diklasifikasikan ke salah satu dari 10 kategori suara lingkungan "
               "menggunakan model deployment E3-SVM.")

    artefak, galat, peringatan = muat_model()
    if artefak is None:
        st.error(f"{galat}\n\nPastikan file `{MODEL_PATH.name}` berada satu folder dengan `app.py`. "
                 "File dibuat dengan menjalankan cell export model pada notebook penelitian.")
        return
    for p in peringatan:
        st.warning(f"Peringatan versi library saat memuat model: {p}")

    st.info(
        "Audio yang diunggah **tidak harus berasal dari UrbanSound8K**. Model dilatih pada klip UrbanSound8K "
        "(durasi hingga ±4 detik), sehingga rekaman dengan karakter sangat berbeda mungkin tidak terklasifikasi dengan baik."
    )

    if "uploader_key" not in st.session_state:
        st.session_state["uploader_key"] = 0
    kiri, kanan = st.columns([4, 1])
    berkas = kiri.file_uploader("Unggah file audio (WAV)", type=["wav"], key=f"uploader_{st.session_state['uploader_key']}")
    kanan.write("")
    kanan.write("")
    if kanan.button("🗑️ Hapus / ganti audio", width="stretch", disabled=berkas is None):
        st.session_state["uploader_key"] += 1
        st.session_state.pop("hasil_prediksi", None)
        st.rerun()

    if berkas is None:
        st.session_state.pop("hasil_prediksi", None)
        st.caption("Belum ada audio. Pilih file WAV untuk memulai.")
        return

    data = berkas.getvalue()
    tanda = hashlib.md5(data).hexdigest()
    st.audio(data, format="audio/wav")

    hasil = st.session_state.get("hasil_prediksi")
    if hasil and hasil["tanda"] != tanda:
        st.session_state.pop("hasil_prediksi", None)
        hasil = None

    if st.button("▶️ Klasifikasikan Audio", type="primary"):
        try:
            with st.spinner("Memproses audio dan mengekstraksi fitur..."):
                hasil = _proses_audio(data, artefak)
            hasil["tanda"], hasil["nama"] = tanda, berkas.name
            st.session_state["hasil_prediksi"] = hasil
        except AudioTidakValid as e:
            st.session_state.pop("hasil_prediksi", None)
            st.error(f"Audio tidak dapat diproses: {e}.")
            return
        except Exception as e:  # noqa: BLE001
            st.session_state.pop("hasil_prediksi", None)
            st.error(f"Terjadi kesalahan saat memproses audio: {type(e).__name__}: {e}")
            return

    if not hasil:
        st.caption("Tekan tombol **Klasifikasikan Audio** untuk memulai.")
        return

    # ---------------- hasil ----------------
    nama_kelas = CLASS_NAMES[hasil["kelas"]]
    st.markdown(
        f"""
        <div class="hasil-card">
          <div class="lbl">Hasil Klasifikasi Audio · Kategori terdeteksi</div>
          <div class="kategori">{nama_kelas.upper()}</div>
          <div class="meta">Class ID: <b>{hasil['kelas']}</b><br>
          Model: <b>{artefak.get('model_label', 'SVM (RBF)')}</b><br>
          Skenario fitur: <b>{artefak.get('scenario_label', 'E3: MFCC + ZCR + RMS')}</b></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if hasil["info"]["senyap_total"]:
        st.warning("Audio ini senyap total (seluruh sampel bernilai 0); hasil klasifikasi tidak bermakna.")
    if hasil["info"]["dipad"]:
        st.warning("Audio lebih pendek dari 2.048 sampel sehingga diberi zero-padding sebelum ekstraksi fitur.")
    if hasil["durasi_asli"] > 10:
        st.warning("Durasi audio jauh lebih panjang daripada klip pelatihan (±4 detik). Fitur dirata-ratakan "
                   "pada seluruh durasi, sehingga hasil dapat kurang representatif.")

    m = st.columns(5)
    m[0].metric("Durasi", f"{idn(hasil['durasi_asli'], 2)} dtk")
    m[1].metric("Sampling rate asli", f"{idn_int(hasil['sr_asli'])} Hz")
    m[2].metric("Sampling rate proses", f"{idn_int(SAMPLE_RATE)} Hz")
    m[3].metric("Jumlah fitur", str(len(hasil["fitur"])))
    m[4].metric("Kanal asli", "Mono" if hasil["kanal"] == 1 else f"{hasil['kanal']} (→ mono)")

    st.plotly_chart(_grafik_waveform(hasil["y"][: hasil["info"]["n_sampel_proses"]], SAMPLE_RATE), width="stretch")
    st.plotly_chart(_grafik_melspec(hasil["y"], SAMPLE_RATE), width="stretch")

    with st.expander("Rincian preprocessing dan ekstraksi fitur"):
        st.markdown(
            f"""
            1. Audio dibaca dan diubah menjadi **mono** (kanal asli: {hasil['kanal']}).
            2. **Resampling** dari {idn_int(hasil['sr_asli'])} Hz ke {idn_int(SAMPLE_RATE)} Hz.
            3. Pemeriksaan audio kosong dan NaN/Inf: **lolos**.
            4. Zero-padding hanya jika < {N_FFT} sampel: **{'dilakukan' if hasil['info']['dipad'] else 'tidak diperlukan'}**.
            5. **Tanpa normalisasi amplitudo** (RMS dipakai sebagai fitur).
            6. Fitur: mean dan std dari {N_MFCC} MFCC (80), ZCR (2), RMS (2) = **84 fitur** (skenario E3), dengan
               N_FFT = {N_FFT} dan HOP_LENGTH = {HOP_LENGTH}.
            """
        )
        df_f = pd.DataFrame({"Fitur": artefak["feature_names"], "Nilai": hasil["fitur"]})
        st.dataframe(df_f, width="stretch", hide_index=True, height=260)

    with st.expander("Skor keputusan SVM per kategori (bukan probabilitas)"):
        skor = pd.DataFrame({"Kategori": [CLASS_NAMES[i] for i in artefak["pipeline"].classes_], "Skor": hasil["skor"]})
        skor = skor.sort_values("Skor", ascending=True)
        fig = px.bar(skor, x="Skor", y="Kategori", orientation="h", color_discrete_sequence=["#64748B"])
        tampil_plot(tata(fig, 360))
        st.caption(
            "Skor ini adalah *decision score* SVM (bentuk one-vs-rest dari voting one-vs-one). **Bukan probabilitas** "
            "dan **bukan tingkat keyakinan**. Kategori hasil prediksi ditentukan oleh voting SVM; pada kasus tertentu "
            "kategori dengan skor tertinggi dapat berbeda dari kategori yang diprediksi."
        )
    st.caption(
        "Model deployment dilatih pada seluruh 8.732 audio hanya untuk prediksi audio baru. Estimasi kinerja model "
        "tetap berasal dari 10-fold cross-validation (halaman Perbandingan Model dan Evaluasi Klasifikasi)."
    )


# =====================================================================
# SIDEBAR & NAVIGASI
# =====================================================================


def sidebar() -> str:
    st.sidebar.markdown("## 🔊 UrbanSound8K")
    st.sidebar.caption("Audio Classification Dashboard")
    halaman = st.sidebar.radio("Navigasi", MENU, label_visibility="collapsed")
    st.sidebar.divider()
    st.sidebar.markdown("**Model deployment**  \nE3-SVM (RBF) · 84 fitur  \n10 kategori suara")
    with st.sidebar.expander("Status file hasil"):
        ok = 0
        for nama, ket in FILE_HASIL.items():
            ada = (HASIL_DIR / nama).exists()
            ok += ada
            st.markdown(f"{'✅' if ada else '❌'} `{nama}`")
        st.caption(f"{ok}/{len(FILE_HASIL)} file tersedia · model: {'✅' if MODEL_PATH.exists() else '❌'}")
    return halaman


def main() -> None:
    halaman = sidebar()
    if halaman == MENU[0]:
        halaman_beranda()
    elif halaman == MENU[1]:
        halaman_perbandingan()
    elif halaman == MENU[2]:
        halaman_fitur()
    elif halaman == MENU[3]:
        halaman_evaluasi()
    elif halaman == MENU[4]:
        halaman_tambahan()
    else:
        halaman_prediksi()


main()
