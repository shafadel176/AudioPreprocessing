# ==============================================================
# CELL 14.1 - EXPORT MODEL DEPLOYMENT (E3-SVM) UNTUK STREAMLIT
# ==============================================================
# Tujuan : melatih ulang SATU pipeline (skenario & model terbaik hasil 10-fold CV)
#          pada seluruh 8.732 observasi, lalu menyimpannya untuk prediksi audio baru.
# Catatan: model ini HANYA untuk deployment. Performanya pada data latih TIDAK
#          dilaporkan dan TIDAK boleh dipakai sebagai hasil evaluasi penelitian.
#          Seluruh angka evaluasi tetap berasal dari 10-fold CV (Bagian 8-11).
# Tidak ada kondisi eksperimen yang dilatih ulang di cell ini (hanya 1 model).
# ==============================================================
import joblib

# --- 1. Ambil skenario & model terbaik dari hasil evaluasi (macro F1 rata-rata 10 fold) ---
k_terbaik = df_ringkas.set_index("kondisi")["f1_macro_mean"].idxmax()
skenario_dep, model_dep = k_terbaik.split("-")
assert (skenario_dep, model_dep) == tuple(MODEL_TERBAIK), \
    f"Model terbaik di df_ringkas ({k_terbaik}) tidak sama dengan MODEL_TERBAIK {MODEL_TERBAIK}."
assert (skenario_dep, model_dep) == ("E3", "SVM"), \
    f"Model terbaik berubah menjadi {k_terbaik}. Cell ini dan app.py dirancang untuk E3-SVM."
print(f"Model deployment : {k_terbaik}  (macro F1 CV = {df_ringkas.set_index('kondisi').loc[k_terbaik, 'f1_macro_mean']:.4f})")

# --- 2. Daftar fitur skenario terbaik (E3 = 80 MFCC + 2 ZCR + 2 RMS = 84) ---
kolom_dep = list(SKENARIO_KOLOM[skenario_dep])
assert len(kolom_dep) == 84
assert kolom_dep == FITUR_MFCC + FITUR_ZCR + FITUR_RMS, "Urutan kolom E3 tidak sesuai."
METADATA = {"slice_file_name", "fsID", "fold", "classID", "class", "salience"}
assert not (set(kolom_dep) & METADATA), "Ada kolom metadata di dalam daftar fitur!"

X_all = ambil_matriks(skenario_dep)          # hanya kolom fitur, float64
y_all = y_semua
assert X_all.shape == (len(df_fitur), 84) and np.isfinite(X_all).all()

# --- 3. Bangun pipeline dengan buat_model() (konfigurasi sama dengan eksperimen) ---
pipeline_dep = buat_model(model_dep)
langkah = [type(s).__name__ for _, s in pipeline_dep.steps]
clf = pipeline_dep.named_steps["clf"]
assert langkah == ["StandardScaler", "SVC"], langkah
assert (clf.kernel, clf.C, clf.gamma, clf.class_weight) == ("rbf", 10, "scale", "balanced")
assert clf.probability is False                       # sama dengan eksperimen: tanpa probabilitas

# --- 4. Latih ulang pada SELURUH data (hanya untuk deployment) ---
t0 = time.time()
pipeline_dep.fit(X_all, y_all)
print(f"Pipeline dilatih pada {X_all.shape[0]} observasi x {X_all.shape[1]} fitur "
      f"({time.time() - t0:.1f} detik)")
assert pipeline_dep.n_features_in_ == 84
assert list(pipeline_dep.classes_) == list(CLASS_IDS)

# --- 5. Simpan pipeline + metadata ---
ref = df_ringkas.set_index("kondisi").loc[k_terbaik]
artefak = {
    "pipeline"        : pipeline_dep,
    "scenario"        : skenario_dep,
    "scenario_label"  : SKENARIO_LABEL[skenario_dep],
    "model_code"      : model_dep,
    "model_label"     : "SVM (RBF)",
    "model_params"    : dict(MODEL_CONFIG[model_dep]),
    "feature_names"   : kolom_dep,                # 84 nama fitur, URUTAN = urutan saat training
    "n_features"      : len(kolom_dep),
    "all_feature_names": list(NAMA_FITUR),        # 90 fitur hasil ekstrak_fitur_sinyal()
    "class_ids"       : list(CLASS_IDS),
    "class_names"     : {int(k): v for k, v in CLASS_NAMES.items()},
    "audio_config"    : {"sample_rate": SAMPLE_RATE, "n_fft": N_FFT, "hop_length": HOP_LENGTH,
                         "n_mfcc": N_MFCC, "n_mels": 128, "mono": True,
                         "min_samples_zero_pad": N_FFT, "amplitude_normalization": False,
                         "std_ddof": 0},
    "training_info"   : {"n_samples": int(len(y_all)),
                         "class_counts": {int(k): int(v) for k, v in
                                          zip(*np.unique(y_all, return_counts=True))},
                         "catatan": "Dilatih ulang pada seluruh data HANYA untuk deployment. "
                                    "Bukan model evaluasi."},
    "cv_reference"    : {"kondisi": k_terbaik,
                         "accuracy_mean": float(ref["accuracy_mean"]),
                         "f1_macro_mean": float(ref["f1_macro_mean"]),
                         "sumber": "10-fold CV predefined folds (bagian9_hasil_12_eksperimen.csv)"},
    "versions"        : {"python": sys.version.split()[0], "numpy": np.__version__,
                         "pandas": pd.__version__, "scikit-learn": sklearn.__version__,
                         "librosa": librosa.__version__, "joblib": joblib.__version__},
}
MODEL_DEPLOY_PATH = WORKING_DIR / "model_urbansound8k_deployment.joblib"
joblib.dump(artefak, MODEL_DEPLOY_PATH, compress=3)
print(f"Tersimpan: {MODEL_DEPLOY_PATH}  ({MODEL_DEPLOY_PATH.stat().st_size / 1024:.0f} KB)")

# --- 6. Uji pemuatan ulang (BUKAN evaluasi: tidak ada akurasi yang dihitung) ---
dimuat = joblib.load(MODEL_DEPLOY_PATH)
cuplikan = X_all[:5]
assert np.array_equal(dimuat["pipeline"].predict(cuplikan), pipeline_dep.predict(cuplikan))
assert dimuat["pipeline"].decision_function(cuplikan).shape == (5, 10)
assert dimuat["feature_names"] == kolom_dep and dimuat["n_features"] == 84
print("[OK] Model dapat dimuat ulang; jumlah fitur = 84; kelas =", dimuat["pipeline"].classes_.tolist())
print("Salin file ini ke folder project Streamlit (sejajar dengan app.py).")
