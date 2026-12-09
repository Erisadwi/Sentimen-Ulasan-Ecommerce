
import pandas as pd
import os
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# ============================================================
# 1. KONFIGURASI
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR.parent / 'hasil_model'
OUTPUT_DIR = BASE_DIR.parent / 'hasil_evaluasi'

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PREDICTION_PATH = DATA_DIR / 'hasil_prediksi.csv'

LABELS = ['Negatif', 'Positif']

MODEL_NAMES = [
    'Naive Bayes',
    'KNN'
]

print("=" * 65)
print("             EVALUASI MODEL MACHINE LEARNING")
print("                ANALISIS SENTIMEN SHOPEE")
print("=" * 65)


# ============================================================
# 2. MEMUAT HASIL PREDIKSI
# ============================================================

print("\n[1] MEMUAT HASIL PREDIKSI")

if not PREDICTION_PATH.exists():
    raise FileNotFoundError(
        f"File hasil prediksi tidak ditemukan: {PREDICTION_PATH}\n"
        "Jalankan modeling.py terlebih dahulu."
    )

df = pd.read_csv(
    PREDICTION_PATH,
    encoding='utf-8-sig'
)

kolom_wajib = [
    'sentimen_aktual',
    'prediksi_naive_bayes',
    'prediksi_knn'
]

for kolom in kolom_wajib:
    if kolom not in df.columns:
        raise ValueError(
            f"Kolom {kolom} tidak ditemukan."
        )

df = df.dropna(subset=kolom_wajib).copy()

if df.empty:
    raise ValueError("Data prediksi kosong.")

y_true = df['sentimen_aktual']

y_pred_nb = df['prediksi_naive_bayes']
y_pred_knn = df['prediksi_knn']

print("Data prediksi berhasil dimuat.")
print("Jumlah data testing:", len(df))

print("\nDistribusi sentimen aktual:")
print(y_true.value_counts())


# ============================================================
# 3. FUNGSI PERHITUNGAN METRIK EVALUASI
# ============================================================

def evaluasi_model(y_true, y_pred, nama_model):

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    precision = precision_score(
        y_true,
        y_pred,
        labels=LABELS,
        average='macro',
        zero_division=0
    )

    recall = recall_score(
        y_true,
        y_pred,
        labels=LABELS,
        average='macro',
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        y_pred,
        labels=LABELS,
        average='macro',
        zero_division=0
    )

    hasil = {
        'Model': nama_model,
        'Accuracy': accuracy,
        'Precision Macro': precision,
        'Recall Macro': recall,
        'F1-Score Macro': f1
    }

    return hasil


# ============================================================
# 4. EVALUASI NAIVE BAYES DAN KNN
# ============================================================

print("\n[2] PROSES EVALUASI MODEL")

hasil_nb = evaluasi_model(
    y_true,
    y_pred_nb,
    'Naive Bayes'
)

hasil_knn = evaluasi_model(
    y_true,
    y_pred_knn,
    'KNN'
)

df_evaluasi = pd.DataFrame([
    hasil_nb,
    hasil_knn
])

print("\nHASIL PERBANDINGAN METRIK EVALUASI")
print("=" * 65)

print(
    df_evaluasi.to_string(
        index=False,
        formatters={
            'Accuracy': '{:.4f}'.format,
            'Precision Macro': '{:.4f}'.format,
            'Recall Macro': '{:.4f}'.format,
            'F1-Score Macro': '{:.4f}'.format
        }
    )
)


# ============================================================
# 5. CLASSIFICATION REPORT
# ============================================================

print("\n[3] CLASSIFICATION REPORT")

report_nb = classification_report(
    y_true,
    y_pred_nb,
    labels=LABELS,
    target_names=LABELS,
    digits=4,
    zero_division=0
)

report_knn = classification_report(
    y_true,
    y_pred_knn,
    labels=LABELS,
    target_names=LABELS,
    digits=4,
    zero_division=0
)

print("\n--- NAIVE BAYES ---")
print(report_nb)

print("\n--- K-NEAREST NEIGHBOR ---")
print(report_knn)


# ============================================================
# 6. CONFUSION MATRIX NAIVE BAYES
# ============================================================

print("\n[4] CONFUSION MATRIX")

cm_nb = confusion_matrix(
    y_true,
    y_pred_nb,
    labels=LABELS
)

print("\nConfusion Matrix Naive Bayes:")
print(cm_nb)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm_nb,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=LABELS,
    yticklabels=LABELS
)

plt.title('Confusion Matrix - Naive Bayes')
plt.xlabel('Prediksi')
plt.ylabel('Aktual')
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / 'confusion_matrix_naive_bayes.png',
    dpi=300
)
plt.show()
plt.close()


# ============================================================
# 7. CONFUSION MATRIX KNN
# ============================================================

cm_knn = confusion_matrix(
    y_true,
    y_pred_knn,
    labels=LABELS
)

print("\nConfusion Matrix KNN:")
print(cm_knn)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm_knn,
    annot=True,
    fmt='d',
    cmap='Greens',
    xticklabels=LABELS,
    yticklabels=LABELS
)

plt.title('Confusion Matrix - KNN')
plt.xlabel('Prediksi')
plt.ylabel('Aktual')
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / 'confusion_matrix_knn.png',
    dpi=300
)
plt.show()
plt.close()


# ============================================================
# 8. VISUALISASI PERBANDINGAN METRIK
# ============================================================

print("\n[5] VISUALISASI PERBANDINGAN MODEL")

df_plot = df_evaluasi.set_index('Model')

df_plot.plot(
    kind='bar',
    figsize=(10, 6),
    ylim=(0, 1),
    width=0.7
)

plt.title('Perbandingan Kinerja Naive Bayes dan KNN')
plt.xlabel('Model')
plt.ylabel('Nilai Metrik')
plt.xticks(rotation=0)
plt.legend(loc='lower right')
plt.grid(axis='y', linestyle='--', alpha=0.5)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / 'perbandingan_model.png',
    dpi=300
)

plt.show()
plt.close()


# ============================================================
# 9. MENYIMPAN HASIL EVALUASI
# ============================================================

print("\n[6] MENYIMPAN HASIL EVALUASI")

# Menyimpan tabel metrik
df_evaluasi.to_csv(
    OUTPUT_DIR / 'hasil_evaluasi.csv',
    index=False,
    encoding='utf-8-sig'
)

# Menyimpan classification report
with open(
    OUTPUT_DIR / 'classification_report.txt',
    'w',
    encoding='utf-8'
) as file:

    file.write("CLASSIFICATION REPORT NAIVE BAYES\n")
    file.write("=" * 50 + "\n")
    file.write(report_nb)

    file.write("\n\nCLASSIFICATION REPORT KNN\n")
    file.write("=" * 50 + "\n")
    file.write(report_knn)


# Menyimpan confusion matrix
df_cm_nb = pd.DataFrame(
    cm_nb,
    index=[f'Aktual {x}' for x in LABELS],
    columns=[f'Prediksi {x}' for x in LABELS]
)

df_cm_knn = pd.DataFrame(
    cm_knn,
    index=[f'Aktual {x}' for x in LABELS],
    columns=[f'Prediksi {x}' for x in LABELS]
)

df_cm_nb.to_csv(
    OUTPUT_DIR / 'confusion_matrix_naive_bayes.csv',
    encoding='utf-8-sig'
)

df_cm_knn.to_csv(
    OUTPUT_DIR / 'confusion_matrix_knn.csv',
    encoding='utf-8-sig'
)


# ============================================================
# 10. MENENTUKAN MODEL TERBAIK
# ============================================================

print("\n[7] PERBANDINGAN MODEL TERBAIK")

model_terbaik = df_evaluasi.loc[
    df_evaluasi['F1-Score Macro'].idxmax()
]

print("Model terbaik berdasarkan F1-Score Macro:")
print("Model     :", model_terbaik['Model'])
print("Accuracy  :", round(model_terbaik['Accuracy'], 4))
print("Precision :", round(model_terbaik['Precision Macro'], 4))
print("Recall    :", round(model_terbaik['Recall Macro'], 4))
print("F1-Score  :", round(model_terbaik['F1-Score Macro'], 4))


# ============================================================
# 11. RINGKASAN EVALUASI
# ============================================================

print("\n" + "=" * 65)
print("                  EVALUASI SELESAI")
print("=" * 65)

print("Jumlah data testing :", len(df))
print("Jumlah model         :", len(MODEL_NAMES))

print("\nFile hasil evaluasi:")

for file in sorted(OUTPUT_DIR.iterdir()):
    print("-", file.name)

print("\nLokasi penyimpanan:")
print(OUTPUT_DIR)

print("\nSeluruh proses evaluasi berhasil dijalankan.")
print("=" * 65)


# ============================================================
# 12. ANALISIS HASIL EVALUASI BASELINE
# ============================================================

print("\n[8] ANALISIS HASIL EVALUASI BASELINE")

for _, row in df_evaluasi.iterrows():

    print("\nModel:", row['Model'])

    accuracy = row['Accuracy']
    precision = row['Precision Macro']
    recall = row['Recall Macro']
    f1 = row['F1-Score Macro']

    print("Accuracy        :", round(accuracy, 4))
    print("Precision Macro :", round(precision, 4))
    print("Recall Macro    :", round(recall, 4))
    print("F1-Score Macro  :", round(f1, 4))

    # Analisis performa
    if f1 >= 0.80:
        print("Analisis: Model memiliki performa baseline yang baik.")

    elif f1 >= 0.60:
        print("Analisis: Model memiliki performa baseline cukup baik.")
        print("Perlu dilakukan optimasi parameter.")

    else:
        print("Analisis: Performa baseline masih rendah.")
        print("Perlu dilakukan evaluasi dan perbaikan model.")

    # Analisis keseimbangan Precision dan Recall
    if abs(precision - recall) > 0.10:
        print(
            "Catatan: Terdapat perbedaan Precision dan Recall "
            "yang cukup besar."
        )

    print("Rencana perbaikan:")
    print("- Melakukan hyperparameter tuning.")
    print("- Mengoptimalkan parameter TF-IDF.")
    print("- Mengevaluasi distribusi kelas sentimen.")
    print("- Membandingkan performa model setelah optimasi.")


# ============================================================
# 13. MENYIMPAN HASIL BASELINE
# ============================================================

df_evaluasi.to_csv(
    OUTPUT_DIR / 'hasil_evaluasi_baseline.csv',
    index=False,
    encoding='utf-8-sig'
)

print("\nHasil evaluasi baseline berhasil disimpan.")
