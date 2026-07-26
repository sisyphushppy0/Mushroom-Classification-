import pandas as pd

columns = [
    'class', 'cap-shape', 'cap-surface', 'cap-color', 'bruises', 'odor',
    'gill-attachment', 'gill-spacing', 'gill-size', 'gill-color',
    'stalk-shape', 'stalk-root', 'stalk-surface-above-ring',
    'stalk-surface-below-ring', 'stalk-color-above-ring',
    'stalk-color-below-ring', 'veil-type', 'veil-color', 'ring-number',
    'ring-type', 'spore-print-color', 'population', 'habitat'
]

df = pd.read_csv('data/agaricus-lepiota.csv', sep=';', header=None, names=columns)

print("Shape:", df.shape)
print()
print("=== Cek NaN ===")
print(df.isnull().sum().sum(), "NaN ditemukan")
print()
print("=== Cek tanda '?' ===")
q = (df == '?').sum()
print(q[q > 0])
df['stalk-root'] = df['stalk-root'].replace('?', 'unknown')

# cek apakah telah diganti
print("=== Cek tanda '?' setelah diganti ===")
q = (df == '?').sum()
print(q[q > 0]) if q.sum() > 0 else print("Tidak ada tanda '?' yang tersisa")

#cek tipe data tiap kolom 
print("=== Cek tipe data tiap kolom ===")
print(df.dtypes)

print()
print("=== Ringkasan ===")
kolom_numerik = df.select_dtypes(include='number').columns
kolom_teks = df.select_dtypes(exclude='number').columns

print("Jumlah kolom numerik:", len(kolom_numerik))
print("Jumlah kolom teks:", len(kolom_teks))
print("Nama kolom teks:", list(kolom_teks))

# Encode target: e -> 0, p -> 1
df['class'] = df['class'].map({'e': 0, 'p': 1})

# Pemisahan fitur (X) dan target (y)
X = df.drop(columns=['class'])
y = df['class']

# One-hot encoding untuk semua fitur
X_encoded = pd.get_dummies(X)

print("Shape sebelum encoding:", X.shape)
print("Shape sesudah encoding:", X_encoded.shape)

#cek imbalanced
print("=== distribusi kelas (class) ===")
print(df['class']. value_counts())
print()
print("=== persentase ===")
print(df['class']. value_counts(normalize=True) * 100)

#split data menjadi train dan test
from sklearn.model_selection import train_test_split

x_train, x_test, y_train, y_test = train_test_split(X_encoded, y, test_size=0.2, random_state=42)

print("jumlah data train:", x_train.shape[0])
print("jumlah data test:", x_test.shape[0])
print()
print("distribusi y_train:")
print(y_train.value_counts(normalize=True) * 100)
print()
print("distribusi y_test:")
print(y_test.value_counts(normalize=True) * 100)

#latih
from sklearn.linear_model import LogisticRegression
#buat model
model = LogisticRegression(max_iter=1000)
#latih model
model.fit(x_train, y_train)

print("model berhasil dilatih")

#uji model
y_pred = model.predict(x_test)
#evaluasi model
from sklearn.metrics import accuracy_score, classification_report
akurasi = accuracy_score(y_test, y_pred)
print("Akurasi:", akurasi)
print()
print(classification_report(y_test, y_pred))

#evaluasi model
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
y_pred = model.predict(x_test)
akurasi = accuracy_score(y_test, y_pred)
print("Akurasi:", akurasi)
print()
print("=== Classification Report ===")
print(classification_report(y_test, y_pred))
print("=== Confusion Matrix ===")
print(confusion_matrix(y_test, y_pred))

#visualisasi confusion matrix
import matplotlib.pyplot as plt
import seaborn as sns

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Edible', 'Poisonous'],
            yticklabels=['Edible', 'Poisonous'])
plt.xlabel('Prediksi Model')
plt.ylabel('Jawaban Asli')
plt.title('Confusion Matrix')
plt.show()

#visualisasi feature importance
import pandas as pd

# Ambil koefisien dari model (semakin besar nilai, semakin berpengaruh)
koefisien = pd.Series(model.coef_[0], index=X_encoded.columns)
top_15 = koefisien.abs().sort_values(ascending=False).head(15)

plt.figure(figsize=(8, 6))
koefisien[top_15.index].sort_values().plot(kind='barh', color='teal')
plt.xlabel('Koefisien (pengaruh terhadap prediksi poisonous)')
plt.title('15 Fitur Paling Berpengaruh')
plt.tight_layout()
plt.show()