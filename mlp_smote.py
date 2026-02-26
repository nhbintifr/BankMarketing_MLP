import pandas as pd
import requests
from zipfile import ZipFile
from io import BytesIO
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

url = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
print("⏳ Proses download dataset Bank Marketing ...")
response = requests.get(url)

with ZipFile(BytesIO(response.content)) as db:
    with db.open('bank.zip') as db_file:
        with ZipFile(BytesIO(db_file.read())) as db_read:
            with db_read.open('bank.csv') as db_ok:
                df = pd.read_csv(db_ok, sep=';')

x = df.drop('y', axis=1)
y = df['y']

cat = x.select_dtypes(include=['object', 'str']).columns.tolist()
num = x.select_dtypes(include=['number']).columns.tolist()

preprocessor = ColumnTransformer([
    ('num', StandardScaler(), num),
    ('cat', OneHotEncoder(drop='first', sparse_output=False), cat)
])

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

pipeline_smote = ImbPipeline(steps=[
    ('preprocessor', preprocessor),
    ('smote', SMOTE(random_state=42)),
    ('mlp', MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42))
])

print("🧠 Proses SMOTE terhadap imbalanced data ...")

pipeline_smote.fit(x_train, y_train)
print("✅ Training data Selesai!\n")

y_pred = pipeline_smote.predict(x_test)
akurasi = accuracy_score(y_test, y_pred)

print("📊 " + "="*30)
print(f"🌟 AKURASI MODEL : {akurasi * 100:.2f}% 🌟")
print("📊 " + "="*30 + "\n")

print("📋 Hasil Klasifikasi (Fokus recall untuk target 'yes'):")
print("-" * 55)
print(classification_report(y_test, y_pred))
print("-" * 55)

trained_mlp = pipeline_smote.named_steps['mlp']

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1) # Posisi kiri
plt.plot(trained_mlp.loss_curve_, color='purple', linewidth=2)
plt.title("Loss Curve", fontsize=14, pad=15)
plt.xlabel("Epoch", fontsize=11)
plt.ylabel("BCE", fontsize=11)
plt.grid(True, linestyle='--', alpha=0.6)

plt.subplot(1, 2, 2)
cm = confusion_matrix(y_test, y_pred)

sns.heatmap(cm, annot=True, fmt='d', cmap='Oranges',
            xticklabels=['No', 'Yes'],
            yticklabels=['No', 'Yes'],
            annot_kws={"size": 14, "weight": "bold"})

plt.title("Confusion Matrix (Dengan SMOTE)", fontsize=14, pad=15)
plt.xlabel("Hasil Prediksi Model", fontsize=10)
plt.ylabel("Data Asli", fontsize=10)

plt.tight_layout()
plt.show()