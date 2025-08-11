import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# 1. Baca file Excel (dengan header di baris pertama)
data = pd.read_excel("Dataset.xls")  # default header=0

# 2. Pisahkan fitur dan label
X = data.iloc[:, :-1]  # Semua kolom kecuali kolom terakhir (fitur)
y = data.iloc[:, -1]   # Kolom terakhir ("Klasifikasi") sebagai label

# 3. Split data (60% train, 40% test), stratified
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.4, stratify=y, random_state=42
)

# 4. Latih model
model = KNeighborsClassifier(n_neighbors=7)
model.fit(X_train, y_train)

# 5. Evaluasi
y_pred = model.predict(X_test)
print("=== Classification Report ===")
print(classification_report(y_test, y_pred))
print("=== Confusion Matrix ===")
print(confusion_matrix(y_test, y_pred))
print("Accuracy:", accuracy_score(y_test, y_pred))