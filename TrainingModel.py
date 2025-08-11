import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib

# 1. Baca dataset
data = pd.read_excel("Data.xlsx")

# 2. Pisahkan fitur dan label
X = data.iloc[:, :-1]
y = data.iloc[:, -1]

# 3. Split data: 90% training, 10% testing, tetap stratify agar distribusi label terjaga
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.4,
    stratify=y,
    random_state=42
)

# 4. Normalisasi fitur (Standarisasi)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
# dilakukan setelah split agar menghindari data leakage :contentReference[oaicite:1]{index=1}

# 5. Latih model KNN dengan k = 20
model = KNeighborsClassifier(n_neighbors=7)
model.fit(X_train_scaled, y_train)

# 6. Prediksi dan evaluasi
y_pred = model.predict(X_test_scaled)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# 7. Simpan model dan scaler
joblib.dump(model, "knn_model.pkl")
joblib.dump(scaler, "scaler_pkl.pkl")

