import pandas as pd
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

# Veri setini yükleme ve DataFrame oluşturma
iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)

X = df
y = iris.target

# Eğitim ve test setlerine ayırma
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)



# Sınıflandırma modeli oluşturma ve eğitme (k=5)
model = KNeighborsClassifier(n_neighbors=5)
model.fit(X_train, y_train)

# Test verisi üzerinde tahmin ve metrikler
y_pred = model.predict(X_test)
dogruluk = accuracy_score(y_test, y_pred)

print(f"Doğruluk Oranı (Accuracy): {dogruluk:.4f} (%{dogruluk * 100:.2f})")
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# Yeni bir çiçeğin ölçüleriyle tür tahmini (sütun adlarıyla uyumlu DataFrame)
yeni_cicek = pd.DataFrame(
    [[5.1, 3.5, 1.4, 0.2]],
    columns=X.columns,
)
tahmin_indeks = model.predict(yeni_cicek)[0]
print("Yeni çiçek tahmini:", iris.target_names[tahmin_indeks])

import sys

if dogruluk == 1.0:
    sys.exit(10)   # Tam isabet durumunda 10 koduyla çık
else:
    sys.exit(20)   # Diğer durumlarda 20 koduyla çık
