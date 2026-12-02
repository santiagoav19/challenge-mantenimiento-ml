"""
entrenar.py — Entrenamiento del modelo de Mantenimiento Predictivo
Lee sensores_planta.csv, entrena un RandomForestClassifier y exporta modelo_mantenimiento.pkl
"""
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

COLUMNAS = ["temperatura_c", "vibracion_mms", "horas_operacion", "presion_psi"]
OBJETIVO = "estado"

# 1. Cargar y limpiar datos
df = pd.read_csv("sensores_planta.csv")
print(f"📄 Registros leídos: {len(df)}")
df = df.dropna()
print(f"🧹 Registros después de dropna(): {len(df)}")
print("📊 Registros por estado:")
print(df[OBJETIVO].value_counts().sort_index().to_string())

# 2. Separar variables de entrada (X) y objetivo (y)
X = df[COLUMNAS]
y = df[OBJETIVO]

# 3. División 80% entrenamiento / 20% prueba
#    stratify=y mantiene la misma proporción de cada estado en ambos conjuntos
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 4. Entrenar el modelo
modelo = RandomForestClassifier(n_estimators=100, random_state=42)
modelo.fit(X_train, y_train)

# 5. Evaluar
y_pred = modelo.predict(X_test)
precision = accuracy_score(y_test, y_pred)
print(f"\n🎯 Precisión del modelo (Accuracy): {precision * 100:.2f}%")
print(classification_report(
    y_test, y_pred,
    target_names=["0 Normal", "1 Preventivo", "2 Crítico"],
    zero_division=0,
))

if precision < 0.80:
    print("⚠️ La precisión es menor a 80%. Revisa tus registros nuevos.")

# 6. Exportar el modelo
joblib.dump(modelo, "modelo_mantenimiento.pkl")
print("💾 Modelo exportado como modelo_mantenimiento.pkl")
