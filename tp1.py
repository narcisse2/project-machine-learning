#Importation des bibliothèques nécessaires: numpy, pandas, tensorflow, keras, et divers modules de 
#scikit-learn pour le prétraitement des données et l'évaluation du modèle.
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics import classification_report

# === Charger les données ===
# Chargement des données: Lecture du fichier de données de formation KDDTrain+.
train_path = r"C:\Users\thuyt\Documents\laptop\EFREI\Efrei 2024_2025 M2\machine learning\TPml\KDDTrain+.txt"
df = pd.read_csv(train_path, header=None, encoding="ISO-8859-1")

# Définir la colonne des labels
label_col = 41 #La colonne 41 est définie comme la colonne des labels et convertie en type chaîne.
df[label_col] = df[label_col].astype(str)

# Filtrer uniquement les connexions normales
# Sélection des lignes où les connexions sont normales.
normal_data = df[df[label_col] == "normal"].copy()

# Supprimer la dernière colonne inutile
if '42' in normal_data.columns:
    normal_data.drop(columns=['42'], inplace=True)

# Convertir tous les noms de colonnes en chaînes de caractères
normal_data.columns = normal_data.columns.astype(str)

# Identifier les colonnes catégorielles et numériques
cat_cols = ['1', '2', '3']
num_cols = [col for col in normal_data.columns if col not in cat_cols + [str(label_col)]]

# Convertir les colonnes catégorielles en type 'category' et les colonnes numériques en type 'float'
for col in cat_cols:
    normal_data[col] = normal_data[col].astype('category')
for col in num_cols:
    normal_data[col] = normal_data[col].astype('float')

# Création d'une nouvelle fonctionnalité d'interaction et ajout de cette colonne aux colonnes numériques.
normal_data['new_feature'] = normal_data['1'].cat.codes * normal_data['2'].cat.codes  # Interaction feature
num_cols.append('new_feature')

# === Pipeline de prétraitement ===
# Définition d'un pipeline de prétraitement pour les colonnes catégorielles et numériques.
preprocessor = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ("num", MinMaxScaler(), num_cols)
])

# Appliquer le pipeline de transformation :Application du pipeline de prétraitement aux données normales.
X = normal_data.drop(columns=[str(label_col)])
X_scaled = preprocessor.fit_transform(X)

# Séparer les données en train / validation
X_train, X_val = train_test_split(X_scaled, test_size=0.15, random_state=42)

# === Autoencoder amélioré ===
input_dim = X_train.shape[1]
encoding_dim = 64  # Augmenter la taille de l'encodage
# Définition des dimensions: Définition des dimensions d'entrée et d'encodage pour l'autoencodeur.
# Définition du modèle Autoencoder
input_layer = keras.layers.Input(shape=(input_dim,))
encoded = keras.layers.Dense(encoding_dim, activation='relu')(input_layer)
encoded = keras.layers.Dropout(0.3)(encoded)
encoded = keras.layers.Dense(32, activation='relu')(encoded)
encoded = keras.layers.Dense(16, activation='relu')(encoded)

decoded = keras.layers.Dense(32, activation='relu')(encoded)
decoded = keras.layers.Dense(64, activation='relu')(decoded)
decoded = keras.layers.Dense(input_dim, activation='sigmoid')(decoded)

autoencoder = keras.Model(inputs=input_layer, outputs=decoded)
autoencoder.compile(optimizer='adam', loss='mae')

# Entraînement du modèle
autoencoder.fit(X_train, X_train,
                epochs=50,
                batch_size=32,
                shuffle=True,
                validation_data=(X_val, X_val))

# Fonction de calcul d'erreur de reconstruction 
def reconstruction_error(X, model):
    X_pred = model.predict(X)
    return np.mean(np.abs(X - X_pred), axis=1)  

# Détermination dynamique du seuil 
errors = reconstruction_error(X_val, autoencoder)
threshold_90 = np.percentile(errors, 90)  # 90th percentile

print(f"Seuil d'erreur (90e percentile) : {threshold_90:.4f}")

# === Charger et tester sur les nouvelles données ===
test_path = r"C:\Users\thuyt\Documents\laptop\EFREI\Efrei 2024_2025 M2\machine learning\TPml\KDDTest+.txt"
df_test = pd.read_csv(test_path, header=None, encoding="ISO-8859-1")

# Préparer les données de test
df_test[label_col] = df_test[label_col].astype(str)
df_test.columns = df_test.columns.astype(str)

# Ajouter la colonne 'new_feature' au test set
df_test['new_feature'] = df_test['1'].astype('category').cat.codes * df_test['2'].astype('category').cat.codes

# Supprimer la colonne 42 si elle existe
if '42' not in df_test.columns:
    df_test['42'] = 0  # Ajouter une colonne 42 avec des valeurs par défaut

X_test = df_test.drop(columns=[str(label_col)])
y_test = df_test[str(label_col)].values

# Appliquer le prétraitement au test set
X_test_scaled = preprocessor.transform(X_test)

# Détection des attaques
def detect_attack(X, model, threshold):
    errors = reconstruction_error(X, model)
    return np.where(errors > threshold, "Attack", "normal")

# Tester avec le seuil de 90e percentile
y_pred_90 = detect_attack(X_test_scaled, autoencoder, threshold_90)

# Évaluation du modèle
print("\nClassification Report (90e percentile):")
print(classification_report(np.where(y_test == "normal", "normal", "Attack"), y_pred_90, zero_division=1))


"""
Bonjour Monsieur,

Nous souhaitons effectuer une analyse détaillée des résultats obtenus ainsi qu’un compte rendu général. 

Un rapport détaillé a été rédigé et est disponible dans un fichier PDF séparé.

Par ailleurs, chaque ligne de code est soigneusement commentée pour une meilleure compréhension.

Bien cordialement.
"""