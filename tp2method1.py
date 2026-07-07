# 1.Importation des bibliothèques nécessaires
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.models import Model
from tensorflow.keras.layers import GlobalAveragePooling2D, Input
import faiss  # Efficient nearest neighbor search
from sklearn.model_selection import train_test_split

# 2. Load and preprocess CIFAR-10
# Chargement et Prétraitement des Données
def load_data():
    (x_train, y_train), (x_test, y_test) = keras.datasets.cifar10.load_data() #CIFAR-10 est chargé (50 000 images d’entraînement, 10 000 de test, réparties sur 10 classes).
    x_train, x_test = x_train / 255.0, x_test / 255.0  # Normalisation : Les valeurs des pixels sont mises entre [0,1] pour une convergence plus rapide du modèle.
    return x_train, y_train, x_test, y_test

# 3. Define feature extractor using ResNet50
""" 
ResNet50 est utilisé comme extracteur de caractéristiques.
La dernière couche est remplacée par une couche de global pooling pour extraire des caractéristiques sous forme de vecteur.
Une couche Dense(256) est ajoutée pour capturer encore plus d’informations discriminantes.
"""
def create_feature_extractor():
    base_model = ResNet50(weights='imagenet', include_top=False, input_shape=(32, 32, 3))
    x = GlobalAveragePooling2D()(base_model.output)  # Extract features
    model = Model(inputs=base_model.input, outputs=x)
    return model

#4. Extract features from images
"""
#Ce que fait cette fonction :
#Prend un ensemble d’images en entrée.
#Utilise ResNet50 pour transformer chaque image en vecteur de caractéristiques.
#Chaque image 32×32 devient un vecteur de caractéristiques de dimension 2048.

"""
def extract_features(model, images):
    return model.predict(images, batch_size=64, verbose=1)
#5. Construction de la Base de Données avec FAISS
"""
Détermine la dimension des vecteurs (2048 pour ResNet50).
Crée un index FAISS utilisant la distance euclidienne pour trouver l’image la plus proche.
Ajoute tous les vecteurs d’images d’entraînement dans l’index.
"""
def build_faiss_index(features):
    d = features.shape[1]  # Feature dimension
    index = faiss.IndexFlatL2(d)  # L2 (Euclidean) distance index
    index.add(features.astype(np.float32))  # Add features to index
    return index

#6. Recognize image using FAISS
"""
Normalise et met l’image en entrée sous forme de batch.
Utilise ResNet50 pour extraire le vecteur de caractéristiques de l’image testée.
Effectue une recherche dans FAISS pour trouver l’image la plus proche en base de données.
Retourne le label de l’image la plus proche.
"""
def recognize_image_faiss(image, model, faiss_index, labels):
    image = np.expand_dims(image, axis=0) / 255.0  # Normalize
    query_vector = model.predict(image).astype(np.float32)
    _, indices = faiss_index.search(query_vector, 1)  # Find nearest neighbor
    return labels[indices[0][0]]

#7. Main execution
"""
Charge et normalise les données CIFAR-10.
Crée l’extracteur de caractéristiques ResNet50.
Extrait les caractéristiques de toutes les images d’entraînement.
Construit l’index FAISS pour la recherche rapide.
Teste une image de CIFAR-10 et affiche le label prédit vs réel.
"""
x_train, y_train, x_test, y_test = load_data()
feature_extractor = create_feature_extractor()
train_features = extract_features(feature_extractor, x_train)
faiss_index = build_faiss_index(train_features)

#8. Test with a sample image
sample_image = x_test[0]
predicted_label = recognize_image_faiss(sample_image, feature_extractor, faiss_index, y_train)
print(f"Predicted Label: {predicted_label}, Actual Label: {y_test[0][0]}") 


"""
Bonjour Monsieur,

Nous souhaitons effectuer une analyse détaillée des résultats obtenus ainsi qu’un compte rendu général. 

Un rapport détaillé a été rédigé et est disponible dans un fichier PDF séparé.

Par ailleurs, chaque ligne de code est soigneusement commentée pour une meilleure compréhension.

Bien cordialement.
"""