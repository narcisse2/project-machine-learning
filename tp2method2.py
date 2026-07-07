#Importation des bibliothèques
"""
tensorflow : Bibliothèque pour créer et entraîner des réseaux de neurones.
layers, models, optimizers : Modules de Keras (inclus dans TensorFlow) pour construire des modèles de réseaux de neurones.
numpy : Bibliothèque pour les opérations numériques.
os : Module pour interagir avec le système de fichiers.
cv2 : OpenCV, bibliothèque pour le traitement des images.
train_test_split : Fonction de scikit-learn pour diviser le dataset en ensembles d'entraînement et de test.
matplotlib.pyplot : Bibliothèque pour la visualisation des données.
"""
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers
import numpy as np
import os
import cv2
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# Load and Preprocess Dataset
"""
Cette fonction charge les images depuis le chemin spécifié, les redimensionne et les normalise. 
Les étiquettes des images sont également chargées.
"""
def load_images(data_path): #Fonction pour charger les images et leurs étiquettes depuis un chemin spécifié.
    images = [] #Initialisation d'une liste pour stocker les images.
    labels = [] #Initialisation d'une liste pour stocker les étiquettes.
    for label in os.listdir(data_path): #Boucle sur chaque dossier (étiquette) dans le chemin spécifié.
        label_path = os.path.join(data_path, label)
        for image_name in os.listdir(label_path): # Boucle sur chaque image dans le dossier de l'étiquette.
            image_path = os.path.join(label_path, image_name)
            image = cv2.imread(image_path)
            image = cv2.resize(image, (128, 128))
            images.append(image)
            labels.append(label)
    images = np.array(images)
    labels = np.array(labels)
    return images, labels #Retourne les images et les étiquettes.

data_path = r"C:\Users\thuyt\Documents\laptop\EFREI\Efrei 2024_2025 M2\machine learning\TPml\data"
images, labels = load_images(data_path)
images = images / 255.0  # Normalisation des images en divisant par 255 pour que les valeurs soient entre 0 et 1.

# Convert Labels to Integers
"""
Les étiquettes sont converties en entiers pour faciliter le traitement.
"""
unique_labels = np.unique(labels) #Obtention des étiquettes uniques.
label_to_int = {label: idx for idx, label in enumerate(unique_labels)} #Création d'un dictionnaire pour mapper les étiquettes à des entiers.
labels = np.array([label_to_int[label] for label in labels]) #Conversion des étiquettes en entiers.

# Split Dataset
"""
Le dataset est divisé en ensembles d'entraînement et de test.
"""
train_images, test_images, train_labels, test_labels = train_test_split(images, labels, test_size=0.2, random_state=42)

# Build Siamese Network
"""
Nous construisons un modèle de réseau siamois avec des couches convolutives et une couche Lambda 
pour calculer la distance entre les paires d'images.
"""

def build_siamese_model(input_shape): # Fonction pour construire le modèle de réseau siamois.
    input = layers.Input(input_shape) #Définition de la couche d'entrée.
    x = layers.Conv2D(64, (3, 3), activation='relu')(input) #Première couche convolutive avec 64 filtres, taille de filtre 3x3, et activation ReLU.
    x = layers.MaxPooling2D((2, 2))(x) # Première couche de pooling avec taille de pool 2x2.
    x = layers.Conv2D(128, (3, 3), activation='relu')(x) #Deuxième couche convolutive avec 128 filtres.
    x = layers.MaxPooling2D((2, 2))(x) #Deuxième couche de pooling.
    x = layers.Conv2D(256, (3, 3), activation='relu')(x) #Troisième couche convolutive avec 256 filtres.
    x = layers.MaxPooling2D((2, 2))(x) #Troisième couche de pooling.
    x = layers.Flatten()(x) # Aplatissement des sorties des couches précédentes.
    x = layers.Dense(512, activation='relu')(x) #Couche dense avec 512 neurones et activation ReLU.
    model = models.Model(input, x) #Création du modèle
    return model #Retourne le modèle

input_shape = (128, 128, 3) #Définition de la forme d'entrée des images.
base_model = build_siamese_model(input_shape) #Construction du modèle de base.

input_a = layers.Input(shape=input_shape)#Définition de la première entrée du modèle siamois.
input_b = layers.Input(shape=input_shape) # Définition de la deuxième entrée du modèle siamois.

output_a = base_model(input_a) #Sortie du modèle de base pour la première entrée.
output_b = base_model(input_b) #Sortie du modèle de base pour la deuxième entrée.

distance = layers.Lambda(lambda embeddings: tf.reduce_sum(tf.square(embeddings[0] - embeddings[1]), axis=1))([output_a, output_b]) #Calcul de la distance entre les deux sorties.
siamese_model = models.Model(inputs=[input_a, input_b], outputs=distance) # Création du modèle siamois.

# Define Loss and Optimizer
"""
La fonction de perte contrastive est définie pour entraîner le modèle, et l'optimiseur Adam est utilisé.
"""
def contrastive_loss(y_true, y_pred): #Fonction de perte contrastive.
    margin = 1
    return tf.reduce_mean(y_true * tf.square(y_pred) + (1 - y_true) * tf.square(tf.maximum(margin - y_pred, 0)))

siamese_model.compile(loss=contrastive_loss, optimizer=optimizers.Adam(0.0001))

# Create Pairs for Training
"""
Cette fonction crée des paires d'images pour l'entraînement, avec des paires positives et négatives.
"""
def create_pairs(images, labels):
    pairs = []
    labels_pairs = []
    num_classes = len(np.unique(labels))
    class_indices = [np.where(labels == i)[0] for i in range(num_classes)]
    for idx1 in range(len(images)):
        current_image = images[idx1]
        label = labels[idx1]
        idx2 = np.random.choice(class_indices[label])
        positive_image = images[idx2]
        pairs += [[current_image, positive_image]]
        labels_pairs += [1]
        negative_label = (label + np.random.randint(1, num_classes)) % num_classes
        idx2 = np.random.choice(class_indices[negative_label])
        negative_image = images[idx2]
        pairs += [[current_image, negative_image]]
        labels_pairs += [0]
    return np.array(pairs), np.array(labels_pairs)

train_pairs, train_labels_pairs = create_pairs(train_images, train_labels)
test_pairs, test_labels_pairs = create_pairs(test_images, test_labels)

# Generate Dynamic Comments
"""
Les commentaires dynamiques sont générés pour chaque paire d'images.
"""
def generate_comments(pairs, labels_pairs):
    comments = []
    for i in range(len(pairs)):
        comment_a = f"Image {i+1} - This is a {'positive' if labels_pairs[i] == 1 else 'negative'} pair."
        comment_b = f"Image {i+1} - This is a {'positive' if labels_pairs[i] == 1 else 'negative'} pair."
        comments.append([comment_a, comment_b])
    return comments

comments = generate_comments(train_pairs, train_labels_pairs)

# Display Sample Pairs with Comments
"""
Les paires d'images sont affichées avec des commentaires dynamiques.
"""
def display_sample_pairs_with_comments(pairs, labels_pairs, comments, num_samples=5):
    plt.figure(figsize=(10, 5))
    for i in range(num_samples):
        ax = plt.subplot(2, num_samples, i + 1)
        plt.imshow(pairs[i, 0])
        ax.set_title(f'Label: {labels_pairs[i]}')
        plt.xlabel(comments[i][0])
        ax = plt.subplot(2, num_samples, i + 1 + num_samples)
        plt.imshow(pairs[i, 1])
        ax.set_title(f'Label: {labels_pairs[i]}')
        plt.xlabel(comments[i][1])
    plt.show()

display_sample_pairs_with_comments(train_pairs, train_labels_pairs, comments)

# Train the Model
"""
Le modèle est entraîné avec les paires d'images.
"""
siamese_model.fit([train_pairs[:, 0], train_pairs[:, 1]], train_labels_pairs, epochs=10, batch_size=32)

# Evaluate the Model
"""
Le modèle est évalué sur l'ensemble de test.
"""
loss = siamese_model.evaluate([test_pairs[:, 0], test_pairs[:, 1]], test_labels_pairs)
print(f'Test Loss: {loss}')

# Generate Comments for Test Pairs
test_comments = generate_comments(test_pairs, test_labels_pairs)

# Display Sample Test Pairs with Comments
display_sample_pairs_with_comments(test_pairs, test_labels_pairs, test_comments)
"""
Les paires de test sont affichées avec des commentaires dynamiques.
"""



"""
Bonjour Monsieur,

Nous souhaitons effectuer une analyse détaillée des résultats obtenus ainsi qu’un compte rendu général. 

Un rapport détaillé a été rédigé et est disponible dans un fichier PDF séparé.

Par ailleurs, chaque ligne de code est soigneusement commentée pour une meilleure compréhension.

Bien cordialement.
"""