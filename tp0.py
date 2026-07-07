# Importation des bibliothèques
import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Input, Dense
from tensorflow.keras.models import Model
import matplotlib.pyplot as plt
from tensorflow.keras.datasets import mnist
from sklearn.manifold import TSNE

# 1. Chargement et Prétraitement des données
"""
Chargement du jeu de données MNIST.
Normalisation des pixels entre 0 et 1.
Transformation des images de (28,28) en vecteurs de taille 784.
"""
(x_train, y_train), (x_test, y_test) = mnist.load_data()
x_train, x_test = x_train / 255.0, x_test / 255.0
x_train = x_train.reshape(-1, 28 * 28)
x_test = x_test.reshape(-1, 28 * 28)

# 2. Définition de l’Autoencodeur amélioré
"""
La dimension de l’espace latent est définie à 2 pour la visualisation.
Définition de l’entrée du réseau de taille 784.
"""
encoding_dim = 2  # Réduction à 2 dimensions
input_img = Input(shape=(28 * 28,))

# Encodeur amélioré
"""
Plusieurs couches Dense avec ReLU pour apprendre des représentations compressées.
Dernière couche linéaire de 2 neurones pour l’espace latent.
"""
encoded = Dense(256, activation='relu')(input_img)
encoded = Dense(128, activation='relu')(encoded)
encoded = Dense(64, activation='relu')(encoded)
encoded = Dense(encoding_dim, activation='linear')(encoded)

# Décodeur amélioré
"""
Plusieurs couches Dense pour reconstruire les images.
La dernière couche utilise sigmoïde pour produire des valeurs entre 0 et 1.
"""
decoded = Dense(64, activation='relu')(encoded)
decoded = Dense(128, activation='relu')(decoded)
decoded = Dense(256, activation='relu')(decoded)
decoded = Dense(28 * 28, activation='sigmoid')(decoded)

# Compilation et entraînement de l'autoencodeur
"""
Création et compilation du modèle avec Adam et MSE (erreur quadratique moyenne).
"""
autoencoder = Model(input_img, decoded)
autoencoder.compile(optimizer='adam', loss='mse')
"""
Entraînement sur 100 époques avec un batch_size de 256.
Objectif : réduire l'erreur entre l’entrée et la sortie.
"""
autoencoder.fit(x_train, x_train, epochs=100, batch_size=256, shuffle=True, validation_data=(x_test, x_test))

# 3. Extraction de l’espace latent
"""
Création du modèle encodeur pour extraire les représentations compressées des images.
"""
encoder = Model(input_img, encoded)
encoded_imgs = encoder.predict(x_test)

# 4. Affichage du plongement 2D avec t-SNE
"""
t-SNE réduit les dimensions et visualise les clusters formés.
"""
tsne = TSNE(n_components=2, perplexity=30, random_state=42)
embedded_points = tsne.fit_transform(encoded_imgs)

#Affichage de la répartition des chiffres colorés par classe.
plt.figure(figsize=(8, 6))
plt.scatter(embedded_points[:, 0], embedded_points[:, 1], c=y_test, cmap='tab10', alpha=0.5)
plt.colorbar()
plt.title("Plongement des données MNIST en 2D")
plt.show()

# 5. Génération de nouvelles données avec meilleure dispersion
"""
Création de 100 nouveaux points dans l’espace latent en échantillonnant une distribution normale.
Ces points seront utilisés pour générer de nouvelles images.
"""
num_samples = 100
new_points = np.random.normal(0, 1, (num_samples, 2))  # Plus de diversité dans la génération

# 6. Création du décodeur pour générer les chiffres
"""
On reconstruit le décodeur à partir du modèle entraîné.
Les couches de décodage sont extraites directement du modèle existant.
"""
decoder_input = Input(shape=(encoding_dim,))
decoded_layer = autoencoder.layers[-4](decoder_input)
decoded_layer = autoencoder.layers[-3](decoded_layer)
decoded_layer = autoencoder.layers[-2](decoded_layer)
decoded_layer = autoencoder.layers[-1](decoded_layer)
decoder = Model(decoder_input, decoded_layer)

# 7. Génération et affichage des nouvelles images
"""
Les nouveaux points latents sont passés dans le décodeur pour générer des images.
"""
new_images = decoder.predict(new_points)
"""
Affichage des 100 nouvelles images générées.
"""
fig, axes = plt.subplots(10, 10, figsize=(15, 15))
for i, ax in enumerate(axes.flat):
    ax.imshow(new_images[i].reshape(28, 28), cmap='gray')
    ax.axis('off')
plt.suptitle("Images générées dans chaque cluster", fontsize=14)
plt.show()


"""
Bonjour Monsieur,

Nous souhaitons effectuer une analyse détaillée des résultats obtenus ainsi qu’un compte rendu général. 

Un rapport détaillé a été rédigé et est disponible dans un fichier PDF séparé.

Par ailleurs, chaque ligne de code est soigneusement commentée pour une meilleure compréhension.

Bien cordialement.
"""
