import pandas as pd
import gensim
from gensim.models import Word2Vec
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, Embedding
from tensorflow.keras.preprocessing.sequence import pad_sequences
import numpy as np

# Load the dataset
tweets_path = 'C:\\Users\\thuyt\\Documents\\laptop\\EFREI\\Efrei 2024_2025 M2\\machine learning\\TPml\\tweets.csv'
df = pd.read_csv(tweets_path)

###-analyse détaillée cette parti
"""
Le code utilise la bibliothèque gensim pour entraîner un modèle Word2Vec sur les tweets
1.Transformation des mots en vecteurs continus : Le modèle Word2Vec transforme les mots en vecteurs dans un espace vectoriel.
2.Utilisation de gensim : La bibliothèque gensim est utilisée pour entraîner le modèle.
"""
###
# Preprocess the tweets - Cette ligne applique une fonction de prétraitement de gensim pour transformer les tweets en listes de mots.
tweets = df['content'].apply(gensim.utils.simple_preprocess)

# Train a Word2Vec model
"""
Ici, nous entraînons un modèle Word2Vec sur les tweets pour obtenir des vecteurs de mots.
Le modèle est ensuite sauvegardé.
"""
word2vec_model = Word2Vec(sentences=tweets, vector_size=100, window=5, min_count=1, workers=4)
word2vec_model.save("word2vec.model")


###-analyse détaillée cette parti
"""
Le code convertit les séquences de mots en vecteurs en 
calculant la moyenne des vecteurs des mots dans chaque séquence:

Conversion des séquences en vecteurs : Les tweets sont convertis en 
vecteurs en prenant la moyenne des vecteurs des mots.
"""
###
# Convert tweets to vectors
"""
Cette fonction convertit chaque tweet en un vecteur en prenant la moyenne des vecteurs 
des mots présents dans le tweet.
"""
def tweet_to_vector(tweet, model):
    vector = [model.wv[word] for word in tweet if word in model.wv]
    return np.mean(vector, axis=0) if vector else np.zeros(model.vector_size)

tweet_vectors = tweets.apply(lambda x: tweet_to_vector(x, word2vec_model))



###-analyse détaillée cette parti
"""
Le code construit un modèle supervisé basé sur un réseau de neurones et l'entraîne sur les données :
Construction d'un modèle supervisé : Un réseau de neurones est construit et entraîné.
Test et évaluation du modèle : Le modèle est testé et évalué, et les résultats sont imprimés.
"""
###
# Manually add sentiment labels (example logic, adjust as needed)
"""
Cette ligne ajoute des labels de sentiment basés sur la présence du mot 'good' dans le contenu du tweet.
"""
df['sentiment'] = [1 if 'good' in content else 0 for content in df['content']]  # Adjust this logic based on your actual sentiment criteria

# Prepare data for the neural network
"""
Les vecteurs de tweets et les labels de sentiment sont transformés 
en arrays numpy et divisés en ensembles d'entraînement et de test.
"""
X = np.array(tweet_vectors.tolist())
y = LabelEncoder().fit_transform(df['sentiment'])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Build the neural network model
"""
Un modèle de réseau de neurones est construit avec des couches denses et entraîné sur les données.
"""
model = Sequential()
model.add(Dense(128, input_dim=X_train.shape[1], activation='relu'))
model.add(Dense(64, activation='relu'))
model.add(Dense(1, activation='sigmoid'))

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# Train the model
model.fit(X_train, y_train, epochs=10, batch_size=32, validation_data=(X_test, y_test))

# Evaluate the model
"""
Le modèle est évalué sur l'ensemble de test et les résultats sont imprimés.
"""

loss, accuracy = model.evaluate(X_test, y_test)
print(f'Loss: {loss}, Accuracy: {accuracy}')


"""
Bonjour Monsieur,

Nous souhaitons effectuer une analyse détaillée des résultats obtenus ainsi qu’un compte rendu général. 

Un rapport détaillé a été rédigé et est disponible dans un fichier PDF séparé.

Par ailleurs, chaque ligne de code est soigneusement commentée pour une meilleure compréhension.

Bien cordialement.
"""