# %% [markdown]
# # Phase 7 - Donnees et baseline (Wine Quality, multiclassification)
#
# Choix acte : la qualite du vin (3 a 8) est traitee ici en classification
# multiclass (3 classes agregees : low / medium / high), pas en regression ni
# en classification ordinale.
#   - Regression : perdrait la notion de classes metier (low/medium/high),
#     et il faudrait arrondir la sortie continue pour interpreter un score.
#   - Ordinale : plus rigoureuse (respecte l'ordre 3 < 4 < ... < 8) mais rare
#     en Keras de base, hors programme ici (cf. section 7 du cours).
# Le choix multiclass est le plus simple a mettre en oeuvre avec
# softmax + sparse_categorical_crossentropy, au prix de perdre l'information
# d'ordre entre les classes (low et high sont traites comme aussi "loin"
# l'un de l'autre que low et medium).

# %%
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# %% [markdown]
# ## Chargement direct depuis UCI

# %%
wine_url = "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv"
df_wine = pd.read_csv(wine_url, sep=';')

print("Distribution des qualites brutes :")
print(df_wine['quality'].value_counts().sort_index())

# %% [markdown]
# ## Agregation en 3 classes (low / medium / high)

# %%
def map_quality(q):
    if q <= 4:
        return 0  # low
    elif q <= 6:
        return 1  # medium
    else:
        return 2  # high


df_wine['quality_3class'] = df_wine['quality'].apply(map_quality)

print("\nDistribution agregee (3 classes) :")
print(df_wine['quality_3class'].value_counts().sort_index())

X_wine = df_wine.drop(['quality', 'quality_3class'], axis=1).values
y_wine = df_wine['quality_3class'].values

# %% [markdown]
# ## Split stratifie + normalisation (fit sur train uniquement)

# %%
X_wine_train, X_wine_test, y_wine_train, y_wine_test = train_test_split(
    X_wine, y_wine, test_size=0.2, random_state=42, stratify=y_wine
)
# sans stratify, le desequilibre peut produire un train set sans aucun exemple "low"

scaler_wine = StandardScaler()
X_wine_train_norm = scaler_wine.fit_transform(X_wine_train)
X_wine_test_norm = scaler_wine.transform(X_wine_test)

# %% [markdown]
# ## PMC multiclass : Dense(64) -> Dense(32) -> Dense(3, softmax)

# %%
model_wine = keras.Sequential([
    layers.Dense(64, activation='relu', input_shape=(11,)),
    layers.Dense(32, activation='relu'),
    layers.Dense(3, activation='softmax'),
])
model_wine.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy'],
)
model_wine.summary()

# %% [markdown]
# ## Entrainement

# %%
history_wine = model_wine.fit(
    X_wine_train_norm, y_wine_train,
    epochs=100, validation_split=0.2, verbose=1,
)
print(f"val_accuracy finale : {history_wine.history['val_accuracy'][-1]:.4f}")

# %% [markdown]
# ## Vérification : matrice de confusion (le modele predit-il autre chose que "medium" ?)

# %%
from sklearn.metrics import confusion_matrix, classification_report

y_pred = np.argmax(model_wine.predict(X_wine_test_norm, verbose=0), axis=1)
print("Matrice de confusion (lignes=vrai, colonnes=predit) :")
print(confusion_matrix(y_wine_test, y_pred))
print()
print(classification_report(y_wine_test, y_pred, target_names=['low', 'medium', 'high'], zero_division=0))

naive_baseline = df_wine['quality_3class'].value_counts(normalize=True).max()
print(f"Classificateur naif (toujours 'medium') : {naive_baseline:.4f} d'accuracy, "
      f"0 vin low/high jamais detecte.")

# %% [markdown]
# ## Cas limite : sans agregation, sur les 6 qualites brutes (3 a 8)

# %%
X_wine_raw = df_wine.drop(['quality', 'quality_3class'], axis=1).values
y_wine_raw = df_wine['quality'].values - df_wine['quality'].min()  # remap vers 0..5

X_raw_train, X_raw_test, y_raw_train, y_raw_test = train_test_split(
    X_wine_raw, y_wine_raw, test_size=0.2, random_state=42, stratify=y_wine_raw
)
scaler_raw = StandardScaler()
X_raw_train_norm = scaler_raw.fit_transform(X_raw_train)
X_raw_test_norm = scaler_raw.transform(X_raw_test)

n_classes_raw = len(np.unique(y_wine_raw))
model_raw = keras.Sequential([
    layers.Dense(64, activation='relu', input_shape=(11,)),
    layers.Dense(32, activation='relu'),
    layers.Dense(n_classes_raw, activation='softmax'),
])
model_raw.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
history_raw = model_raw.fit(
    X_raw_train_norm, y_raw_train,
    epochs=100, validation_split=0.2, verbose=0,
)

print("--- 3 classes agregees vs 6 qualites brutes ---")
print(f"val_accuracy (3 classes) : {history_wine.history['val_accuracy'][-1]:.4f}")
print(f"val_accuracy (6 classes) : {history_raw.history['val_accuracy'][-1]:.4f}")
print("(la classe majoritaire brute (qualite 5-6) ecrase davantage les autres")
print(" quand on ne regroupe pas les qualites voisines)")

# %% [markdown]
# ## Adversarial : categorical_crossentropy sur des labels entiers non one-hot

# %%
model_bad_loss = keras.Sequential([
    layers.Dense(64, activation='relu', input_shape=(11,)),
    layers.Dense(32, activation='relu'),
    layers.Dense(3, activation='softmax'),
])
model_bad_loss.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

print("--- categorical_crossentropy sans to_categorical() ---")
try:
    model_bad_loss.fit(X_wine_train_norm, y_wine_train, epochs=1, verbose=0)
    print("Pas d'erreur (inattendu)")
except Exception as e:
    print(f"{type(e).__name__}: {str(e)[:200]}")
print("(sparse_categorical_crossentropy est le bon choix ici : les labels sont")
print(" des entiers 0/1/2, pas des vecteurs one-hot)")
