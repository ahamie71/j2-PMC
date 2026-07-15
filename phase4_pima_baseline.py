# %% [markdown]
# # Phase 4 - Donnees et baseline (Pima Diabetes, classification binaire)
#
# Avant de celebrer l'accuracy : Pima est desequilibre (~65% non-diabetiques,
# ~35% diabetiques). Un modele qui predirait toujours la classe majoritaire
# afficherait ~65% d'accuracy sans rien apprendre. On calcule cette baseline
# naive avant meme de lancer un entrainement, pour avoir un point de
# comparaison honnete une fois le vrai modele entraine.

# %%
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# %% [markdown]
# ## Chargement Pima (URL directe, pas de compte Kaggle requis)

# %%
pima_url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
cols = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
        'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome']
df = pd.read_csv(pima_url, names=cols)

# %% [markdown]
# ## Distribution des classes et zeros suspects

# %%
print("Distribution classes :")
print(df['Outcome'].value_counts())
print((df['Outcome'].value_counts(normalize=True) * 100).round(1))

print()
print("Colonnes avec des zeros suspects :")
zero_cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
print((df[zero_cols] == 0).sum())
# Glucose=0, BMI=0, Insulin=0, SkinThickness=0 sont physiologiquement impossibles :
# ce sont des NaN deguises en zeros, encodage courant dans les datasets medicaux
# anciens. On les laisse pour ce baseline, mais c'est un point de fragilite reel
# (repris en edge case plus bas).

baseline_naive = df['Outcome'].value_counts(normalize=True).max()
print(f"\nAccuracy d'un modele qui predit toujours la classe majoritaire : {baseline_naive:.4f}")

# %% [markdown]
# ## Split train/test, normalisation (scaler fitte sur X_train UNIQUEMENT)

# %%
X = df.drop('Outcome', axis=1).values
y = df['Outcome'].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train_norm = scaler.fit_transform(X_train)  # fit sur train UNIQUEMENT
X_test_norm = scaler.transform(X_test)        # pas de fit() ici : evite le data leakage

# %% [markdown]
# ## Modele Sequential binaire

# %%
model = keras.Sequential([
    layers.Dense(64, activation='relu', input_shape=(8,)),
    layers.Dense(32, activation='relu'),
    layers.Dense(1, activation='sigmoid'),
])
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model.summary()

# %% [markdown]
# ## Entrainement (100 epochs, validation_split=0.2)

# %%
history = model.fit(
    X_train_norm, y_train,
    epochs=100, batch_size=32,
    validation_split=0.2,
    verbose=1,
)

# %% [markdown]
# ## Verification : val_accuracy et biais vers la classe majoritaire

# %%
val_accuracy_max = max(history.history['val_accuracy'])
print(f"val_accuracy max : {val_accuracy_max:.4f}")

pred_mean = model.predict(X_test_norm, verbose=0).mean()
print(f"model.predict(X_test).mean() : {pred_mean:.4f} (proche de 0.35 attendu, pas 0.05)")

if pred_mean < 0.15:
    print("Le modele semble preferer la classe majoritaire : voir l'adversarial ci-dessous.")

# %% [markdown]
# ## Edge case : remplacer les zeros suspects par la mediane, ca change quoi ?

# %%
df_imputed = df.copy()
for col in zero_cols:
    median = df_imputed[col][df_imputed[col] != 0].median()
    df_imputed[col] = df_imputed[col].replace(0, median)

X_imp = df_imputed.drop('Outcome', axis=1).values
y_imp = df_imputed['Outcome'].values

X_train_imp, X_test_imp, y_train_imp, y_test_imp = train_test_split(
    X_imp, y_imp, test_size=0.2, random_state=42
)
scaler_imp = StandardScaler()
X_train_imp_norm = scaler_imp.fit_transform(X_train_imp)

model_imputed = keras.Sequential([
    layers.Dense(64, activation='relu', input_shape=(8,)),
    layers.Dense(32, activation='relu'),
    layers.Dense(1, activation='sigmoid'),
])
model_imputed.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
history_imputed = model_imputed.fit(
    X_train_imp_norm, y_train_imp,
    epochs=100, batch_size=32,
    validation_split=0.2,
    verbose=0,
)

val_accuracy_imputed = max(history_imputed.history['val_accuracy'])
print("--- Zeros bruts vs zeros imputes (mediane) ---")
print(f"val_accuracy max (zeros bruts)   : {val_accuracy_max:.4f}")
print(f"val_accuracy max (zeros imputes) : {val_accuracy_imputed:.4f}")
print(f"Ecart : {val_accuracy_imputed - val_accuracy_max:+.4f}")

# %% [markdown]
# ## Adversarial : rattraper un modele qui ignore la classe minoritaire

# %%
model_weighted = keras.Sequential([
    layers.Dense(64, activation='relu', input_shape=(8,)),
    layers.Dense(32, activation='relu'),
    layers.Dense(1, activation='sigmoid'),
])
model_weighted.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
history_weighted = model_weighted.fit(
    X_train_norm, y_train,
    epochs=100, batch_size=32,
    validation_split=0.2,
    class_weight={0: 1.0, 1: 1.9},  # penalise davantage les erreurs sur la classe minoritaire
    verbose=0,
)

print("--- Sans class_weight vs avec class_weight={0: 1.0, 1: 1.9} ---")
print(f"val_accuracy max (sans class_weight) : {val_accuracy_max:.4f}")
print(f"val_accuracy max (avec class_weight) : {max(history_weighted.history['val_accuracy']):.4f}")
print(f"predict().mean() (avec class_weight) : "
      f"{model_weighted.predict(X_test_norm, verbose=0).mean():.4f}")
print("(class_weight force le modele a mieux repartir ses erreurs entre les deux")
print(" classes, au prix parfois d'une accuracy globale legerement plus basse)")
