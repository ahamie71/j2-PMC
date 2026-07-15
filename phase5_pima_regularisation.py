# %% [markdown]
# # Phase 5 - Regularisation et tuning sur Pima
#
# Objectif chiffre : ameliorer le recall de la classe 1 (diabetique) d'au
# moins quelques points par rapport au baseline de la Phase 4, sans faire
# s'effondrer l'accuracy globale. Le baseline overfittait deja un peu
# (train_accuracy proche de 0.90 vs val_accuracy ~0.77) : L2 + Early Stopping
# devrait resserrer cet ecart.
#
# Ordre des leviers essayes, du plus simple au plus agressif :
#   1. L2 seul (lambda=0.01) : force les poids a rester petits.
#   2. L2 + Dropout(0.3) : ajoute du bruit structurel pendant l'entrainement.
# Dans les deux cas, Early Stopping (patience=15, restore_best_weights=True)
# est actif pour ne jamais recuperer les poids d'un epoch qui a deja
# recommence a overfitter.

# %%
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# %% [markdown]
# ## Reconstruire le pipeline de la Phase 4

# %%
pima_url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
cols = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
        'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome']
df = pd.read_csv(pima_url, names=cols)

X = df.drop('Outcome', axis=1).values
y = df['Outcome'].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
scaler = StandardScaler()
X_train_norm = scaler.fit_transform(X_train)
X_test_norm = scaler.transform(X_test)

# %% [markdown]
# ## Modele parametrable : L2 optionnel, Dropout optionnel

# %%
def build_pima_regularized(l2_lambda=0.01, use_dropout=False):
    """
    Modele Pima avec regularisation L2 optionnelle et Dropout optionnel.
    Si use_dropout=True, insere un Dropout(0.3) apres chaque couche cachee.
    """
    model = keras.Sequential()
    model.add(layers.Dense(64, activation='relu', input_shape=(8,),
                            kernel_regularizer=regularizers.l2(l2_lambda)))
    if use_dropout:
        model.add(layers.Dropout(0.3))
    model.add(layers.Dense(32, activation='relu',
                            kernel_regularizer=regularizers.l2(l2_lambda)))
    if use_dropout:
        model.add(layers.Dropout(0.3))
    model.add(layers.Dense(1, activation='sigmoid'))
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model


early_stopping = keras.callbacks.EarlyStopping(
    monitor='val_loss', patience=15, restore_best_weights=True
)

# %% [markdown]
# ## Configuration 1 : baseline non regularise

# %%
model_baseline = build_pima_regularized(l2_lambda=0.0, use_dropout=False)
history_baseline = model_baseline.fit(
    X_train_norm, y_train, epochs=300, validation_split=0.2,
    callbacks=[early_stopping], verbose=0,
)
print(f"Baseline    : arret epoch {len(history_baseline.history['val_loss'])}, "
      f"val_accuracy max = {max(history_baseline.history['val_accuracy']):.4f}")

# %% [markdown]
# ## Configuration 2 : L2 seul

# %%
model_l2 = build_pima_regularized(l2_lambda=0.01, use_dropout=False)
history_l2 = model_l2.fit(
    X_train_norm, y_train, epochs=300, validation_split=0.2,
    callbacks=[early_stopping], verbose=0,
)
print(f"L2 seul     : arret epoch {len(history_l2.history['val_loss'])}, "
      f"val_accuracy max = {max(history_l2.history['val_accuracy']):.4f}")

# %% [markdown]
# ## Configuration 3 : L2 + Dropout

# %%
model_l2_drop = build_pima_regularized(l2_lambda=0.01, use_dropout=True)
history_l2_drop = model_l2_drop.fit(
    X_train_norm, y_train, epochs=300, validation_split=0.2,
    callbacks=[early_stopping], verbose=0,
)
print(f"L2 + Dropout: arret epoch {len(history_l2_drop.history['val_loss'])}, "
      f"val_accuracy max = {max(history_l2_drop.history['val_accuracy']):.4f}")

# %% [markdown]
# ## Comparaison des trois courbes

# %%
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, (name, history) in zip(
    axes,
    [("Baseline", history_baseline), ("L2 seul", history_l2), ("L2 + Dropout", history_l2_drop)],
):
    ax.plot(history.history['loss'], label='train_loss')
    ax.plot(history.history['val_loss'], label='val_loss')
    ax.axvline(len(history.history['val_loss']) - 1, color='gray', linestyle='--', linewidth=1)
    ax.set_title(name)
    ax.legend()
plt.tight_layout()
plt.savefig('phase5_pima_3configs.png')
print("Figure sauvegardee : phase5_pima_3configs.png")

# %% [markdown]
# ## Edge case : patience=1 (arret au premier plateau, underfitting par arret premature)

# %%
early_stopping_p1 = keras.callbacks.EarlyStopping(
    monitor='val_loss', patience=1, restore_best_weights=True
)
model_p1 = build_pima_regularized(l2_lambda=0.01, use_dropout=False)
history_p1 = model_p1.fit(
    X_train_norm, y_train, epochs=300, validation_split=0.2,
    callbacks=[early_stopping_p1], verbose=0,
)
print("--- patience=1 vs patience=15 (meme config L2 seul) ---")
print(f"patience=1  : arret epoch {len(history_p1.history['val_loss'])}, "
      f"val_accuracy max = {max(history_p1.history['val_accuracy']):.4f}")
print(f"patience=15 : arret epoch {len(history_l2.history['val_loss'])}, "
      f"val_accuracy max = {max(history_l2.history['val_accuracy']):.4f}")

# %% [markdown]
# ## Adversarial : lambda L2 ecrasant (10.0), underfitting par exces de regularisation

# %%
model_over = build_pima_regularized(l2_lambda=10.0, use_dropout=False)
history_over = model_over.fit(
    X_train_norm, y_train, epochs=300, validation_split=0.2,
    callbacks=[early_stopping], verbose=0,
)
mean_weights = np.abs(model_over.layers[0].get_weights()[0]).mean()
print("--- l2_lambda=10.0 (ecrase la loss tache) ---")
print(f"val_accuracy max : {max(history_over.history['val_accuracy']):.4f} "
      f"(proche du naif {df['Outcome'].value_counts(normalize=True).max():.4f} attendu)")
print(f"Moyenne |poids| couche 1 : {mean_weights:.6f} (tres proche de 0 : le reseau n'a rien appris)")
