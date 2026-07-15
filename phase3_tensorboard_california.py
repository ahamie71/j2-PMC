# %% [markdown]
# # Phase 3 - Diagnostic TensorBoard sur California Housing
#
# Hypothese a verifier une fois les runs lances : sur les courbes train_loss /
# val_loss, trois cas de figure possibles.
#   (a) les deux descendent ensemble -> sain.
#   (b) train descend, val stagne ou remonte -> overfitting.
#   (c) val passe SOUS train -> suspect, presque toujours un probleme en amont
#       (scaler appris sur tout le dataset, val trop facile, fuite de donnees).
# A verifier dans TensorBoard une fois les deux runs termines (voir note en bas
# de fichier).

# %%
import datetime
import numpy as np
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# %% [markdown]
# ## Reconstruire le pipeline de la Phase 1 (load -> split -> scale)

# %%
housing = fetch_california_housing()
X, y = housing.data, housing.target

X_train_full, X_test, y_train_full, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
X_train, X_val, y_train, y_val = train_test_split(
    X_train_full, y_train_full, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train_norm = scaler.fit_transform(X_train)
X_val_norm = scaler.transform(X_val)
X_test_norm = scaler.transform(X_test)

# %% [markdown]
# ## Modele de regression (identique a la Phase 2)

# %%
def build_regression_model(input_dim):
    model = keras.Sequential([
        layers.Dense(64, activation='relu', input_shape=(input_dim,)),
        layers.Dense(32, activation='relu'),
        layers.Dense(1),  # pas d'activation : regression = valeur continue
    ])
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    return model

# %% [markdown]
# ## Fonction d'entrainement avec callback TensorBoard horodate

# %%
def train_with_tensorboard(X_train, y_train, X_val, y_val, run_name, epochs=100):
    """Entraine un modele de regression avec un callback TensorBoard horodate."""
    timestamp = datetime.datetime.now().strftime("%H%M%S")
    log_dir = f"logs/fit/{run_name}_{timestamp}"

    tb_callback = keras.callbacks.TensorBoard(
        log_dir=log_dir,
        histogram_freq=1,  # loguer les distributions des poids a chaque epoch
    )

    model = build_regression_model(input_dim=8)
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs, batch_size=32,
        callbacks=[tb_callback],
        verbose=0,
    )

    print(f"Run '{run_name}' termine. Logs dans {log_dir}")
    return model, history

# %% [markdown]
# ## Deux runs cote a cote : normalise vs brut

# %%
# Run 1 : donnees normalisees (bon comportement attendu)
model_norm, history_norm = train_with_tensorboard(
    X_train_norm, y_train, X_val_norm, y_val,
    run_name="california_norm",
)

# Run 2 : donnees brutes (comportement degrade a observer)
model_raw, history_raw = train_with_tensorboard(
    X_train, y_train, X_val, y_val,
    run_name="california_raw",
)

print()
print("--- Comparaison rapide (sans TensorBoard) ---")
print("val_loss finale (norm) :", round(history_norm.history['val_loss'][-1], 4))
print("val_loss finale (raw)  :", round(history_raw.history['val_loss'][-1], 4))
print("val_loss max (raw), pour voir si ca explose :",
      round(max(history_raw.history['val_loss']), 4))

# %% [markdown]
# ## Lancer TensorBoard
#
# Dans un terminal, a la racine du projet :
# ```
# tensorboard --logdir=logs/fit
# ```
# puis ouvrir http://localhost:6006 . Dans l'onglet **Scalars**, cocher les
# deux runs `california_norm_*` et `california_raw_*` : la val_loss du run
# brut doit plafonner tres haut ou etre instable, celle du run normalise doit
# descendre proprement. Meme architecture, meme optimizer, meme duree : seule
# la normalisation change.
#
# Cas limite a tester : lancer `tensorboard --logdir=logs/fit_vide` (dossier
# inexistant). TensorBoard demarre sans erreur bloquante mais affiche "No
# dashboards are active" -- ca ne veut pas dire que les logs sont perdus,
# juste que le chemin est incorrect. Toujours verifier le chemin avant de
# conclure que l'entrainement a rate.
#
# Adversarial a tester : lancer deux instances de TensorBoard en meme temps
# sur le port 6006 (`tensorboard --logdir=logs/fit` dans deux terminaux).
# La seconde instance refuse de demarrer (port deja occupe). Reflexe :
# `pkill -f tensorboard` pour liberer le port avant de relancer.
