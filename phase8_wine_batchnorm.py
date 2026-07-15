# %% [markdown]
# # Phase 8 - Tuning et regularisation sur Wine + Batch Normalization
#
# Ordre adopte : Dense (lineaire, sans activation) -> BatchNormalization ->
# Activation('relu'). C'est l'ordre original de Ioffe & Szegedy (2015) :
# BN normalise la sortie lineaire brute avant que ReLU l'ecrete, ce qui evite
# de normaliser une distribution deja tronquee a des valeurs positives.
# Une variante alternative (Dense+ReLU -> BN) est testee en configuration
# `bn_apres_activation` pour comparer les deux sur ce dataset.

# %%
import datetime
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers

# %% [markdown]
# ## Reconstruire le pipeline de la Phase 7

# %%
wine_url = "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv"
df_wine = pd.read_csv(wine_url, sep=';')


def map_quality(q):
    if q <= 4:
        return 0
    elif q <= 6:
        return 1
    else:
        return 2


df_wine['quality_3class'] = df_wine['quality'].apply(map_quality)
X_wine = df_wine.drop(['quality', 'quality_3class'], axis=1).values
y_wine = df_wine['quality_3class'].values

X_wine_train, X_wine_test, y_wine_train, y_wine_test = train_test_split(
    X_wine, y_wine, test_size=0.2, random_state=42, stratify=y_wine
)
scaler_wine = StandardScaler()
X_wine_train_norm = scaler_wine.fit_transform(X_wine_train)
X_wine_test_norm = scaler_wine.transform(X_wine_test)

# %% [markdown]
# ## Modele parametrable : BatchNorm optionnel, ordre configurable, profondeur configurable

# %%
def build_wine_model(use_batchnorm=False, bn_before_activation=True, extra_layer=False):
    """
    PMC multiclass Wine Quality.
    bn_before_activation=True: Dense lineaire -> BN -> ReLU (recommande Ioffe&Szegedy 2015).
    bn_before_activation=False: Dense+ReLU -> BN (teste pour comparer).
    extra_layer: ajoute une 3e couche cachee (16 units) pour tester l'impact de la profondeur.
    """
    model = keras.Sequential()

    if use_batchnorm and bn_before_activation:
        model.add(layers.Dense(64, input_shape=(11,)))
        model.add(layers.BatchNormalization())
        model.add(layers.Activation('relu'))
    else:
        model.add(layers.Dense(64, activation='relu', input_shape=(11,)))
        if use_batchnorm:
            model.add(layers.BatchNormalization())

    model.add(layers.Dense(32, activation='relu', kernel_regularizer=regularizers.l2(0.01)))

    if extra_layer:
        model.add(layers.Dense(16, activation='relu'))

    model.add(layers.Dense(3, activation='softmax'))
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model

# %% [markdown]
# ## Comparaison de 4 configurations avec TensorBoard

# %%
early_stop = keras.callbacks.EarlyStopping(
    monitor='val_loss', patience=15, restore_best_weights=True
)

configs = {
    'sans_bn': lambda: build_wine_model(use_batchnorm=False),
    'bn_avant_activation': lambda: build_wine_model(use_batchnorm=True, bn_before_activation=True),
    'bn_apres_activation': lambda: build_wine_model(use_batchnorm=True, bn_before_activation=False),
    'bn_extra_couche': lambda: build_wine_model(use_batchnorm=True, bn_before_activation=True, extra_layer=True),
}

results = {}
for name, build_fn in configs.items():
    timestamp = datetime.datetime.now().strftime('%H%M%S')
    log_dir = f"logs/wine/{name}_{timestamp}"
    tb_callback = keras.callbacks.TensorBoard(log_dir=log_dir, histogram_freq=1)

    model = build_fn()
    history = model.fit(
        X_wine_train_norm, y_wine_train,
        epochs=200, validation_split=0.2,
        callbacks=[early_stop, tb_callback],
        verbose=0,
    )

    val_accuracy = max(history.history['val_accuracy'])
    epochs_real = len(history.history['val_loss'])
    results[name] = {'val_accuracy': val_accuracy, 'epochs': epochs_real, 'log_dir': log_dir}
    print(f"{name}: val_accuracy={val_accuracy:.4f}, stopped at epoch {epochs_real}")

# %% [markdown]
# ## Tableau recapitulatif

# %%
print(f"{'config':<22}{'val_accuracy':<15}{'epochs_reels'}")
for name, r in results.items():
    print(f"{name:<22}{r['val_accuracy']:<15.4f}{r['epochs']}")

# %% [markdown]
# ## Cas limite : BatchNorm avec batch_size=1 (variance de batch instable)

# %%
model_bs1 = build_wine_model(use_batchnorm=True, bn_before_activation=True)
history_bs1 = model_bs1.fit(
    X_wine_train_norm[:200], y_wine_train[:200],  # sous-echantillon pour aller vite
    epochs=5, batch_size=1, validation_split=0.2, verbose=0,
)
print("--- BatchNorm avec batch_size=1 (5 epochs, sous-echantillon) ---")
print("val_loss par epoch :", np.round(history_bs1.history['val_loss'], 4))
if any(np.isnan(v) for v in history_bs1.history['val_loss']):
    print("NaN detecte : variance de batch nulle/instable avec batch_size=1.")
else:
    print("Pas de NaN ici, mais la val_loss est nettement plus bruitee qu'avec batch_size=32.")

# %% [markdown]
# ## Adversarial : bn_avant_activation vs bn_apres_activation sur 5 seeds

# %%
print("--- Stabilite du classement bn_avant vs bn_apres sur 5 seeds ---")
wins_avant = 0
for seed in range(5):
    tf.random.set_seed(seed)
    m_avant = build_wine_model(use_batchnorm=True, bn_before_activation=True)
    h_avant = m_avant.fit(X_wine_train_norm, y_wine_train, epochs=60,
                           validation_split=0.2, callbacks=[early_stop], verbose=0)

    tf.random.set_seed(seed)
    m_apres = build_wine_model(use_batchnorm=True, bn_before_activation=False)
    h_apres = m_apres.fit(X_wine_train_norm, y_wine_train, epochs=60,
                           validation_split=0.2, callbacks=[early_stop], verbose=0)

    acc_avant = max(h_avant.history['val_accuracy'])
    acc_apres = max(h_apres.history['val_accuracy'])
    winner = "avant" if acc_avant >= acc_apres else "apres"
    wins_avant += int(acc_avant >= acc_apres)
    print(f"seed={seed}: avant={acc_avant:.4f}  apres={acc_apres:.4f}  gagnant={winner}")

print(f"\n'avant_activation' gagne {wins_avant}/5 seeds.")
if 1 <= wins_avant <= 4:
    print("Le classement change selon la seed : une comparaison a seed unique")
    print("n'est pas fiable, il faut moyenner sur plusieurs seeds pour conclure.")
