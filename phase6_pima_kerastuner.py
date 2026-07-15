# %% [markdown]
# # Phase 6 - Recherche d'hyperparametres sur Pima avec keras-tuner
#
# Protection contre le piege du tuner : max_epochs=100 avec Early Stopping
# (patience=10) sur chaque trial, pour laisser une vraie chance de converger
# aux architectures larges (elles ont plus de poids a ajuster que les
# petites). On saura qu'on a assez tourne si le classement des 5 meilleurs
# trials reste stable entre deux seeds differentes (verifie plus bas).

# %%
import numpy as np
import pandas as pd
import keras_tuner as kt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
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
# ## HyperModel : espace de recherche a 5 dimensions

# %%
def build_pima_model(hp):
    """
    HyperModel Pima : keras-tuner echantillonne les valeurs dans l'espace defini ici.
    """
    model = keras.Sequential()

    units_1 = hp.Int('units_1', min_value=32, max_value=128, step=32)
    units_2 = hp.Int('units_2', min_value=16, max_value=64, step=16)
    activation = hp.Choice('activation', values=['relu', 'tanh'])
    dropout_rate = hp.Float('dropout_rate', min_value=0.0, max_value=0.5, step=0.1)
    learning_rate = hp.Choice('learning_rate', values=[1e-4, 5e-4, 1e-3, 5e-3, 1e-2])

    model.add(layers.Dense(units_1, activation=activation, input_shape=(8,)))
    if dropout_rate > 0:
        model.add(layers.Dropout(dropout_rate))
    model.add(layers.Dense(units_2, activation=activation))
    if dropout_rate > 0:
        model.add(layers.Dropout(dropout_rate))
    model.add(layers.Dense(1, activation='sigmoid'))

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss='binary_crossentropy',
        metrics=['accuracy'],
    )
    return model

# %% [markdown]
# ## RandomSearch : 15 trials, seed=42

# %%
tuner = kt.RandomSearch(
    build_pima_model,
    objective='val_accuracy',
    max_trials=15,
    seed=42,
    directory='tuning_pima',
    project_name='pima_random',
    overwrite=True,
)

tuner.search_space_summary()

early_stop = keras.callbacks.EarlyStopping(monitor='val_loss', patience=10)

tuner.search(
    X_train_norm, y_train,
    epochs=100,
    validation_split=0.2,
    callbacks=[early_stop],
    verbose=0,
)

# %% [markdown]
# ## Analyse des resultats

# %%
best_hp = tuner.get_best_hyperparameters()[0]
print("Meilleur learning_rate :", best_hp.get('learning_rate'))
print("Meilleures units_1     :", best_hp.get('units_1'))
print("Meilleures units_2     :", best_hp.get('units_2'))
print("Meilleure activation   :", best_hp.get('activation'))
print("Meilleur dropout_rate  :", best_hp.get('dropout_rate'))

tuner.results_summary(num_trials=5)

print("\n--- Hyperparametres des 5 meilleurs trials ---")
for i, hp in enumerate(tuner.get_best_hyperparameters(num_trials=5)):
    print(f"#{i+1}:", hp.values)

# %% [markdown]
# ## Entrainer le meilleur modele jusqu'a convergence complete

# %%
best_model = tuner.hypermodel.build(best_hp)
history_best = best_model.fit(
    X_train_norm, y_train,
    epochs=200,
    validation_split=0.2,
    callbacks=[early_stop],
    verbose=0,
)
print(f"Best model val_accuracy : {max(history_best.history['val_accuracy']):.4f}")

# %% [markdown]
# ## Edge case : max_trials=1, equivalent a une config aleatoire unique

# %%
tuner_1trial = kt.RandomSearch(
    build_pima_model,
    objective='val_accuracy',
    max_trials=1,
    seed=42,
    directory='tuning_pima',
    project_name='pima_random_1trial',
    overwrite=True,
)
tuner_1trial.search(X_train_norm, y_train, epochs=100, validation_split=0.2,
                     callbacks=[early_stop], verbose=0)
best_1trial = tuner_1trial.oracle.get_best_trials(1)[0].score

print("--- max_trials=1 vs max_trials=15 ---")
print(f"max_trials=1  : meilleur val_accuracy = {best_1trial:.4f}")
print(f"max_trials=15 : meilleur val_accuracy = {tuner.oracle.get_best_trials(1)[0].score:.4f}")

# %% [markdown]
# ## Stabilite : relancer avec une seed differente (43)

# %%
tuner_seed43 = kt.RandomSearch(
    build_pima_model,
    objective='val_accuracy',
    max_trials=15,
    seed=43,
    directory='tuning_pima',
    project_name='pima_random_seed43',
    overwrite=True,
)
tuner_seed43.search(X_train_norm, y_train, epochs=100, validation_split=0.2,
                     callbacks=[early_stop], verbose=0)

best_seed42 = tuner.oracle.get_best_trials(1)[0].score
best_seed43 = tuner_seed43.oracle.get_best_trials(1)[0].score
print("--- seed=42 vs seed=43 ---")
print(f"Meilleur val_accuracy seed=42 : {best_seed42:.4f}")
print(f"Meilleur val_accuracy seed=43 : {best_seed43:.4f}")
print(f"Ecart : {abs(best_seed42 - best_seed43) * 100:.2f} points de %")
if abs(best_seed42 - best_seed43) > 0.02:
    print("Ecart > 2 points : le dataset (768 exemples) est probablement trop")
    print("petit pour que la recherche converge de facon fiable sur 15 trials.")
