# %% [markdown]
# # Phase 2 - Baseline PMC regression California Housing
#
# Pourquoi pas de `sigmoid` sur la couche de sortie ? sigmoid ecrase la sortie
# dans [0, 1]. Notre cible (prix median, en centaines de milliers de dollars)
# va jusqu'a ~5 sur ce dataset. Avec sigmoid, le modele ne pourrait JAMAIS
# predire une valeur superieure a 1, quel que soit l'entrainement : la loss
# resterait bloquee tres haut, le training tournerait sans jamais approcher
# les vraies valeurs. D'ou une sortie sans activation (lineaire) en regression.

# %%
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
# ## Construire le PMC de regression

# %%
def build_regression_model(input_dim):
    model = keras.Sequential([
        layers.Dense(64, activation='relu', input_shape=(input_dim,)),
        layers.Dense(32, activation='relu'),
        layers.Dense(1),  # pas d'activation : regression = valeur continue
    ])
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    return model


model = build_regression_model(input_dim=8)
model.summary()

# %% [markdown]
# ## Entrainement (100 epochs, validation sur le val set de la Phase 1)

# %%
history = model.fit(
    X_train_norm, y_train,
    epochs=100, batch_size=32,
    validation_data=(X_val_norm, y_val),
    verbose=1,
)

# %% [markdown]
# ## Evaluation sur le test set (une seule fois)

# %%
test_loss, test_mae = model.evaluate(X_test_norm, y_test, verbose=0)
print(f"MAE test : {test_mae:.4f} (en centaines de milliers de $)")

# %% [markdown]
# ## Edge case : SGD pur (batch_size=1) vs Batch GD (batch_size=len(train))

# %%
model_sgd = build_regression_model(input_dim=8)
history_sgd = model_sgd.fit(
    X_train_norm, y_train,
    epochs=10, batch_size=1,
    validation_data=(X_val_norm, y_val),
    verbose=0,
)

model_batch = build_regression_model(input_dim=8)
history_batch = model_batch.fit(
    X_train_norm, y_train,
    epochs=10, batch_size=len(X_train_norm),
    validation_data=(X_val_norm, y_val),
    verbose=0,
)

print("--- SGD pur (batch_size=1) vs Batch GD (batch_size=len(train)) ---")
print("SGD   val_loss dernieres 5 epochs :", np.round(history_sgd.history['val_loss'][-5:], 4))
print("Batch val_loss dernieres 5 epochs :", np.round(history_batch.history['val_loss'][-5:], 4))
print("(SGD pur est bruite epoch a epoch mais progresse vite ; Batch GD est lisse")
print(" mais fait un seul pas de gradient par epoch, donc converge plus lentement)")

# %% [markdown]
# ## Adversarial : entrainement sans normalisation

# %%
model_raw = build_regression_model(input_dim=8)
history_raw = model_raw.fit(
    X_train, y_train,
    epochs=10, batch_size=32,
    validation_data=(X_val, y_val),
    verbose=0,
)

print("--- Sans normalisation ---")
print("val_loss (MSE) sur 10 epochs :", np.round(history_raw.history['val_loss'], 2))
print("val_loss (MSE) normalise, memes epochs :", np.round(history.history['val_loss'][:10], 2))
print("(Latitude/Longitude ~ -124 a 42 vs AveRooms ~ 2 a 10 : gradients desequilibres,")
print(" la loss brute reste nettement plus haute que la version normalisee)")
