# Pipeline California Housing: load -> split -> scale -> verify
#
# Decision (a) vs (b): on choisit (b) split puis scaler.fit(X_train) UNIQUEMENT.
# fitter le scaler sur X entier (option a) fait fuiter les stats du test/val dans
# le preprocessing (data leakage) : le modele "verrait" indirectement la distribution
# de donnees qu'il n'est pas cense connaitre avant l'evaluation. Le signe qui trahit
# l'erreur : avec (a), X_test_norm.mean(axis=0) tombe pres de 0 comme le train ;
# avec (b), il s'en ecarte legerement puisque le scaler ignore tout du test.

import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Charger le dataset
housing = fetch_california_housing()
X, y = housing.data, housing.target

# Split train/test puis train/val (val_size=0.2 du train restant)
X_train_full, X_test, y_train_full, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
X_train, X_val, y_train, y_val = train_test_split(
    X_train_full, y_train_full, test_size=0.2, random_state=42
)

# StandardScaler fitte sur X_train UNIQUEMENT (bonne pratique, cf. decision ci-dessus)
scaler = StandardScaler()
X_train_norm = scaler.fit_transform(X_train)
X_val_norm = scaler.transform(X_val)
X_test_norm = scaler.transform(X_test)

print(f"X_train shape : {X_train_norm.shape}")
print(f"X_val shape   : {X_val_norm.shape}")
print(f"X_test shape  : {X_test_norm.shape}")
print()
print("X_train_norm mean (par feature) :", np.round(X_train_norm.mean(axis=0), 4))
print("X_train_norm std  (par feature) :", np.round(X_train_norm.std(axis=0), 4))
print()
print(f"feature_names ({len(housing.feature_names)}) :", housing.feature_names)
assert len(housing.feature_names) == 8, "Attendu 8 features"


# --- Edge case : data leakage si le scaler est fitte sur X entier avant le split ---
def compare_leakage():
    # Version (a) : fit sur X entier (mauvaise pratique)
    scaler_leaky = StandardScaler().fit(X)
    Xf_train, Xf_test, _, _ = train_test_split(X, y, test_size=0.2, random_state=42)
    X_test_leaky_norm = scaler_leaky.transform(Xf_test)

    print("\n--- Comparaison data leakage ---")
    print("X_test_norm.mean(axis=0) [fit sur train seul, correct]     :",
          np.round(X_test_norm.mean(axis=0), 4))
    print("X_test_norm.mean(axis=0) [fit sur X entier, data leakage]  :",
          np.round(X_test_leaky_norm.mean(axis=0), 4))


# --- Adversarial : valeurs aberrantes transformees par le scaler du train ---
def check_extreme_values():
    X_extreme = np.array([[99999, -99999, 0, 0, 0, 0, 37.0, -120.0]])
    X_extreme_norm = scaler.transform(X_extreme)
    print("\n--- Adversarial : outlier extreme ---")
    print("MedInc normalise pour X_extreme :", round(X_extreme_norm[0, 0], 2))
    print("(valeur tres loin de [-3, 3] : un modele entraine sur des donnees")
    print(" normales n'a jamais vu une valeur pareille, il extrapolera au hasard)")


if __name__ == "__main__":
    compare_leakage()
    check_extreme_values()
