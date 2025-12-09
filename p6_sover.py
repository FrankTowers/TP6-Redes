# pp.py
# - Tomar height/weight (como en dogs.py -> usa akc.csv)
# - Visualizar scatter
# - Ajustar modelos polinómicos (OLS) para varios grados y medir MSE en test (80/20)
# - Repetir con Ridge  variando lambda, ver cómo cambia el error

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# sklearn lo uso porque esta facil
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_squared_error, r2_score

# --- paths y config (mantengo nombres coherentes con dogs.py) ---
DATA_CSV = "akc.csv"          # mismo dataset que usa dogs.py
OUT_DIR  = "figs"            
os.makedirs(OUT_DIR, exist_ok=True)

# grados polinómicos a probar en OLS (no me voy a grados altísimos para no sobrecargar)
GRADOS_OLS = [1, 2, 3, 5, 7]

# lambdas para ridge (escala log típica; si es mucho, se puede bajar la cantidad)
LAMBDAS = np.logspace(-6, 3, 18)

RANDOM_STATE = 7
TEST_SIZE = 0.2

def cargar_height_weight(path_csv):
    """
    Mantengo la misma idea que en dogs.py: leer akc.csv y quedarme con height/weight.
    No uso seaborn ni prints largos acá, para que quede conciso.
    """
    df = pd.read_csv(path_csv)
    if not {"height", "weight"}.issubset(df.columns):
        raise ValueError("El CSV no tiene columnas 'height' y 'weight'.")
    df = df[["height", "weight"]].dropna().copy()
    return df

def plot_scatter(df):
    """
    Un scatter básico para ver la relación 
    """
    plt.figure(figsize=(6.5, 4.5))
    plt.scatter(df["height"], df["weight"], s=12, alpha=0.7)
    plt.xlabel("height (cm)")
    plt.ylabel("weight (kg)")
    plt.title("Scatter: height vs weight")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "01_scatter_hw.png"), dpi=200)
    plt.close()

def ols_varios_grados(df, grados=GRADOS_OLS):
    """
    Ajusto OLS con polinomios de varios grados y
    Mido MSE en train/test para cada grado y guardo:
      - una figura con las curvas ajustadas sobre el scatter,
      - una curva de validación (grado vs MSE train/test),
      - un CSV con la tabla de métrica
    Nota: escalo height antes de elevar potencias, por estabilidad numérica.
    """
    X = df[["height"]].values
    y = df["weight"].values

    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    Xtr, Xte, ytr, yte = train_test_split(
        Xs, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    # Para graficar curvas suaves
    xx = np.linspace(Xs.min(), Xs.max(), 200).reshape(-1, 1)
    xx_real = scaler.inverse_transform(xx)


    plt.figure(figsize=(6.8, 4.8))
    plt.scatter(scaler.inverse_transform(Xs), y, s=10, alpha=0.5, label="datos")

    mse_tr_list, mse_te_list, r2_te_list = [], [], []

    for d in grados:
        poly = PolynomialFeatures(degree=d, include_bias=True)
        Xtr_p = poly.fit_transform(Xtr)
        Xte_p = poly.transform(Xte)

        lr = LinearRegression()
        lr.fit(Xtr_p, ytr)

        ytr_hat = lr.predict(Xtr_p)
        yte_hat = lr.predict(Xte_p)

        mse_tr = mean_squared_error(ytr, ytr_hat)
        mse_te = mean_squared_error(yte, yte_hat)
        r2_te  = r2_score(yte, yte_hat)

        mse_tr_list.append(mse_tr)
        mse_te_list.append(mse_te)
        r2_te_list.append(r2_te)

       #Que es rojo y hace mal a los dientes? 
       #...
       #Un ladrillo.
       #*Aplausos* 
        xx_p = poly.transform(xx)
        yy = lr.predict(xx_p)
        plt.plot(xx_real, yy, lw=1.4, label=f"grado {d}")

    plt.xlabel("height (cm)")
    plt.ylabel("weight (kg)")
    plt.title("Ajustes OLS para varios grados")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "02_ols_ajustes.png"), dpi=200)
    plt.close()


    plt.figure(figsize=(6.5, 4.4))
    plt.plot(grados, mse_tr_list, marker="o", label="MSE train")
    plt.plot(grados, mse_te_list, marker="o", label="MSE test")
    plt.xlabel("grado polinómico")
    plt.ylabel("MSE")
    plt.title("Curva de validación (OLS)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "03_ols_curva_validacion.png"), dpi=200)
    plt.close()


    plt.figure(figsize=(6.2, 4.2))
    plt.plot(grados, r2_te_list, marker="o")
    plt.xlabel("grado polinómico")
    plt.ylabel("R² (test)")
    plt.title("R² en test (OLS)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "04_ols_r2_test.png"), dpi=200)
    plt.close()

    tabla = pd.DataFrame({
        "grado": grados,
        "mse_train": mse_tr_list,
        "mse_test": mse_te_list,
        "r2_test": r2_te_list
    })
    tabla.to_csv(os.path.join(OUT_DIR, "ols_resumen.csv"), index=False)
    return tabla

def ridge_barrido_lambda(df, grado=7, lambdas=LAMBDAS):
    """
    Mantengo el grado fijo (tomo el más alto que usé en OLS) y barro lambda (L2).
    La idea es mostrar el coso: a lambda bajo puede sobreajustar; a lambda alto se suaviza.
    Guardo:
      - MSE train/test vs lambda,
      - R² vs lambda,
      - coeficientes vs lambda .
    """
    X = df[["height"]].values
    y = df["weight"].values

    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    Xtr, Xte, ytr, yte = train_test_split(
        Xs, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    poly = PolynomialFeatures(degree=grado, include_bias=True)
    Xtr_p = poly.fit_transform(Xtr)
    Xte_p = poly.transform(Xte)

    mse_tr_list, mse_te_list, r2_te_list = [], [], []
    coefs = []

    for lam in lambdas:
        # fit_intercept=False porque include_bias=True ya mete el término constante
        rid = Ridge(alpha=lam, fit_intercept=False)
        rid.fit(Xtr_p, ytr)

        ytr_hat = rid.predict(Xtr_p)
        yte_hat = rid.predict(Xte_p)

        mse_tr_list.append(mean_squared_error(ytr, ytr_hat))
        mse_te_list.append(mean_squared_error(yte, yte_hat))
        r2_te_list.append(r2_score(yte, yte_hat))
        coefs.append(rid.coef_)


    plt.figure(figsize=(6.5, 4.4))
    plt.semilogx(lambdas, mse_tr_list, marker="o", label="MSE train")
    plt.semilogx(lambdas, mse_te_list, marker="o", label="MSE test")
    plt.xlabel("lambda (escala log)")
    plt.ylabel("MSE")
    plt.title(f"Ridge (grado={grado})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "05_ridge_mse_vs_lambda.png"), dpi=200)
    plt.close()


    plt.figure(figsize=(6.2, 4.2))
    plt.semilogx(lambdas, r2_te_list, marker="o")
    plt.xlabel("lambda (log)")
    plt.ylabel("R² (test)")
    plt.title(f"Ridge R² (grado={grado})")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "06_ridge_r2_vs_lambda.png"), dpi=200)
    plt.close()

    coefs = np.vstack(coefs)  # shape: [len(lambdas), n_features]
    plt.figure(figsize=(6.8, 4.6))
    for j in range(coefs.shape[1]):
        plt.semilogx(lambdas, coefs[:, j], lw=1)
    plt.xlabel("lambda (log)")
    plt.ylabel("coeficientes")
    plt.title(f"Coeficientes vs lambda (Ridge, grado={grado})")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "07_ridge_coefs_vs_lambda.png"), dpi=200)
    plt.close()

    tabla = pd.DataFrame({
        "lambda": lambdas,
        "mse_train": mse_tr_list,
        "mse_test": mse_te_list,
        "r2_test": r2_te_list
    })
    tabla.to_csv(os.path.join(OUT_DIR, "ridge_resumen.csv"), index=False)
    return tabla

def main():
    if not os.path.exists(DATA_CSV):
        print(f"[ERROR] No encuentro {DATA_CSV}. Dejalo al lado de este script (mismo nombre que en dogs.py).")
        return

    df = cargar_height_weight(DATA_CSV)


    plot_scatter(df)

    # OLS para varios grados + curvas y tabla de métricas
    tabla_ols = ols_varios_grados(df, grados=GRADOS_OLS)
    print("\n[Resumen OLS]")
    print(tabla_ols.to_string(index=False))

    # Ridge con grado alto (uso el mayor de OLS para no mezclar demasiadas cosas)
    grado_ridge = max(GRADOS_OLS)
    tabla_ridge = ridge_barrido_lambda(df, grado=grado_ridge, lambdas=LAMBDAS)
    print("\n[Resumen Ridge]")
    print(tabla_ridge.head().to_string(index=False))

    print(f"\nListo. Figuras y CSVs quedaron en: {OUT_DIR}/")

if __name__ == "__main__":
    main()
