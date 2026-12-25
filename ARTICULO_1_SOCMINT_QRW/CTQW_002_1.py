
# ==========================================================
# EXPERIMENTO CTQW-002_1
#
# Analisis de sensibilidad al intervalo temporal
# de una caminata cuantica de tiempo continuo.
#
# Investigacion doctoral: CTQW y SOCMINT
#
# Objetivo:
# Evaluar como cambian las probabilidades medias
# al modificar la ventana temporal T.
# ==========================================================

from pathlib import Path

import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt

from scipy.linalg import eigh
from scipy.integrate import trapezoid


# ==========================================================
# 1. CONFIGURACION DE DIRECTORIOS
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent

RESULTADOS = BASE_DIR / "05_RESULTADOS"
FIGURAS = BASE_DIR / "06_FIGURAS"

RESULTADOS.mkdir(parents=True, exist_ok=True)
FIGURAS.mkdir(parents=True, exist_ok=True)


# ==========================================================
# 2. CONSTRUIR EL GRAFO ORIGINAL
# ==========================================================

G = nx.Graph()

nodos = ["A", "B", "C", "D"]

G.add_nodes_from(nodos)

G.add_edges_from([
    ("A", "B"),
    ("A", "C"),
    ("B", "C"),
    ("C", "D")
])

A = nx.to_numpy_array(
    G,
    nodelist=nodos,
    dtype=float
)


# ==========================================================
# 3. DEFINIR EL HAMILTONIANO
# ==========================================================

H = A.copy()

assert np.allclose(
    H,
    H.conj().T,
    atol=1e-10
)


# ==========================================================
# 4. DEFINIR EL ESTADO INICIAL
# ==========================================================

psi0 = np.array(
    [1, 0, 0, 0],
    dtype=complex
)


# ==========================================================
# 5. DEFINIR LAS VENTANAS TEMPORALES
# ==========================================================

ventanas = [10, 20, 50, 100]

dt = 0.1

T_max = max(ventanas)

tiempos = np.linspace(
    0,
    T_max,
    int(round(T_max / dt)) + 1
)


# ==========================================================
# 6. DESCOMPOSICION ESPECTRAL
# ==========================================================

# Como H es hermitico, podemos diagonalizarlo:
#
# H = V diag(lambda) V^dagger
#
# La evolucion se calcula como:
#
# psi(t) = V exp(-i lambda t) V^dagger psi0

autovalores, autovectores = eigh(H)

coeficientes_iniciales = (
    autovectores.conj().T @ psi0
)


# ==========================================================
# 7. CALCULAR PROBABILIDADES TEMPORALES
# ==========================================================

fases = np.exp(
    -1j * np.outer(tiempos, autovalores)
)

estados = (
    (fases * coeficientes_iniciales)
    @ autovectores.T
)

probabilidades = np.abs(estados)**2


# ==========================================================
# 8. VERIFICAR NORMALIZACION
# ==========================================================

errores = np.abs(
    probabilidades.sum(axis=1) - 1.0
)

max_error = errores.max()

assert max_error < 1e-10

print("\n=== VERIFICACION MATEMATICA ===")

print(
    "Error maximo de normalizacion:",
    f"{max_error:.3e}"
)


# ==========================================================
# 9. CALCULAR PROMEDIOS PARA CADA VENTANA
# ==========================================================

resultados = []

for T in ventanas:

    mascara = tiempos <= T + 1e-10

    tiempos_T = tiempos[mascara]

    probabilidades_T = probabilidades[mascara]

    medias = trapezoid(
        probabilidades_T,
        x=tiempos_T,
        axis=0
    ) / T

    fila = {"T": T}

    for nodo, media in zip(nodos, medias):
        fila[nodo] = media

    resultados.append(fila)


df_resultados = pd.DataFrame(resultados)

print("\n=== PROBABILIDADES MEDIAS ===")

print(
    df_resultados.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)


# ==========================================================
# 10. COMPROBAR CONSISTENCIA CON CTQW-002
# ==========================================================

referencia_T20 = np.array([
    0.354241,
    0.344229,
    0.163191,
    0.138340
])

medias_T20 = (
    df_resultados
    .loc[df_resultados["T"] == 20, nodos]
    .iloc[0]
    .to_numpy(dtype=float)
)

assert np.allclose(
    medias_T20,
    referencia_T20,
    atol=1e-5
)

print("\nConsistencia con CTQW-002: CORRECTA")


# ==========================================================
# 11. ANALISIS DE SENSIBILIDAD
# ==========================================================

# Diferencia absoluta entre ventanas consecutivas.

sensibilidad = []

for indice in range(1, len(df_resultados)):

    anterior = (
        df_resultados.loc[indice - 1, nodos]
        .to_numpy(dtype=float)
    )

    actual = (
        df_resultados.loc[indice, nodos]
        .to_numpy(dtype=float)
    )

    diferencias = np.abs(actual - anterior)

    fila = {
        "T_anterior": ventanas[indice - 1],
        "T_actual": ventanas[indice],
        "diferencia_maxima": diferencias.max(),
        "diferencia_media": diferencias.mean()
    }

    sensibilidad.append(fila)


df_sensibilidad = pd.DataFrame(sensibilidad)

print("\n=== SENSIBILIDAD TEMPORAL ===")

print(
    df_sensibilidad.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)


# ==========================================================
# 12. GUARDAR RESULTADOS
# ==========================================================

df_resultados.to_csv(
    RESULTADOS / "CTQW_002_1_probabilidades_medias.csv",
    index=False,
    float_format="%.12f"
)

df_sensibilidad.to_csv(
    RESULTADOS / "CTQW_002_1_sensibilidad.csv",
    index=False,
    float_format="%.12f"
)


# ==========================================================
# 13. GRAFICA DE PROBABILIDADES MEDIAS
# ==========================================================

plt.figure(figsize=(9, 6))

for nodo in nodos:

    plt.plot(
        df_resultados["T"],
        df_resultados[nodo],
        marker="o",
        label=f"Nodo {nodo}"
    )

plt.xlabel("Ventana temporal T")
plt.ylabel("Probabilidad media temporal")

plt.title(
    "CTQW-002_1: sensibilidad a la ventana temporal"
)

plt.xticks(ventanas)

plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()

plt.savefig(
    FIGURAS / "CTQW_002_1_probabilidades_medias.png",
    dpi=200
)

plt.close()


# ==========================================================
# 14. GRAFICA DE SENSIBILIDAD
# ==========================================================

plt.figure(figsize=(8, 5))

etiquetas = [
    f"{int(a)}-{int(b)}"
    for a, b in zip(
        df_sensibilidad["T_anterior"],
        df_sensibilidad["T_actual"]
    )
]

plt.bar(
    etiquetas,
    df_sensibilidad["diferencia_maxima"]
)

plt.xlabel("Comparacion de ventanas temporales")
plt.ylabel("Diferencia absoluta maxima")

plt.title(
    "CTQW-002_1: variacion entre ventanas"
)

plt.tight_layout()

plt.savefig(
    FIGURAS / "CTQW_002_1_sensibilidad.png",
    dpi=200
)

plt.close()


# ==========================================================
# 15. FINALIZACION
# ==========================================================

print("\n=== EXPERIMENTO FINALIZADO ===")

print("Ventanas analizadas:", ventanas)
print("Paso temporal:", dt)

print("Resultados guardados en:", RESULTADOS)
print("Figuras guardadas en:", FIGURAS)

print("\nCTQW-002_1 ejecutado correctamente.")