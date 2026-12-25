
# ==========================================================
# EXPERIMENTO CTQW-003
#
# Construccion de matrices de probabilidades medias
# de transicion cuantica entre todos los pares de nodos.
#
# Investigacion doctoral: CTQW y SOCMINT
#
# Objetivos:
# 1. Calcular transiciones entre todos los nodos.
# 2. Construir matrices medias temporales.
# 3. Verificar propiedades matematicas.
# 4. Analizar sensibilidad temporal.
# 5. Preparar una matriz de afinidad estructural.
# ==========================================================

from pathlib import Path

import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt

from scipy.linalg import eigh
from scipy.integrate import cumulative_trapezoid


# ==========================================================
# 1. CONFIGURACION GENERAL
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent

RESULTADOS = BASE_DIR / "05_RESULTADOS"
FIGURAS = BASE_DIR / "06_FIGURAS"

RESULTADOS.mkdir(parents=True, exist_ok=True)
FIGURAS.mkdir(parents=True, exist_ok=True)

nodos = ["A", "B", "C", "D"]

ventanas = [20, 50, 100]

T_max = max(ventanas)

dt = 0.1

tolerancia = 1e-10


# ==========================================================
# 2. CONSTRUIR EL GRAFO
# ==========================================================

G = nx.Graph()

G.add_nodes_from(nodos)

G.add_edges_from([
    ("A", "B"),
    ("A", "C"),
    ("B", "C"),
    ("C", "D")
])

print("\n=== CONFIGURACION DEL GRAFO ===")

print("Nodos:", list(G.nodes()))
print("Aristas:", list(G.edges()))


# ==========================================================
# 3. MATRIZ DE ADYACENCIA
# ==========================================================

A = nx.to_numpy_array(
    G,
    nodelist=nodos,
    dtype=float
)

print("\n=== MATRIZ DE ADYACENCIA ===")
print(A)


# ==========================================================
# 4. HAMILTONIANO
# ==========================================================

H = A.copy()

assert np.allclose(
    H,
    H.conj().T,
    atol=tolerancia
)

print("\nHamiltoniano hermitico: CORRECTO")


# ==========================================================
# 5. DESCOMPOSICION ESPECTRAL
# ==========================================================

# H = V diag(lambda) V^dagger

autovalores, autovectores = eigh(H)

print("\n=== AUTOVALORES DEL HAMILTONIANO ===")

print(autovalores)


# ==========================================================
# 6. DEFINIR LA MALLA TEMPORAL
# ==========================================================

numero_instantes = int(
    round(T_max / dt)
) + 1

tiempos = np.linspace(
    0.0,
    T_max,
    numero_instantes
)

print("\n=== CONFIGURACION TEMPORAL ===")

print("Ventanas:", ventanas)
print("Paso temporal:", dt)
print("Instantes:", len(tiempos))


# ==========================================================
# 7. CALCULAR OPERADORES DE EVOLUCION
# ==========================================================

# U(t) = V exp(-i lambda t) V^dagger
#
# Se calculan simultaneamente todos los operadores
# de evolucion para la malla temporal.

fases = np.exp(
    -1j * np.outer(
        tiempos,
        autovalores
    )
)

U_t = np.einsum(
    "jk,tk,lk->tjl",
    autovectores,
    fases,
    autovectores.conj()
)

# U_t[t, destino, origen]


# ==========================================================
# 8. VERIFICAR UNITARIEDAD
# ==========================================================

identidad = np.eye(len(nodos))

errores_unitariedad = []

for U in U_t:

    error = np.linalg.norm(
        U.conj().T @ U - identidad,
        ord="fro"
    )

    errores_unitariedad.append(error)

max_error_unitariedad = max(
    errores_unitariedad
)

assert max_error_unitariedad < tolerancia

print("\n=== VERIFICACION DE UNITARIEDAD ===")

print(
    "Error maximo:",
    f"{max_error_unitariedad:.3e}"
)


# ==========================================================
# 9. PROBABILIDADES DE TRANSICION
# ==========================================================

# P(t, origen, destino)
#
# Se transpone el orden de los dos ultimos ejes
# para que las filas sean origen y las columnas destino.

P_t = np.abs(U_t)**2

P_t = np.transpose(
    P_t,
    (0, 2, 1)
)


# ==========================================================
# 10. VERIFICAR NORMALIZACION
# ==========================================================

sumas_filas = P_t.sum(axis=2)

max_error_normalizacion = np.max(
    np.abs(sumas_filas - 1.0)
)

assert max_error_normalizacion < tolerancia

print("\n=== VERIFICACION DE NORMALIZACION ===")

print(
    "Error maximo:",
    f"{max_error_normalizacion:.3e}"
)


# ==========================================================
# 11. INTEGRACION TEMPORAL
# ==========================================================

# Integramos las probabilidades desde t=0.
#
# La integral acumulada permite obtener las medias
# de distintas ventanas sin repetir el calculo.

integrales = cumulative_trapezoid(
    P_t,
    x=tiempos,
    axis=0,
    initial=0
)

matrices_medias = {}


# ==========================================================
# 12. CONSTRUIR MATRICES PARA CADA T
# ==========================================================

for T in ventanas:

    indice = np.argmin(
        np.abs(tiempos - T)
    )

    assert np.isclose(
        tiempos[indice],
        T
    )

    S = integrales[indice] / T

    matrices_medias[T] = S

    print(f"\n=== MATRIZ MEDIA T={T} ===")

    print(
        np.array2string(
            S,
            precision=6,
            suppress_small=True
        )
    )

    # Guardar matriz
    df = pd.DataFrame(
        S,
        index=nodos,
        columns=nodos
    )

    df.index.name = "origen"

    df.to_csv(
        RESULTADOS /
        f"CTQW_003_matriz_T{T}.csv",
        float_format="%.12f"
    )


# ==========================================================
# 13. VERIFICACIONES DE LAS MATRICES
# ==========================================================

print("\n=== PROPIEDADES DE LAS MATRICES ===")

for T, S in matrices_medias.items():

    error_filas = np.max(
        np.abs(S.sum(axis=1) - 1.0)
    )

    error_columnas = np.max(
        np.abs(S.sum(axis=0) - 1.0)
    )

    error_simetria = np.max(
        np.abs(S - S.T)
    )

    minimo = S.min()

    maximo = S.max()

    assert error_filas < tolerancia
    assert error_columnas < tolerancia
    assert error_simetria < tolerancia

    assert minimo >= -tolerancia
    assert maximo <= 1 + tolerancia

    print(f"\nT = {T}")

    print(
        "Error filas:",
        f"{error_filas:.3e}"
    )

    print(
        "Error columnas:",
        f"{error_columnas:.3e}"
    )

    print(
        "Error simetria:",
        f"{error_simetria:.3e}"
    )

    print(
        "Valores minimo/maximo:",
        minimo,
        maximo
    )


# ==========================================================
# 14. COMPARACION CON CTQW-002_1
# ==========================================================

# La fila A de la matriz media para T=100
# debe reproducir las probabilidades medias
# obtenidas al iniciar el caminante en A.

referencia_A_T100 = np.array([
    0.349101,
    0.353321,
    0.162037,
    0.135540
])

fila_A_T100 = matrices_medias[100][0, :]

assert np.allclose(
    fila_A_T100,
    referencia_A_T100,
    atol=1e-5
)

print("\n=== CONSISTENCIA CON CTQW-002_1 ===")

print("Fila A, T=100:", fila_A_T100)

print("Consistencia: CORRECTA")


# ==========================================================
# 15. SENSIBILIDAD TEMPORAL
# ==========================================================

resultados_sensibilidad = []

for T1, T2 in zip(
    ventanas[:-1],
    ventanas[1:]
):

    diferencia = np.abs(
        matrices_medias[T2] -
        matrices_medias[T1]
    )

    resultados_sensibilidad.append({
        "T_anterior": T1,
        "T_actual": T2,
        "diferencia_maxima": diferencia.max(),
        "diferencia_media": diferencia.mean(),
        "norma_frobenius": np.linalg.norm(
            diferencia,
            ord="fro"
        )
    })

df_sensibilidad = pd.DataFrame(
    resultados_sensibilidad
)

print("\n=== SENSIBILIDAD DE MATRICES ===")

print(
    df_sensibilidad.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

df_sensibilidad.to_csv(
    RESULTADOS /
    "CTQW_003_sensibilidad_matrices.csv",
    index=False,
    float_format="%.12f"
)


# ==========================================================
# 16. MATRIZ DE AFINIDAD SIN DIAGONAL
# ==========================================================

# La diagonal representa probabilidades de retorno.
#
# Para estudiar relaciones entre nodos distintos,
# creamos una copia con diagonal igual a cero.
#
# IMPORTANTE:
# Esta transformacion no esta validada todavia
# como metodo de deteccion de comunidades.

S_100 = matrices_medias[100]

afinidad = S_100.copy()

np.fill_diagonal(
    afinidad,
    0.0
)

df_afinidad = pd.DataFrame(
    afinidad,
    index=nodos,
    columns=nodos
)

df_afinidad.index.name = "origen"

df_afinidad.to_csv(
    RESULTADOS /
    "CTQW_003_afinidad_T100.csv",
    float_format="%.12f"
)

print("\n=== AFINIDAD SIN DIAGONAL ===")

print(
    np.array2string(
        afinidad,
        precision=6
    )
)


# ==========================================================
# 17. REPRESENTAR MATRIZ MEDIA T=100
# ==========================================================

fig, ax = plt.subplots(figsize=(7, 6))

imagen = ax.imshow(
    S_100,
    cmap="viridis",
    vmin=0,
    vmax=1
)

ax.set_xticks(range(len(nodos)))
ax.set_yticks(range(len(nodos)))

ax.set_xticklabels(nodos)
ax.set_yticklabels(nodos)

ax.set_xlabel("Nodo de destino")
ax.set_ylabel("Nodo de origen")

ax.set_title(
    "CTQW-003: probabilidades medias T=100"
)

for i in range(len(nodos)):
    for j in range(len(nodos)):

        ax.text(
            j,
            i,
            f"{S_100[i, j]:.3f}",
            ha="center",
            va="center",
            color="white"
        )

fig.colorbar(
    imagen,
    ax=ax,
    label="Probabilidad media"
)

plt.tight_layout()

plt.savefig(
    FIGURAS /
    "CTQW_003_matriz_T100.png",
    dpi=200
)

plt.close()


# ==========================================================
# 18. REPRESENTAR MATRIZ DE AFINIDAD
# ==========================================================

fig, ax = plt.subplots(figsize=(7, 6))

imagen = ax.imshow(
    afinidad,
    cmap="viridis"
)

ax.set_xticks(range(len(nodos)))
ax.set_yticks(range(len(nodos)))

ax.set_xticklabels(nodos)
ax.set_yticklabels(nodos)

ax.set_xlabel("Nodo de destino")
ax.set_ylabel("Nodo de origen")

ax.set_title(
    "CTQW-003: afinidad sin diagonal"
)

for i in range(len(nodos)):
    for j in range(len(nodos)):

        ax.text(
            j,
            i,
            f"{afinidad[i, j]:.3f}",
            ha="center",
            va="center",
            color="white"
        )

fig.colorbar(
    imagen,
    ax=ax,
    label="Afinidad"
)

plt.tight_layout()

plt.savefig(
    FIGURAS /
    "CTQW_003_afinidad_T100.png",
    dpi=200
)

plt.close()


# ==========================================================
# 19. FINALIZACION
# ==========================================================

print("\n=== EXPERIMENTO FINALIZADO ===")

print("Matrices calculadas:", ventanas)

print(
    "Resultados:",
    RESULTADOS
)

print(
    "Figuras:",
    FIGURAS
)

print("\nCTQW-003 ejecutado correctamente.")