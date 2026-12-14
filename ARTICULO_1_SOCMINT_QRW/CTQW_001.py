
# ==========================================================
# EXPERIMENTO CTQW-001
#
# Primera caminata cuantica de tiempo continuo
#
# Objetivo:
# Simular una CTQW sobre un grafo de cuatro nodos
# y verificar sus propiedades matematicas.
# ==========================================================

from pathlib import Path

import numpy as np
import networkx as nx
import matplotlib.pyplot as plt

from scipy.linalg import expm


# ==========================================================
# 1. PREPARAR CARPETAS
# ==========================================================

# Localizar la carpeta principal del proyecto
BASE_DIR = Path(__file__).resolve().parent.parent

RESULTADOS = BASE_DIR / "05_RESULTADOS"
FIGURAS = BASE_DIR / "06_FIGURAS"

RESULTADOS.mkdir(exist_ok=True)
FIGURAS.mkdir(exist_ok=True)


# ==========================================================
# 2. CREAR EL GRAFO
# ==========================================================

G = nx.Graph()

# Crear los nodos
G.add_nodes_from(["A", "B", "C", "D"])

# Crear las conexiones
G.add_edges_from([
    ("A", "B"),
    ("A", "C"),
    ("B", "C"),
    ("C", "D")
])

nodos = ["A", "B", "C", "D"]

print("\n=== GRAFO ===")

print("Nodos:", list(G.nodes()))
print("Aristas:", list(G.edges()))


# ==========================================================
# 3. CONSTRUIR LA MATRIZ DE ADYACENCIA
# ==========================================================

A = nx.to_numpy_array(
    G,
    nodelist=nodos
)

print("\n=== MATRIZ DE ADYACENCIA ===")

print(A)


# ==========================================================
# 4. DEFINIR EL HAMILTONIANO
# ==========================================================

# Primera formulacion:
# Hamiltoniano igual a la matriz de adyacencia

H = A.copy()

print("\n=== HAMILTONIANO ===")

print(H)


# ==========================================================
# 5. DEFINIR EL ESTADO INICIAL
# ==========================================================

# El caminante comienza en el nodo A

psi0 = np.array([
    1,
    0,
    0,
    0
], dtype=complex)

print("\n=== ESTADO INICIAL ===")

print(psi0)


# ==========================================================
# 6. DEFINIR EL TIEMPO DE EVOLUCION
# ==========================================================

t = 2.0

print("\nTiempo de evolucion:", t)


# ==========================================================
# 7. CALCULAR LA EVOLUCION CUANTICA
# ==========================================================

# U(t) = exp(-i * H * t)

U = expm(-1j * H * t)

# Aplicar el operador al estado inicial
psi_t = U @ psi0

print("\n=== ESTADO EVOLUCIONADO ===")

print(psi_t)


# ==========================================================
# 8. CALCULAR LAS PROBABILIDADES
# ==========================================================

probabilidades = np.abs(psi_t)**2

print("\n=== PROBABILIDADES ===")

for nodo, probabilidad in zip(nodos, probabilidades):

    print(
        f"Nodo {nodo}: "
        f"{probabilidad:.6f} "
        f"({probabilidad * 100:.2f}%)"
    )


# ==========================================================
# 9. VERIFICAR PROPIEDADES MATEMATICAS
# ==========================================================

# Comprobar que el Hamiltoniano es hermitico
hamiltoniano_correcto = np.allclose(
    H,
    H.conj().T,
    atol=1e-10
)

# Comprobar que U es unitario
unitariedad_correcta = np.allclose(
    U.conj().T @ U,
    np.eye(len(nodos)),
    atol=1e-10
)

# Comprobar normalizacion
suma_probabilidades = probabilidades.sum()

normalizacion_correcta = np.isclose(
    suma_probabilidades,
    1.0,
    atol=1e-10
)

print("\n=== VERIFICACIONES ===")

print("Hamiltoniano hermitico:", hamiltoniano_correcto)

print("Operador unitario:", unitariedad_correcta)

print("Suma de probabilidades:", suma_probabilidades)

print("Normalizacion correcta:", normalizacion_correcta)

assert hamiltoniano_correcto
assert unitariedad_correcta
assert normalizacion_correcta


# ==========================================================
# 10. GUARDAR LOS RESULTADOS
# ==========================================================

archivo_csv = RESULTADOS / "CTQW_001_probabilidades.csv"

with archivo_csv.open("w", encoding="utf-8") as f:

    f.write("nodo,probabilidad\n")

    for nodo, probabilidad in zip(nodos, probabilidades):

        f.write(f"{nodo},{probabilidad:.12f}\n")


# ==========================================================
# 11. REPRESENTAR LAS PROBABILIDADES
# ==========================================================

plt.figure(figsize=(8, 5))

plt.bar(nodos, probabilidades)

plt.xlabel("Nodo")
plt.ylabel("Probabilidad de observacion")

plt.title("CTQW - Probabilidades en t = 2")

plt.ylim(0, 1)

plt.tight_layout()

plt.savefig(
    FIGURAS / "CTQW_001_probabilidades.png",
    dpi=200
)

plt.close()


# ==========================================================
# 12. REPRESENTAR EL GRAFO
# ==========================================================

posiciones = {
    "A": (0, 1),
    "B": (2, 1),
    "C": (1, 0),
    "D": (1, -1)
}

plt.figure(figsize=(6, 5))

nx.draw(
    G,
    pos=posiciones,
    with_labels=True,
    node_size=1400,
    font_size=13
)

plt.title("Grafo utilizado en CTQW-001")

plt.tight_layout()

plt.savefig(
    FIGURAS / "CTQW_001_grafo.png",
    dpi=200
)

plt.close()


print("\n=== EXPERIMENTO FINALIZADO ===")

print("Resultados guardados en:", RESULTADOS)

print("Figuras guardadas en:", FIGURAS)

print("CTQW-001 ejecutado correctamente.")