# ==========================================================
# EXPERIMENTO CTQW-004_A
#
# Generalizacion y optimizacion computacional de CTQW
# sobre grafos de mayor tamano.
#
# VERSION ACTUALIZADA:
# Incorpora caracterizacion estructural de las redes.
#
# Investigacion doctoral: CTQW y SOCMINT
#
# Objetivos:
# 1. Reproducir CTQW-003 sobre cuatro nodos.
# 2. Generar redes SBM de 20, 40 y 100 nodos.
# 3. Calcular matrices medias de transicion CTQW.
# 4. Reducir el consumo de memoria.
# 5. Verificar propiedades matematicas.
# 6. Medir tiempo y memoria de ejecucion.
# 7. Analizar conectividad y nodos aislados.
#
# ==========================================================

from pathlib import Path
from time import perf_counter
import resource

import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt

from scipy.linalg import eigh


# ==========================================================
# 1. CONFIGURACION GENERAL
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent

RESULTADOS = BASE_DIR / "05_RESULTADOS"
FIGURAS = BASE_DIR / "06_FIGURAS"

RESULTADOS.mkdir(parents=True, exist_ok=True)
FIGURAS.mkdir(parents=True, exist_ok=True)

T = 100.0
DT = 0.1

TOLERANCIA = 1e-10

SEMILLA = 42

TAMANO_BLOQUE_TEMPORAL = 32

TAMANOS = [4, 20, 40, 100]

P_IN = 0.35
P_OUT = 0.03


# ==========================================================
# 2. CONSTRUIR GRAFO ORIGINAL
# ==========================================================

def crear_grafo_original():

    G = nx.Graph()

    G.add_nodes_from(range(4))

    G.add_edges_from([
        (0, 1),
        (0, 2),
        (1, 2),
        (2, 3)
    ])

    return G


# ==========================================================
# 3. GENERAR GRAFOS SBM
# ==========================================================

def crear_grafo_sbm(N):

    numero_comunidades = 4

    assert N % numero_comunidades == 0

    tamano_comunidad = N // numero_comunidades

    tamanos = [
        tamano_comunidad
    ] * numero_comunidades

    probabilidades = np.full(
        (numero_comunidades, numero_comunidades),
        P_OUT
    )

    np.fill_diagonal(
        probabilidades,
        P_IN
    )

    G = nx.stochastic_block_model(
        tamanos,
        probabilidades,
        seed=SEMILLA
    )

    return G


# ==========================================================
# 4. CARACTERIZACION ESTRUCTURAL DEL GRAFO
# ==========================================================

def analizar_estructura(G):

    N = G.number_of_nodes()
    M = G.number_of_edges()

    # Componentes conexas
    componentes = list(
        nx.connected_components(G)
    )

    numero_componentes = len(componentes)

    tamanos_componentes = sorted(
        [len(c) for c in componentes],
        reverse=True
    )

    componente_mayor = max(
        tamanos_componentes
    )

    # Nodos aislados
    nodos_aislados = sorted(
        list(nx.isolates(G))
    )

    numero_aislados = len(
        nodos_aislados
    )

    # Grados
    grados = np.array(
        [grado for _, grado in G.degree()],
        dtype=float
    )

    grado_minimo = grados.min()
    grado_maximo = grados.max()
    grado_medio = grados.mean()

    # Densidad
    densidad = nx.density(G)

    print("\n--- ANALISIS ESTRUCTURAL ---")

    print(
        "Numero de componentes conexas:",
        numero_componentes
    )

    print(
        "Tamanos de componentes:",
        tamanos_componentes
    )

    print(
        "Tamano de la componente mayor:",
        componente_mayor
    )

    print(
        "Numero de nodos aislados:",
        numero_aislados
    )

    print(
        "Nodos aislados:",
        nodos_aislados
    )

    print(
        "Grado minimo:",
        grado_minimo
    )

    print(
        "Grado maximo:",
        grado_maximo
    )

    print(
        "Grado medio:",
        f"{grado_medio:.4f}"
    )

    print(
        "Densidad:",
        f"{densidad:.6f}"
    )

    return {
        "componentes_conexas": numero_componentes,
        "tamano_componente_mayor": componente_mayor,
        "numero_aislados": numero_aislados,
        "nodos_aislados": str(nodos_aislados),
        "grado_minimo": grado_minimo,
        "grado_maximo": grado_maximo,
        "grado_medio": grado_medio,
        "densidad": densidad
    }


# ==========================================================
# 5. CALCULAR MATRIZ MEDIA CTQW
# ==========================================================

def calcular_matriz_ctqw(H):

    N = H.shape[0]

    # Descomposicion espectral
    autovalores, V = eigh(H)

    # Verificacion espectral
    H_reconstruido = (
        V @ np.diag(autovalores) @ V.conj().T
    )

    error_espectral = np.linalg.norm(
        H - H_reconstruido,
        ord="fro"
    )

    # Malla temporal
    tiempos = np.arange(
        0.0,
        T + DT / 2,
        DT
    )

    # Acumulador de la integral
    integral = np.zeros(
        (N, N),
        dtype=float
    )

    P_anterior = None

    V_dagger = V.conj().T

    # Procesamiento por bloques temporales
    for inicio in range(
        0,
        len(tiempos),
        TAMANO_BLOQUE_TEMPORAL
    ):

        bloque_tiempos = tiempos[
            inicio:
            inicio + TAMANO_BLOQUE_TEMPORAL
        ]

        fases = np.exp(
            -1j * np.outer(
                bloque_tiempos,
                autovalores
            )
        )

        U_bloque = np.einsum(
            "ik,tk,kj->tij",
            V,
            fases,
            V_dagger,
            optimize=True
        )

        P_bloque = np.abs(U_bloque)**2

        # Integracion mediante trapecios
        for P_actual in P_bloque:

            if P_anterior is not None:

                integral += (
                    P_anterior + P_actual
                ) * (DT / 2.0)

            P_anterior = P_actual

    S = integral / T

    # Filas = origen; columnas = destino
    S = S.T

    return S, error_espectral


# ==========================================================
# 6. VERIFICACIONES MATEMATICAS
# ==========================================================

def verificar_matriz(S):

    N = S.shape[0]

    error_filas = np.max(
        np.abs(S.sum(axis=1) - 1.0)
    )

    error_columnas = np.max(
        np.abs(S.sum(axis=0) - 1.0)
    )

    error_simetria = np.max(
        np.abs(S - S.T)
    )

    valor_minimo = S.min()
    valor_maximo = S.max()

    assert S.shape == (N, N)

    assert np.all(np.isfinite(S))

    assert error_filas < TOLERANCIA

    assert error_columnas < TOLERANCIA

    assert error_simetria < TOLERANCIA

    assert valor_minimo >= -TOLERANCIA

    assert valor_maximo <= 1 + TOLERANCIA

    return {
        "error_filas": error_filas,
        "error_columnas": error_columnas,
        "error_simetria": error_simetria,
        "valor_minimo": valor_minimo,
        "valor_maximo": valor_maximo
    }


# ==========================================================
# 7. COMPARACION CON CTQW-003
# ==========================================================

def verificar_referencia(S):

    archivo = (
        RESULTADOS /
        "CTQW_003_matriz_T100.csv"
    )

    if not archivo.exists():

        raise FileNotFoundError(
            "No se encuentra la matriz de CTQW-003. "
            "Ejecuta primero CTQW_003.py."
        )

    referencia = pd.read_csv(
        archivo,
        index_col=0
    ).to_numpy(dtype=float)

    if referencia.shape != (4, 4):

        raise ValueError(
            "La matriz de referencia no tiene "
            "dimension 4x4."
        )

    diferencia = np.max(
        np.abs(S - referencia)
    )

    print(
        "Diferencia maxima frente a CTQW-003:",
        f"{diferencia:.3e}"
    )

    assert diferencia < 1e-8

    print("Reproduccion de CTQW-003: CORRECTA")

    return diferencia


# ==========================================================
# 8. VERIFICAR NODOS AISLADOS
# ==========================================================

def verificar_aislados(G, S):

    nodos_aislados = list(
        nx.isolates(G)
    )

    if not nodos_aislados:

        print(
            "No existen nodos aislados."
        )

        return

    print("\n--- PROBABILIDADES DE NODOS AISLADOS ---")

    for nodo in nodos_aislados:

        probabilidad_retorno = S[nodo, nodo]

        print(
            f"Nodo {nodo}: "
            f"probabilidad media de retorno = "
            f"{probabilidad_retorno:.12f}"
        )

        assert np.isclose(
            probabilidad_retorno,
            1.0,
            atol=TOLERANCIA
        )


# ==========================================================
# 9. REPRESENTAR MATRIZ
# ==========================================================

def representar_matriz(S, N):

    fig, ax = plt.subplots(
        figsize=(7, 6)
    )

    imagen = ax.imshow(
        S,
        cmap="viridis",
        aspect="auto"
    )

    ax.set_title(
        f"CTQW-004_A: matriz media, N={N}"
    )

    ax.set_xlabel("Nodo de destino")
    ax.set_ylabel("Nodo de origen")

    fig.colorbar(
        imagen,
        ax=ax,
        label="Probabilidad media"
    )

    plt.tight_layout()

    plt.savefig(
        FIGURAS /
        f"CTQW_004_A_matriz_N{N}.png",
        dpi=200
    )

    plt.close()


# ==========================================================
# 10. EJECUCION EXPERIMENTAL
# ==========================================================

resumen = []

print("\n====================================")
print(" EXPERIMENTO CTQW-004_A ACTUALIZADO")
print("====================================")

for N in TAMANOS:

    print(f"\n=== GRAFO DE {N} NODOS ===")

    # Construccion del grafo
    if N == 4:

        G = crear_grafo_original()

    else:

        G = crear_grafo_sbm(N)

    nodos = list(range(N))

    A = nx.to_numpy_array(
        G,
        nodelist=nodos,
        dtype=float
    )

    H = A.copy()

    # Verificar hermiticidad
    assert np.allclose(
        H,
        H.conj().T,
        atol=TOLERANCIA
    )

    # --------------------------------------
    # Analisis estructural
    # --------------------------------------

    estructura = analizar_estructura(G)

    # --------------------------------------
    # Calculo CTQW
    # --------------------------------------

    inicio = perf_counter()

    S, error_espectral = calcular_matriz_ctqw(H)

    tiempo = perf_counter() - inicio

    # --------------------------------------
    # Verificaciones matematicas
    # --------------------------------------

    verificaciones = verificar_matriz(S)

    print("\n--- RESULTADOS CTQW ---")

    print("Nodos:", N)
    print("Aristas:", G.number_of_edges())

    print(
        "Tiempo de calculo:",
        f"{tiempo:.4f} segundos"
    )

    print(
        "Error espectral:",
        f"{error_espectral:.3e}"
    )

    for clave, valor in verificaciones.items():

        print(
            clave,
            f"{valor:.3e}"
        )

    # --------------------------------------
    # Verificacion de nodos aislados
    # --------------------------------------

    verificar_aislados(G, S)

    # --------------------------------------
    # Comparacion con CTQW-003
    # --------------------------------------

    if N == 4:

        verificar_referencia(S)

    # --------------------------------------
    # Guardar matriz
    # --------------------------------------

    df = pd.DataFrame(
        S,
        index=nodos,
        columns=nodos
    )

    df.index.name = "origen"

    df.to_csv(
        RESULTADOS /
        f"CTQW_004_A_matriz_N{N}.csv",
        float_format="%.12f"
    )

    # --------------------------------------
    # Guardar aristas
    # --------------------------------------

    nx.write_edgelist(
        G,
        RESULTADOS /
        f"CTQW_004_A_aristas_N{N}.txt",
        data=False
    )

    # --------------------------------------
    # Guardar bloques SBM
    # --------------------------------------

    if N > 4:

        etiquetas_referencia = [
            G.nodes[nodo]["block"]
            for nodo in nodos
        ]

        pd.DataFrame({
            "nodo": nodos,
            "comunidad_referencia": etiquetas_referencia
        }).to_csv(
            RESULTADOS /
            f"CTQW_004_A_bloques_N{N}.csv",
            index=False
        )

    # --------------------------------------
    # Representacion grafica
    # --------------------------------------

    representar_matriz(S, N)

    # --------------------------------------
    # Memoria maxima
    # --------------------------------------

    memoria_kb = resource.getrusage(
        resource.RUSAGE_SELF
    ).ru_maxrss

    memoria_mb = memoria_kb / 1024

    print(
        "Memoria maxima del proceso:",
        f"{memoria_mb:.2f} MB"
    )

    # --------------------------------------
    # Registrar resumen
    # --------------------------------------

    resumen.append({
        "N": N,
        "aristas": G.number_of_edges(),
        "T": T,
        "dt": DT,
        "tiempo_segundos": tiempo,
        "memoria_maxima_proceso_MB": memoria_mb,
        "error_espectral": error_espectral,
        **verificaciones,
        **estructura
    })


# ==========================================================
# 11. GUARDAR RESUMEN
# ==========================================================

df_resumen = pd.DataFrame(resumen)

df_resumen.to_csv(
    RESULTADOS /
    "CTQW_004_A_resumen.csv",
    index=False,
    float_format="%.12f"
)

print("\n=== RESUMEN EXPERIMENTAL ===")

print(
    df_resumen.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)


# ==========================================================
# 12. GRAFICA DE TIEMPOS
# ==========================================================

plt.figure(figsize=(8, 5))

plt.plot(
    df_resumen["N"],
    df_resumen["tiempo_segundos"],
    marker="o"
)

plt.xlabel("Numero de nodos")
plt.ylabel("Tiempo de calculo (segundos)")

plt.title(
    "CTQW-004_A: coste computacional"
)

plt.grid(True, alpha=0.3)

plt.tight_layout()

plt.savefig(
    FIGURAS /
    "CTQW_004_A_tiempos.png",
    dpi=200
)

plt.close()


# ==========================================================
# 13. FINALIZACION
# ==========================================================

print("\n=== EXPERIMENTO FINALIZADO ===")

print("Tamanos evaluados:", TAMANOS)

print("Resultados:", RESULTADOS)

print("Figuras:", FIGURAS)

print("\nCTQW-004_A ejecutado correctamente.")