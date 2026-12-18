
from pathlib import Path
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
from scipy.linalg import expm

BASE_DIR = Path(__file__).resolve().parent
DIR_RESULTADOS = BASE_DIR / "05_RESULTADOS"
DIR_FIGURAS = BASE_DIR / "06_FIGURAS"
DIR_RESULTADOS.mkdir(parents=True, exist_ok=True)
DIR_FIGURAS.mkdir(parents=True, exist_ok=True)

# Bloques 1-3: Grafo y matriz de adyacencia
nodes = ["A", "B", "C", "D"]
edges = [("A", "B"), ("A", "C"), ("B", "C"), ("C", "D")]
G = nx.Graph()
G.add_nodes_from(nodes)
G.add_edges_from(edges)
A = nx.to_numpy_array(G, nodelist=nodes, dtype=float)

assert np.allclose(A, A.T, atol=1e-12), "A debe ser simétrica."

# Bloques 4-5: Hamiltoniano y estado inicial en A
H = A.copy()
assert np.allclose(H, H.conj().T, atol=1e-12), "H debe ser hermítico."

psi0 = np.zeros(len(nodes), dtype=complex)
psi0[0] = 1.0
assert np.isclose(np.linalg.norm(psi0), 1.0, atol=1e-12), "La norma de psi0 debe ser 1."

# Bloque 6: Malla temporal
T = 20.0
N_samples = 201
t_grid = np.linspace(0.0, T, N_samples)

# Bloques 7-8: Evolución unitaria y verificaciones
eye = np.eye(len(nodes), dtype=complex)
probs = np.zeros((N_samples, len(nodes)), dtype=float)
max_norm_err = 0.0
max_unit_err = 0.0

for k, t in enumerate(t_grid):
    U_t = expm(-1j * H * t)
    unit_err = np.linalg.norm(U_t.conj().T @ U_t - eye, ord="fro")
    max_unit_err = max(max_unit_err, unit_err)

    psi_t = U_t @ psi0
    p_t = np.abs(psi_t) ** 2
    norm_err = abs(np.sum(p_t) - 1.0)
    max_norm_err = max(max_norm_err, norm_err)
    probs[k] = p_t

assert max_norm_err <= 1e-10, f"Error de normalización excedido: {max_norm_err}"

# Bloque 9: Medias temporales por trapecios
means = np.array([trapezoid(probs[:, i], t_grid) / T for i in range(len(nodes))])

# Bloque 10: Comprobación en t = 2
idx_t2 = int(np.argmin(np.abs(t_grid - 2.0)))
probs_t2 = probs[idx_t2]

# Bloques 11-14: Exportación CSV y PNG
df_evo = pd.DataFrame(probs, columns=[f"p_{n}" for n in nodes])
df_evo.insert(0, "t", t_grid)
df_evo.to_csv(DIR_RESULTADOS / "CTQW_002_evolucion_temporal.csv", index=False)

df_means = pd.DataFrame({
    "nodo": nodes,
    "prob_t2": probs_t2,
    "media_temporal_0_20": means,
})
df_means.to_csv(DIR_RESULTADOS / "CTQW_002_probabilidades_medias.csv", index=False)

fig, ax = plt.subplots(figsize=(9, 4.5), dpi=300)
for i, n in enumerate(nodes):
    ax.plot(t_grid, probs[:, i], label=f"Nodo {n}")
ax.set_xlabel("t")
ax.set_ylabel("p_i(t)")
ax.set_title("CTQW-002: Evolución temporal [0, 20]")
ax.legend()
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(DIR_FIGURAS / "CTQW_002_evolucion_temporal.png")
plt.close(fig)

fig, ax = plt.subplots(figsize=(6.5, 4.2), dpi=300)
ax.bar(nodes, means)
ax.set_xlabel("Nodo")
ax.set_ylabel("Media temporal en [0, 20]")
ax.set_title("CTQW-002: Probabilidades medias")
ax.grid(True, axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(DIR_FIGURAS / "CTQW_002_probabilidades_medias.png")
plt.close(fig)

print(f"max_norm_err={max_norm_err:.3e}, max_unit_err={max_unit_err:.3e}, sum_means={means.sum():.12f}")
print(df_means.to_string(index=False))