
import numpy as np

class ClassicalBaselines: 
    """Líneas base clásicas de búsqueda bajo presupuesto acotado de consultas"""
    
    def __init__(self, y_pred: np.ndarray, y_true: np.ndarray, seed: int = 42): 
        self.y_pred = np.asarray(y_pred, dtype = int)
        self.y_true = np.asarray(y_true, dtype = int)
        if self.y_pred.shape != self.y_true.shape or self.y_pred.ndim != 1: 
            raise ValueError ("y_pred y y_true deben ser vectores 1D de la misma longitud")

        self.N = len (self.y_pred)
        self.seed = seed
        self.rng = np.random.default_rng(seed)

    def uniform_search(self, max_queries: int) -> dict:
        """Búsqueda aleatoria sin reemplaxzo hasta encontrar un mercado"""

        budget = max(0, min(int(max_queries), self.N))
        if budget == 0:
            return {"queries": 0, "found_oracle": False, "found_true": False}

        order = self.rng.permutation(self.N)[:budget]
        for q, idx in enumerate(order, start=1):
            if self.y_pred[idx] == 1: 
                return {
                "queries": q, 
                "found_oracle": True, 
                "found_true": bool(self.y_true[idx] == 1), 
                } 
                return {"queries": budget, "found_oracle": False, "found_true": False}

    def guided_search(self, weights: np.ndarray, max_queries: int) -> dict:
        """Búsqueda ponderada sin reemplazo usando los mismos pesos previos que el operador A."""
        w = np.asarray(weights, dtype=float)
        if w.shape != (self.N,):
            raise ValueError(f"weights debe tener forma ({self.N},).")
        w_sum = np.sum(w)
        if w_sum <= 0.0:
            raise ValueError("La suma de weights debe ser positiva.")
        probs = w / w_sum

        budget = max(0, min(int(max_queries), self.N))
        if budget == 0:
            return {"queries": 0, "found_oracle": False, "found_true": False}

        order = self.rng.choice(self.N, size=budget, replace=False, p=probs)
        for q, idx in enumerate(order, start=1):
            if self.y_pred[idx] == 1:
                return {
                    "queries": q,
                    "found_oracle": True,
                    "found_true": bool(self.y_true[idx] == 1),
                }
        return {"queries": budget, "found_oracle": False, "found_true": False}

    def beta_enhanced_search(
        self, prior_probs: np.ndarray, max_queries: int, strength: float = 5.0) -> dict:
        """Búsqueda adaptativa con distribuciones Beta y muestreo de Thompson."""
        priors = np.asarray(prior_probs, dtype=float)
        if priors.shape != (self.N,):
            raise ValueError(f"prior_probs debe tener forma ({self.N},).")
        priors = np.clip(priors, 1e-6, 1.0 - 1e-6)

        alphas = priors * strength + 0.5
        betas = (1.0 - priors) * strength + 0.5
        visited = np.zeros(self.N, dtype=bool)

        budget = max(0, min(int(max_queries), self.N))
        queries = 0

        for _ in range(budget):
            if np.all(visited):
                break
            samples = self.rng.beta(alphas, betas)
            samples[visited] = -1.0
            idx = int(np.argmax(samples))
            visited[idx] = True
            queries += 1

            if self.y_pred[idx] == 1:
                alphas[idx] += 1.0
                return {
                    "queries": queries,
                    "found_oracle": True,
                    "found_true": bool(self.y_true[idx] == 1),
                }
            betas[idx] += 1.0

        return {"queries": queries, "found_oracle": False, "found_true": False}