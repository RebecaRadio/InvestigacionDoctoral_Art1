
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

    
