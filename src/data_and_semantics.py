
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


class SemanticEnvironment:
    """Entorno experimental de datos, etiquetas semánticas y pesos previos."""

    def __init__(self, n_qubits: int, prevalence: float, seed: int = 42):
        if n_qubits < 1:
            raise ValueError("n_qubits debe ser mayor o igual que 1.")
        if not (0.0 < prevalence < 1.0):
            raise ValueError("prevalence debe estar estrictamente entre 0 y 1.")

        self.n_qubits = n_qubits
        self.N = 2 ** n_qubits
        self.prevalence = prevalence
        self.seed = seed
        self.rng = np.random.default_rng(seed)

        self.M_real = max(1, min(self.N - 1, int(round(self.N * prevalence))))
        self.y_true = np.zeros(self.N, dtype=int)
        true_indices = self.rng.choice(self.N, size=self.M_real, replace=False)
        self.y_true[true_indices] = 1

        self.texts_train = None
        self.y_train = None
        self.texts_eval = None

    def load_real_csv_dataset(
        self,
        csv_path: str,
        text_col: str = "tweet",
        label_col: str = "class",
        positive_val=1,
    ) -> None:
        """Carga un CSV real y separa evaluación (tamaño N) y entrenamiento sin fuga."""
        df = pd.read_csv(csv_path).dropna(subset=[text_col, label_col])
        df["binary_label"] = (df[label_col] == positive_val).astype(int)

        df_pos = df[df["binary_label"] == 1]
        df_neg = df[df["binary_label"] == 0]

        m_neg_needed = self.N - self.M_real
        if m_neg_needed < 1 or len(df_pos) < self.M_real or len(df_neg) < m_neg_needed:
            raise ValueError(
                f"Muestras insuficientes en CSV para N={self.N}, M_real={self.M_real} "
                f"y M_neg={m_neg_needed}."
            )

        eval_pos = df_pos.sample(n=self.M_real, random_state=self.seed)
        eval_neg = df_neg.sample(n=m_neg_needed, random_state=self.seed)

        df_eval = (
            pd.concat([eval_pos, eval_neg])
            .sample(frac=1.0, random_state=self.seed)
            .reset_index(drop=True)
        )
        df_train = (
            pd.concat([df_pos.drop(eval_pos.index), df_neg.drop(eval_neg.index)])
            .sample(frac=1.0, random_state=self.seed)
            .reset_index(drop=True)
        )

        self.texts_eval = df_eval[text_col].astype(str).tolist()
        self.y_true = df_eval["binary_label"].to_numpy(dtype=int)
        self.texts_train = df_train[text_col].astype(str).tolist()
        self.y_train = df_train["binary_label"].to_numpy(dtype=int)

    def generate_controlled_oracle_labels(
        self, sensitivity: float, fpr: float
    ) -> np.ndarray:
        """Genera etiquetas con sensibilidad s y tasa de falsos positivos f controladas."""
        if not (0.0 <= sensitivity <= 1.0) or not (0.0 <= fpr <= 1.0):
            raise ValueError("sensitivity y fpr deben estar en [0.0, 1.0].")

        y_pred = np.zeros(self.N, dtype=int)
        random_draws = self.rng.random(self.N)

        pos_mask = self.y_true == 1
        neg_mask = ~pos_mask

        y_pred[pos_mask] = (random_draws[pos_mask] < sensitivity).astype(int)
        y_pred[neg_mask] = (random_draws[neg_mask] < fpr).astype(int)
        return y_pred

    def generate_learned_oracle_labels(self) -> tuple[np.ndarray, np.ndarray, float, float]:
        """Entrena TF-IDF + Regresión Logística y devuelve y_pred, probs, s_emp y f_emp."""
        if self.texts_train is None or self.texts_eval is None:
            raise RuntimeError("Llama primero a 'load_real_csv_dataset(...)'.")

        vec = TfidfVectorizer(max_features=1000, ngram_range=(1, 2))
        x_train = vec.fit_transform(self.texts_train)
        x_eval = vec.transform(self.texts_eval)

        clf = LogisticRegression(
            class_weight="balanced", max_iter=500, random_state=self.seed
        )
        clf.fit(x_train, self.y_train)

        y_pred = clf.predict(x_eval)
        probs = clf.predict_proba(x_eval)[:, 1]

        tp = np.sum((y_pred == 1) & (self.y_true == 1))
        fn = np.sum((y_pred == 0) & (self.y_true == 1))
        fp = np.sum((y_pred == 1) & (self.y_true == 0))
        tn = np.sum((y_pred == 0) & (self.y_true == 0))

        s_emp = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f_emp = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
        return y_pred, probs, s_emp, f_emp

    def get_prior_weights(
        self, mode: str = "uniform", noisy_scores: np.ndarray | None = None
    ) -> np.ndarray:
        """Devuelve pesos normalizados (uniformes o guiados por señal previa)."""
        if mode == "uniform":
            return np.full(self.N, 1.0 / self.N, dtype=float)

        if mode == "guided":
            if noisy_scores is None:
                noisy_scores = np.where(
                    self.y_true == 1,
                    self.rng.beta(a=3.0, b=1.5, size=self.N),
                    self.rng.beta(a=1.0, b=5.0, size=self.N),
                )
            scores_arr = np.asarray(noisy_scores, dtype=float)
            if scores_arr.shape != (self.N,):
                raise ValueError(f"noisy_scores debe tener forma ({self.N},).")
            clipped = np.clip(scores_arr, 1e-5, None)
            return clipped / np.sum(clipped)

        raise ValueError("Modo no soportado. Usa 'uniform' o 'guided'.")