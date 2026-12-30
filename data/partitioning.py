"""IID and class-wise Dirichlet Non-IID client partitioning matching Hasan et al. Eq. (1)."""
from typing import Dict, List
import numpy as np


def partition_iid(
    y: np.ndarray,
    num_clients: int = 20,
    seed: int = 42,
) -> List[np.ndarray]:
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    return [np.sort(chunk) for chunk in np.array_split(idx, num_clients)]


def partition_dirichlet(
    y: np.ndarray,
    num_clients: int = 20,
    alpha: float = 0.1,
    min_samples: int = 12,
    seed: int = 42,
    max_retries: int = 200,
) -> List[np.ndarray]:
    """Class-wise Dirichlet allocation across num_clients with non-empty safeguard."""
    rng = np.random.default_rng(seed)
    classes = np.unique(y)

    best_parts = None
    best_min_size = -1

    for _ in range(max_retries):
        client_indices = [[] for _ in range(num_clients)]
        for c in classes:
            idx_c = np.where(y == c)[0]
            rng.shuffle(idx_c)
            # Sample Dirichlet proportions over clients for class c
            props = rng.dirichlet(np.full(num_clients, alpha))
            # Convert proportions to integer counts summing strictly to len(idx_c)
            cum = np.round(np.cumsum(props) * len(idx_c)).astype(int)
            cum[-1] = len(idx_c)
            splits = np.split(idx_c, cum[:-1])
            for k in range(num_clients):
                if len(splits[k]) > 0:
                    client_indices[k].append(splits[k])

        parts = [
            np.concatenate(lst) if len(lst) > 0 else np.array([], dtype=np.int64)
            for lst in client_indices
        ]
        m_size = min(len(p) for p in parts)
        if m_size > best_min_size:
            best_min_size = m_size
            best_parts = parts
        if m_size >= min_samples:
            return [np.sort(p) for p in parts]

    # Gentle fallback if extreme alpha (e.g. 0.01) leaves tiny/empty clients
    parts = [p.copy() for p in best_parts]
    for k in range(num_clients):
        while len(parts[k]) < min_samples:
            donor = int(np.argmax([len(p) for p in parts]))
            if len(parts[donor]) <= min_samples + 1:
                break
            take = min(min_samples - len(parts[k]), len(parts[donor]) - min_samples)
            moved = parts[donor][-take:]
            parts[donor] = parts[donor][:-take]
            parts[k] = np.concatenate([parts[k], moved])
    return [np.sort(p) for p in parts]


def describe_partitions(y: np.ndarray, parts: List[np.ndarray]) -> Dict:
    sizes = [len(p) for p in parts]
    fraud_rates = [float(y[p].mean()) if len(p) > 0 else 0.0 for p in parts]
    single_class = sum(1 for p in parts if len(np.unique(y[p])) < 2)
    return {
        "num_clients": len(parts),
        "min_size": int(min(sizes)),
        "max_size": int(max(sizes)),
        "mean_size": float(np.mean(sizes)),
        "fraud_rate_mean": float(np.mean(fraud_rates)),
        "fraud_rate_std": float(np.std(fraud_rates)),
        "fraud_rate_min": float(np.min(fraud_rates)),
        "fraud_rate_max": float(np.max(fraud_rates)),
        "single_class_clients": int(single_class),
    }
