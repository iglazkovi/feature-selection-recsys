import hashlib
import json
import os

import numpy as np
from scipy import sparse


def _hash_array(hasher, array):
    array = np.ascontiguousarray(array)
    hasher.update(str(array.dtype).encode())
    hasher.update(np.asarray(array.shape, dtype=np.int64).tobytes())
    hasher.update(array.tobytes())


def matrix_hash(matrix):
    hasher = hashlib.sha256()
    if sparse.issparse(matrix):
        matrix = matrix.tocsr(copy=True)
        matrix.sum_duplicates()
        matrix.sort_indices()
        hasher.update(b'sparse-csr')
        _hash_array(hasher, np.asarray(matrix.shape, dtype=np.int64))
        _hash_array(hasher, matrix.indptr)
        _hash_array(hasher, matrix.indices)
        _hash_array(hasher, matrix.data)
        return hasher.hexdigest()

    if hasattr(matrix, 'to_numpy'):
        matrix = matrix.to_numpy()
    matrix = np.asarray(matrix)
    hasher.update(b'dense')
    _hash_array(hasher, matrix)
    return hasher.hexdigest()


def normalize_for_json(value):
    if isinstance(value, dict):
        return {str(key): normalize_for_json(value[key]) for key in sorted(value, key=str)}
    if isinstance(value, (list, tuple)):
        return [normalize_for_json(item) for item in value]
    if isinstance(value, np.ndarray):
        return normalize_for_json(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return repr(value)


def cache_digest(key_payload):
    encoded = json.dumps(key_payload, sort_keys=True, separators=(',', ':')).encode()
    return hashlib.sha256(encoded).hexdigest()


def stage_fingerprint(stage):
    if 'fingerprint' not in stage:
        stage['fingerprint'] = cache_digest([matrix_hash(stage['train']), matrix_hash(stage['features']),
                                             stage.get('data_description', {}).get('n_categorical_features')])
    return stage['fingerprint']


class SelectionCache:
    def __init__(self, mode='memory', directory=None) -> None:
        if mode not in {'none', 'memory', 'disk'}:
            raise ValueError(f"Unknown selection cache mode '{mode}'.")
        if mode == 'disk' and not directory:
            raise ValueError('The disk selection cache requires feature_selection_cache_dir.')
        self.mode = mode
        self.directory = directory
        self.memory = {}
        self.hits = 0
        self.misses = 0

    def get_or_compute(self, selector_name, selector_config, stage, compute):
        selected, _ = self.get_or_compute_result(
            selector_name, selector_config, stage, lambda: (compute(), None),
        )
        return selected

    def get_or_compute_result(self, selector_name, selector_config, stage, compute, diagnostics_version=None):
        if self.mode == 'none':
            self.misses += 1
            selected, diagnostics = compute()
            return np.asarray(selected, dtype=np.intp), diagnostics
        payload = {
            'selector': selector_name,
            'config': normalize_for_json(selector_config),
            'stage': stage_fingerprint(stage),
        }
        if diagnostics_version is not None:
            payload['diagnostics_version'] = diagnostics_version
        digest = cache_digest(payload)
        if digest in self.memory:
            self.hits += 1
            return self.memory[digest]
        path = os.path.join(self.directory, f'{digest}.npy') if self.mode == 'disk' else None
        metadata_path = os.path.join(self.directory, f'{digest}.json') if path is not None else None
        if (path is not None and os.path.isfile(path)
                and (diagnostics_version is None or os.path.isfile(metadata_path))):
            self.hits += 1
            selected = np.load(path)
            if diagnostics_version is not None:
                with open(metadata_path) as stream:
                    diagnostics = json.load(stream)
            else:
                diagnostics = None
        else:
            self.misses += 1
            selected, diagnostics = compute()
            selected = np.asarray(selected, dtype=np.intp)
            if path is not None:
                os.makedirs(self.directory, exist_ok=True)
                if diagnostics_version is not None:
                    with open(metadata_path + '.part', 'w') as stream:
                        json.dump(normalize_for_json(diagnostics), stream, allow_nan=False)
                    os.replace(metadata_path + '.part', metadata_path)
                np.save(path + '.part.npy', selected)
                os.replace(path + '.part.npy', path)
        self.memory[digest] = (selected, diagnostics)
        return selected, diagnostics


def build_feature_selection_cache(namespace):
    return SelectionCache(
        getattr(namespace, 'feature_selection_cache', 'memory') or 'memory',
        getattr(namespace, 'feature_selection_cache_dir', None),
    )
