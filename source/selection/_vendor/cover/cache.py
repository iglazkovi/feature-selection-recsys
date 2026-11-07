import hashlib
import json
import os
import tempfile
import time
from datetime import datetime, timezone
from dataclasses import dataclass, field

import numpy as np
from scipy import sparse


CACHE_VERSION = 2
DEFAULT_CACHE_MODE = 'disk'
VALID_CACHE_MODES = {'disk', 'memory', 'none'}


@dataclass(frozen=True)
class FeatureSelectionResult:
    """A ranking plus reproducibility metadata produced by a selector fit."""

    ranking: np.ndarray
    metadata: dict = field(default_factory=dict)


class FeatureSelectionCache:
    def __init__(
        self,
        mode=DEFAULT_CACHE_MODE,
        cache_dir=None,
        num_threads=None,
        timing_path=None,
        max_percentage=None,
        shared_cache_dir=None,
        shared_preprocessing_cache_dir=None,
        require_shared_cache_hit=False,
    ):
        if mode not in VALID_CACHE_MODES:
            raise ValueError(f'Unknown feature selection cache mode: {mode}')
        if mode == 'disk' and cache_dir is None:
            cache_dir = os.path.join('.', '_feature_selection_cache')
        self.mode = mode
        self.cache_dir = cache_dir
        self.memory = {}
        self.metadata = {}
        self.intermediates = {}
        self._matrix_hashes = {}
        self.num_threads = resolve_num_threads(num_threads)
        self.timing_path = timing_path
        self.max_percentage = max_percentage
        self.shared_cache_dir = shared_cache_dir
        self.shared_preprocessing_cache_dir = shared_preprocessing_cache_dir
        self.require_shared_cache_hit = bool(require_shared_cache_hit)
        if self.require_shared_cache_hit and self.shared_cache_dir is None:
            raise ValueError(
                'require_shared_cache_hit needs feature_selection_shared_cache_dir'
            )

    def get_or_compute(self, key_payload, compute, *, return_metadata=False):
        started = time.perf_counter()
        if self.mode == 'none':
            result, metadata = _coerce_selection_result(compute())
            self.record_timing({
                'event': 'selection_cache',
                'cache_mode': self.mode,
                'cache_hit': False,
                'selector': key_payload['selector'],
                'total_seconds': time.perf_counter() - started,
            })
            return (result, metadata) if return_metadata else result

        digest = cache_digest(key_payload)
        if digest in self.memory:
            self.record_timing({
                'event': 'selection_cache',
                'cache_mode': self.mode,
                'cache_hit': True,
                'cache_level': 'memory',
                'digest': digest,
                'selector': key_payload['selector'],
                'total_seconds': time.perf_counter() - started,
            })
            result = self.memory[digest].copy()
            metadata = dict(self.metadata.get(digest, {}))
            return (result, metadata) if return_metadata else result

        if self.mode == 'disk':
            cached = self._load(digest)
            if cached is not None:
                cached, metadata = cached
                self.memory[digest] = cached
                self.metadata[digest] = metadata
                self.record_timing({
                    'event': 'selection_cache',
                    'cache_mode': self.mode,
                    'cache_hit': True,
                    'cache_level': 'disk',
                    'digest': digest,
                    'selector': key_payload['selector'],
                    'total_seconds': time.perf_counter() - started,
                })
                result = cached.copy()
                return (result, dict(metadata)) if return_metadata else result

        result, metadata = _coerce_selection_result(compute())
        self.memory[digest] = result.copy()
        self.metadata[digest] = dict(metadata)
        if self.mode == 'disk':
            self._store(digest, key_payload, result, metadata)
        self.record_timing({
            'event': 'selection_cache',
            'cache_mode': self.mode,
            'cache_hit': False,
            'digest': digest,
            'selector': key_payload['selector'],
            'total_seconds': time.perf_counter() - started,
        })
        result = result.copy()
        return (result, dict(metadata)) if return_metadata else result

    def matrix_hash(self, matrix):
        identity = id(matrix)
        cached = self._matrix_hashes.get(identity)
        if cached is not None and cached[0] is matrix:
            return cached[1]
        digest = matrix_hash(matrix)
        self._matrix_hashes[identity] = (matrix, digest)
        return digest

    def get_intermediate(self, key, compute):
        started = time.perf_counter()
        if key in self.intermediates:
            return self.intermediates[key], True, time.perf_counter() - started
        result = compute()
        self.intermediates[key] = result
        return result, False, time.perf_counter() - started

    def record_timing(self, event):
        record = {
            'timestamp': datetime.now(timezone.utc).isoformat(),
            'num_threads': self.num_threads,
            **event,
        }
        print('FEATURE_SELECTION_TIMING ' + json.dumps(record, sort_keys=True), flush=True)
        if self.timing_path is None:
            return
        timing_dir = os.path.dirname(os.path.abspath(self.timing_path))
        os.makedirs(timing_dir, exist_ok=True)
        with open(self.timing_path, 'a') as stream:
            stream.write(json.dumps(record, sort_keys=True) + '\n')

    def _path(self, digest, suffix):
        return os.path.join(self.cache_dir, f'{digest}{suffix}')

    def _load(self, digest):
        path = self._path(digest, '.npy')
        if not os.path.exists(path):
            return None
        metadata = {}
        metadata_path = self._path(digest, '.json')
        try:
            with open(metadata_path) as stream:
                metadata = json.load(stream).get('selector_metadata', {})
        except (OSError, ValueError, TypeError):
            metadata = {}
        return (
            np.load(path, allow_pickle=False).astype(np.intp, copy=False),
            metadata,
        )

    def _store(self, digest, key_payload, result, selector_metadata):
        os.makedirs(self.cache_dir, exist_ok=True)
        array_path = self._path(digest, '.npy')
        metadata_path = self._path(digest, '.json')

        array_tmp = _temp_path(self.cache_dir, digest, '.npy')
        try:
            with open(array_tmp, 'wb') as stream:
                np.save(stream, result)
            os.replace(array_tmp, array_path)
        finally:
            if os.path.exists(array_tmp):
                os.unlink(array_tmp)

        metadata = {
            'digest': digest,
            'key': key_payload,
            'n_features': int(len(result)),
            'selector_metadata': normalize_for_json(selector_metadata),
        }
        metadata_tmp = _temp_path(self.cache_dir, digest, '.json')
        try:
            with open(metadata_tmp, 'w') as stream:
                json.dump(metadata, stream, sort_keys=True)
            os.replace(metadata_tmp, metadata_path)
        finally:
            if os.path.exists(metadata_tmp):
                os.unlink(metadata_tmp)


def build_feature_selection_cache(config, existing_cache=None):
    if existing_cache is not None:
        return existing_cache

    mode = getattr(config, 'feature_selection_cache', DEFAULT_CACHE_MODE)
    cache_dir = getattr(config, 'feature_selection_cache_dir', None)
    if cache_dir is None:
        cache_dir = os.path.join(getattr(config, 'result_path', '.'), '_feature_selection_cache')
    return FeatureSelectionCache(
        mode=mode,
        cache_dir=cache_dir,
        num_threads=getattr(config, 'feature_selection_num_threads', None),
        timing_path=getattr(config, 'feature_selection_timing_path', None),
        max_percentage=_maximum_percentage(getattr(config, 'percentiles', None)),
        shared_cache_dir=getattr(config, 'feature_selection_shared_cache_dir', None),
        shared_preprocessing_cache_dir=getattr(
            config, 'feature_selection_shared_preprocessing_cache_dir', None
        ),
        require_shared_cache_hit=getattr(
            config, 'feature_selection_require_shared_cache_hit', False
        ),
    )


def select_features_with_cache(
    FeatureSelector,
    selection_config,
    interactions,
    features,
    data_description,
    cache=None,
    selection_context=None,
    return_metadata=False,
):
    selection_config = dict(selection_config)
    if not getattr(FeatureSelector, 'requires_selection_context', False):
        selection_context = None
    validate_config = getattr(FeatureSelector, 'validate_config', None)
    if validate_config is not None:
        validate_config(
            selection_config,
            n_items=features.shape[0],
            n_features=features.shape[1],
        )
    slice_keys = tuple(getattr(FeatureSelector, 'cache_slice_keys', ()))
    if slice_keys:
        max_percentage = (
            getattr(cache, 'max_percentage', None)
            if cache is not None
            else _requested_percentage(selection_config, slice_keys)
        )
        selector_config = _full_order_config(
            selection_config,
            slice_keys,
            max_percentage=max_percentage,
        )
        # The computed prefix length is part of the key. This prevents a short
        # prefix from a smoke run being reused as if it covered a larger run.
        key_config = dict(selector_config)

        def compute():
            selector = FeatureSelector(selector_config)
            if hasattr(selector, 'bind_runtime'):
                selector.bind_runtime(cache)
            if getattr(FeatureSelector, 'requires_selection_context', False):
                return selector.select_features(
                    interactions, features, data_description,
                    selection_context=selection_context,
                )
            return selector.select_features(interactions, features, data_description)

        computed = _get_or_compute(
            FeatureSelector,
            key_config,
            interactions,
            features,
            data_description,
            cache,
            compute,
            full_order=True,
            selection_context=selection_context,
            return_metadata=return_metadata,
        )
        if return_metadata:
            full_order, metadata = computed
        else:
            full_order = computed
        selected = _slice_order(full_order, selection_config, features, slice_keys)
        return (selected, metadata) if return_metadata else selected

    def compute():
        selector = FeatureSelector(selection_config)
        if hasattr(selector, 'bind_runtime'):
            selector.bind_runtime(cache)
        if getattr(FeatureSelector, 'requires_selection_context', False):
            return selector.select_features(
                interactions, features, data_description,
                selection_context=selection_context,
            )
        return selector.select_features(interactions, features, data_description)

    return _get_or_compute(
        FeatureSelector,
        selection_config,
        interactions,
        features,
        data_description,
        cache,
        compute,
        full_order=False,
        selection_context=selection_context,
        return_metadata=return_metadata,
    )


def build_cache_key(
    FeatureSelector, selection_config, interactions, features, data_description,
    full_order, matrix_hasher=None, selection_context=None,
):
    matrix_hasher = matrix_hasher or matrix_hash
    payload = {
        'version': CACHE_VERSION,
        'selector': f'{FeatureSelector.__module__}.{FeatureSelector.__qualname__}',
        'selection_config': normalize_for_json(selection_config),
        'train_hash': matrix_hasher(interactions),
        'features_hash': matrix_hasher(features),
        'metadata': normalize_for_json(
            {
                'n_users': data_description.get('n_users'),
                'n_items': data_description.get('n_items'),
                'groups': data_description.get('groups'),
            }
        ),
        'full_order': bool(full_order),
    }
    context_fingerprint = selection_context_fingerprint(
        selection_context, matrix_hasher
    )
    if context_fingerprint is not None:
        payload['selection_context'] = context_fingerprint
    return payload


def selection_context_fingerprint(context, matrix_hasher=None):
    if context is None:
        return None
    matrix_hasher = matrix_hasher or matrix_hash
    result = {'mode': context.get('mode')}
    cold_features = context.get('cold_item_features')
    if cold_features is not None:
        result['cold_features_hash'] = matrix_hasher(cold_features)
    holdout = context.get('eval')
    if holdout is not None:
        if hasattr(holdout, 'to_dict'):
            holdout = holdout.to_dict(orient='list')
        encoded = json.dumps(
            normalize_for_json(holdout), sort_keys=True, separators=(',', ':'),
        ).encode()
        result['holdout_hash'] = hashlib.sha256(encoded).hexdigest()
    return result


def cache_digest(key_payload):
    encoded = json.dumps(key_payload, sort_keys=True, separators=(',', ':')).encode()
    return hashlib.sha256(encoded).hexdigest()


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


def _get_or_compute(
    FeatureSelector,
    selection_config,
    interactions,
    features,
    data_description,
    cache,
    compute,
    full_order,
    selection_context=None,
    return_metadata=False,
):
    if cache is None:
        result, metadata = _coerce_selection_result(compute())
        return (result, metadata) if return_metadata else result

    key_payload = build_cache_key(
        FeatureSelector,
        selection_config,
        interactions,
        features,
        data_description,
        full_order,
        matrix_hasher=cache.matrix_hash if cache is not None else matrix_hash,
        selection_context=selection_context,
    )
    return cache.get_or_compute(
        key_payload, compute, return_metadata=return_metadata
    )


def _coerce_selection_result(value):
    if isinstance(value, FeatureSelectionResult):
        ranking = value.ranking
        metadata = value.metadata
    else:
        ranking = value
        metadata = {}
    return np.asarray(ranking, dtype=np.intp), dict(metadata or {})


def _slice_order(order, selection_config, features, slice_keys):
    n_selected = len(order)
    n_features = features.shape[1]
    for key in slice_keys:
        if key in selection_config:
            n_selected = int(n_features * float(selection_config[key]))
            break
    n_selected = min(max(n_selected, 0), len(order))
    return order[:n_selected].copy()


def _full_order_config(config, slice_keys, max_percentage=None):
    full_config = dict(config)
    for key in slice_keys:
        if key in full_config:
            requested = float(full_config[key])
            horizon = 1.0 if max_percentage is None else float(max_percentage)
            full_config[key] = max(requested, horizon)
    return full_config


def _maximum_percentage(percentages):
    if percentages is None:
        return None
    values = [float(value) for value in percentages]
    return max(values) if values else None


def _requested_percentage(config, slice_keys):
    for key in slice_keys:
        if key in config:
            return float(config[key])
    return None


def _hash_array(hasher, array):
    array = np.ascontiguousarray(array)
    hasher.update(str(array.dtype).encode())
    hasher.update(np.asarray(array.shape, dtype=np.int64).tobytes())
    hasher.update(array.view(np.uint8))


def _temp_path(cache_dir, digest, suffix):
    handle, path = tempfile.mkstemp(prefix=f'.{digest}.', suffix=suffix, dir=cache_dir)
    os.close(handle)
    return path


def resolve_num_threads(configured=None):
    if configured is not None:
        return _positive_int(configured, 'feature_selection_num_threads')

    env_value = os.environ.get('FEATURE_SELECTION_NUM_THREADS')
    if env_value:
        return _positive_int(env_value, 'FEATURE_SELECTION_NUM_THREADS')

    limits = [value for value in (
        _affinity_cpu_count(),
        _cgroup_cpu_count(),
        os.cpu_count(),
    ) if value is not None and value > 0]
    return min(limits) if limits else 1


def _positive_int(value, name):
    try:
        value = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'{name} must be a positive integer, got {value!r}') from exc
    if value <= 0:
        raise ValueError(f'{name} must be a positive integer, got {value!r}')
    return value


def _affinity_cpu_count():
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return None


def _cgroup_cpu_count():
    quota_period_paths = (
        ('/sys/fs/cgroup/cpu.max', None),
        ('/sys/fs/cgroup/cpu/cpu.cfs_quota_us', '/sys/fs/cgroup/cpu/cpu.cfs_period_us'),
    )
    for quota_path, period_path in quota_period_paths:
        try:
            with open(quota_path) as stream:
                quota_text = stream.read().strip()
            if period_path is None:
                quota_value, period_value = quota_text.split()[:2]
                if quota_value == 'max':
                    continue
            else:
                with open(period_path) as stream:
                    period_value = stream.read().strip()
                quota_value = quota_text
            quota = int(quota_value)
            period = int(period_value)
            if quota > 0 and period > 0:
                return max(1, quota // period)
        except (FileNotFoundError, OSError, ValueError):
            continue
    return None
