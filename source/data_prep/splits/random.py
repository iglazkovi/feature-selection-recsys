import numpy as np

from source.data_prep.splits.base import build_stage, warm_mask


def random_stage(dataset, train_items, eval_items, config):
    events = dataset['events']
    train_events = events[events['item'].isin(train_items)]
    eval_events = events[events['item'].isin(eval_items)]
    warm_users = warm_mask(train_events, dataset['n_users'], config.get('min_user_interactions', 1))
    return build_stage(dataset, train_items, train_events, eval_events, warm_users, config.get('min_feature_count', 1))


def make_windows(dataset, config):
    rng = np.random.default_rng(config.get('seed', 2024))
    n_items = dataset['n_items']
    n_val = int(round(config['val_fraction'] * n_items))
    n_test = int(round(config['test_fraction'] * n_items))
    n_windows = config.get('n_windows', 1)
    if n_windows * n_test > n_items - n_val:
        raise ValueError('Disjoint test parts do not fit: decrease n_windows or test_fraction.')

    permutation = rng.permutation(n_items)
    windows = []
    for window in range(n_windows):
        test_items = permutation[window * n_test:(window + 1) * n_test]
        rest = rng.permutation(np.setdiff1d(np.arange(n_items), test_items))
        val_items, train_items = rest[:n_val], rest[n_val:]
        windows.append({
            'bounds': {'window': window},
            'validation': random_stage(dataset, train_items, val_items, config),
            'test': random_stage(dataset, np.concatenate([train_items, val_items]), test_items, config),
        })
    return windows
