import numpy as np
import pandas as pd

from source.data_prep.splits.base import build_stage, warm_mask

DAY = 86400


def resolve_time(value, first_seen):
    if isinstance(value, (int, float)) and 0 < value < 1:
        return int(np.quantile(first_seen, value))
    return int(pd.Timestamp(value).timestamp())


def to_date(timestamp):
    return str(pd.Timestamp(timestamp, unit='s').date())


def temporal_stage(dataset, first_seen, delta, items_end, train_end, eval_start, eval_end, config):
    events = dataset['events']
    history = events[events['timestamp'] < train_end]
    train_items = first_seen.index[first_seen < items_end].to_numpy()
    train_events = history[history['item'].isin(train_items)]
    eval_items = first_seen.index[(first_seen >= eval_start) & (first_seen < eval_end)]
    eval_events = events[events['item'].isin(eval_items)]
    eval_events = eval_events[eval_events['timestamp'] < eval_events['item'].map(first_seen) + delta]
    warm_users = warm_mask(history, dataset['n_users'], config.get('min_user_interactions', 1))
    return build_stage(dataset, train_items, train_events, eval_events, warm_users, config.get('min_feature_count', 1))


def make_windows(dataset, config):
    if not dataset.get('has_time', True):
        raise ValueError('The temporal split requires interaction timestamps; use the random split for this dataset.')
    events = dataset['events']
    first_seen = events.groupby('item')['timestamp'].min()
    end = events['timestamp'].max()
    delta = int(config['delta_days'] * DAY)
    val_length = int(config['val_days'] * DAY)
    test_length = int(config['test_days'] * DAY)
    step = config.get('step_days')
    t0 = resolve_time(config['t0'], first_seen.to_numpy())

    windows = []
    while len(windows) < config.get('n_windows', 1):
        t1 = t0 + val_length
        t2 = t1 + delta + test_length
        if t2 + delta > end:
            break
        windows.append({
            'bounds': {'T0': to_date(t0), 'T1': to_date(t1), 'T1+delta': to_date(t1 + delta), 'T2': to_date(t2)},
            'validation': temporal_stage(dataset, first_seen, delta, t0, t0, t0, t1, config),
            'test': temporal_stage(dataset, first_seen, delta, t1, t1 + delta, t1 + delta, t2, config),
        })
        t0 = t2 + delta if step is None else t0 + int(step * DAY)
    if not windows:
        raise ValueError(f'No temporal window fits the data: data ends at {to_date(end)}, first T0 is {to_date(resolve_time(config["t0"], first_seen.to_numpy()))}.')
    return windows
