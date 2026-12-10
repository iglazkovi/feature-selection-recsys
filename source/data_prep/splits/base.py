import numpy as np
from scipy.sparse import csr_matrix

from source.data_prep.splits.content import stage_features


def warm_mask(events, n_users, min_user_interactions):
    return np.bincount(events['user'].to_numpy(), minlength=n_users) >= min_user_interactions


def popularity_groups(train_events, eval_users):
    popularity = train_events.groupby('item')['user'].nunique()
    liked = train_events.loc[train_events['liked']] if 'liked' in train_events else train_events
    liked = liked.loc[liked['user'].isin(eval_users), ['user', 'item']].drop_duplicates()
    means = liked['item'].map(popularity).groupby(liked['user'], sort=True).mean()
    ordered = means.sort_values(kind='stable').index.to_numpy()
    return dict(zip(('niche', 'median', 'popular'), np.array_split(ordered, 3)))


def build_stage(dataset, train_items, train_events, eval_events, warm_users, config):
    n_users = dataset['n_users']
    train_items = np.sort(np.asarray(train_items))
    columns_of_items = np.searchsorted(train_items, train_events['item'].to_numpy())
    train = csr_matrix(
        (np.ones(len(train_events)), (train_events['user'].to_numpy(), columns_of_items)),
        shape=(n_users, len(train_items)),
    )
    test_users = eval_events['user'].unique()
    train_users = train_events['user'].unique()
    new_users = np.setdiff1d(test_users, train_users).size
    new_items = eval_events['item'].nunique()
    total_users = len(train_users) + new_users
    total_items = len(train_items) + new_items
    eval_events = eval_events[warm_users[eval_events['user'].to_numpy()]]
    eval_items = np.sort(eval_events['item'].unique())
    eval_events = (
        eval_events.assign(item=np.searchsorted(eval_items, eval_events['item'].to_numpy()))
        .sort_values(['item', 'timestamp', 'user'])
        .reset_index(drop=True)
    )
    features, cold_features, names, n_categorical = stage_features(dataset, train_items, eval_items, config)
    return {
        'new_user_fraction': new_users / total_users if total_users else np.nan,
        'new_item_fraction': new_items / total_items if total_items else np.nan,
        'train': train,
        'features': features,
        'cold_item_features': cold_features,
        'eval_events': eval_events[['item', 'user', 'timestamp']],
        'warm_users': warm_users,
        'user_groups': popularity_groups(train_events, eval_events['user'].unique()),
        'feature_names': names,
        'train_items': train_items,
        'eval_items': eval_items,
        'data_description': {
            'users': 'user',
            'items': 'item',
            'n_users': n_users,
            'n_items': len(train_items),
            'n_features': len(names),
            'n_categorical_features': n_categorical,
        },
    }


def describe_stage(stage):
    return (
        f"train items {stage['train'].shape[1]}, interactions {stage['train'].nnz}, "
        f"eval items {stage['cold_item_features'].shape[0]}, eval interactions {len(stage['eval_events'])}, "
        f"warm users {int(stage['warm_users'].sum())}, features {stage['features'].shape[1]}"
    )
