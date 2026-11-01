import numpy as np
from scipy.sparse import csr_matrix


def warm_mask(events, n_users, min_user_interactions):
    return np.bincount(events['user'].to_numpy(), minlength=n_users) >= min_user_interactions


def build_stage(dataset, train_items, train_events, eval_events, warm_users, min_feature_count):
    n_users = dataset['n_users']
    train_items = np.sort(np.asarray(train_items))
    columns_of_items = np.searchsorted(train_items, train_events['item'].to_numpy())
    train = csr_matrix(
        (np.ones(len(train_events)), (train_events['user'].to_numpy(), columns_of_items)),
        shape=(n_users, len(train_items)),
    )
    item_features = dataset['features'][train_items]
    columns = np.flatnonzero(np.asarray((item_features != 0).sum(axis=0)).ravel() >= min_feature_count)

    eval_events = eval_events[warm_users[eval_events['user'].to_numpy()]]
    eval_items = np.sort(eval_events['item'].unique())
    eval_events = (
        eval_events.assign(item=np.searchsorted(eval_items, eval_events['item'].to_numpy()))
        .sort_values(['item', 'timestamp', 'user'])
        .reset_index(drop=True)
    )
    return {
        'train': train,
        'features': item_features[:, columns],
        'cold_item_features': dataset['features'][eval_items][:, columns],
        'eval_events': eval_events[['item', 'user', 'timestamp']],
        'warm_users': warm_users,
        'feature_names': dataset['vocab'][columns],
        'train_items': train_items,
        'eval_items': eval_items,
        'data_description': {
            'users': 'user',
            'items': 'item',
            'n_users': n_users,
            'n_items': len(train_items),
            'n_features': len(columns),
        },
    }


def describe_stage(stage):
    return (
        f"train items {stage['train'].shape[1]}, interactions {stage['train'].nnz}, "
        f"eval items {stage['cold_item_features'].shape[0]}, eval interactions {len(stage['eval_events'])}, "
        f"warm users {int(stage['warm_users'].sum())}, features {stage['features'].shape[1]}"
    )
