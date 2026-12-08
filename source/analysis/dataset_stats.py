import numpy as np


def dataset_statistics(events):
    users = events['user'].value_counts()
    items = events['item'].value_counts()
    return {
        'n_users': len(users),
        'n_items': len(items),
        'n_interactions': len(events),
        'interaction_density': len(events) / (len(users) * len(items)) if len(events) else np.nan,
        'mean_interactions_per_user': users.mean(),
        'median_interactions_per_user': users.median(),
        'mean_interactions_per_item': items.mean(),
        'median_interactions_per_item': items.median(),
    }
