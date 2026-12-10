import numpy as np
from scipy.spatial.distance import jensenshannon

from source.analysis.selected_features import feature_type


def document_frequency(features):
    return np.asarray(features.getnnz(axis=0), dtype=np.float64)


def feature_shift(dataset, stage, top=10):
    train = dataset['features'][stage['train_items']]
    cold = dataset['features'][stage['eval_items']]
    train_df, cold_df = document_frequency(train), document_frequency(cold)
    in_train, in_cold = train_df > 0, cold_df > 0
    cold_only = in_cold & ~in_train
    cold_only_per_item = np.asarray(cold[:, np.flatnonzero(cold_only)].getnnz(axis=1)).ravel() if cold.shape[0] else np.zeros(0)
    union = in_train | in_cold
    divergence = (
        float(jensenshannon(train_df[union] / train_df[union].sum(), cold_df[union] / cold_df[union].sum(), base=2))
        if train_df.sum() and cold_df.sum() else np.nan
    )
    stage_cold = stage['cold_item_features']
    order = np.argsort(-cold_df * cold_only)[:top]
    return {
        'new_user_fraction': stage['new_user_fraction'],
        'new_item_fraction': stage['new_item_fraction'],
        'feature_scope': 'categorical',
        'train_test_feature_overlap': (in_train & in_cold).sum() / in_cold.sum() if in_cold.any() else np.nan,
        'train_items': int(train.shape[0]),
        'cold_items': int(cold.shape[0]),
        'features_in_train': int(in_train.sum()),
        'features_in_cold': int(in_cold.sum()),
        'features_shared': int((in_train & in_cold).sum()),
        'features_train_only': int((in_train & ~in_cold).sum()),
        'features_cold_only': int(cold_only.sum()),
        'cold_items_with_cold_only_feature': float(np.mean(cold_only_per_item > 0)) if cold.shape[0] else np.nan,
        'cold_items_without_features_raw': float(np.mean(cold.getnnz(axis=1) == 0)) if cold.shape[0] else np.nan,
        'cold_items_without_features_kept': float(np.mean(stage_cold.getnnz(axis=1) == 0)) if stage_cold.shape[0] else np.nan,
        'train_features_per_item': float(train.getnnz(axis=1).mean()) if train.shape[0] else np.nan,
        'cold_features_per_item': float(cold.getnnz(axis=1).mean()) if cold.shape[0] else np.nan,
        'js_divergence': divergence,
        'top_cold_only_features': '; '.join(
            f'{dataset["vocab"][index]} ({int(cold_df[index])})' for index in order if cold_only[index]
        ),
        'cold_only_feature_types': '; '.join(
            sorted({feature_type(label) for label in dataset['vocab'][cold_only]})
        ),
    }


def window_feature_shift(dataset, windows):
    rows = []
    for window_id, window in enumerate(windows):
        for stage_name in ['validation', 'test']:
            rows.append({'window': window_id, 'stage': stage_name, **window['bounds'], **feature_shift(dataset, window[stage_name])})
    return rows
