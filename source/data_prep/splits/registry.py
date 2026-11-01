from importlib import import_module

SPLITS = {
    'temporal': 'source.data_prep.splits.temporal',
    'random': 'source.data_prep.splits.random',
}


def make_windows(name, dataset, config):
    if name not in SPLITS:
        raise ValueError(f"Unknown split '{name}'. Available splits: {', '.join(sorted(SPLITS))}.")
    return import_module(SPLITS[name]).make_windows(dataset, config)
