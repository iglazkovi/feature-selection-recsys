from importlib import import_module

TIME_SPLITS = {
    'all_remaining': ('source.time_splits.all_remaining', 'AllRemaining'),
    'next_one': ('source.time_splits.next_one', 'NextOne'),
    'fixed_holdout': ('source.time_splits.fixed_holdout', 'FixedHoldout'),
}


def get_time_split_class(name):
    if name not in TIME_SPLITS:
        raise ValueError(f"Unknown time split '{name}'. Available time splits: {', '.join(sorted(TIME_SPLITS))}.")
    module_name, class_name = TIME_SPLITS[name]
    return getattr(import_module(module_name), class_name)
