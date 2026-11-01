import itertools
import random


def random_grid(params, n=60, rng=None):
    if not isinstance(n, int):
        raise TypeError(f'n must be an integer, not {type(n)}')
    if n < 0:
        raise ValueError('n should be >= 0')
    if not params:
        return [()], tuple()

    rng = rng or random
    param_names = tuple(params.keys())
    candidates = list(itertools.product(*(tuple(values) for values in params.values())))
    n = min(n if n > 0 else len(candidates), len(candidates))
    if n < len(candidates):
        candidates = rng.sample(candidates, n)
    return candidates, param_names


def suggest_categorical_params(trial, params):
    return {
        name: trial.suggest_categorical(name, list(values))
        for name, values in params.items()
    }


def split_grid_config(config, param_names_model, param_names_selection):
    model_config = {
        name: config[name] for name in param_names_model
    }
    selection_config = {
        name: config[name] for name in param_names_selection
    }
    return model_config, selection_config
