from importlib import import_module


MODEL_SPECS = {
    "random": ("source.algo.coldstart.random", "RandomRec"),
    "popular": ("source.algo.coldstart.popular", "PopularRec"),
    "itemknn": ("source.algo.coldstart.itemknn", "ItemKNN"),
}


def get_model_class(model_name):
    try:
        module_name, class_name = MODEL_SPECS[model_name]
    except KeyError as error:
        available = ", ".join(sorted(MODEL_SPECS))
        raise ValueError(
            f"Unknown cold-start model '{model_name}'. Available models: {available}."
        ) from error
    return getattr(import_module(module_name), class_name)
