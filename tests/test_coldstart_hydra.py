from omegaconf import OmegaConf

from scripts.coldstart_hydra import config_to_namespace


def test_config_to_namespace_preserves_scalars_and_lists():
    cfg = OmegaConf.create(
        {
            "exp_name": "smoke",
            "models": ["random", "popular"],
            "dataset": "ml-1m",
            "percentiles": [0.1],
            "topn": 10,
            "seed": 2024,
        }
    )

    namespace = config_to_namespace(cfg)

    assert namespace.exp_name == "smoke"
    assert namespace.models == ["random", "popular"]
    assert namespace.dataset == "ml-1m"
    assert namespace.percentiles == [0.1]
    assert namespace.topn == 10
    assert namespace.seed == 2024
