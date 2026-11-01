import argparse
import sys
from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf


def config_to_namespace(cfg: DictConfig) -> argparse.Namespace:
    config = OmegaConf.to_container(cfg, resolve=True)
    return argparse.Namespace(**config)


def run_coldstart(namespace: argparse.Namespace) -> None:
    scripts_dir = Path(__file__).resolve().parent
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))

    import libcontext
    import coldstart

    coldstart.main(namespace)


@hydra.main(version_base=None, config_path="configs/experiments", config_name="coldstart")
def main(cfg: DictConfig) -> None:
    run_coldstart(config_to_namespace(cfg))


if __name__ == "__main__":
    main()
