import argparse
from pathlib import Path
import sys

import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from lightning_unet.data.datamodule import ERA5DataModule
from lightning_unet.modules.forecast import LitUNetForecaster
from lightning_unet.utils.config import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a U-Net for ERA5 daily forecasting.")
    parser.add_argument(
        "--config",
        type=str,
        default=str(Path("configs") / "train_unet.yaml"),
        help="Path to the YAML config file.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)

    pl.seed_everything(config["seed"], workers=True)

    model_config = dict(config["model"])
    model_config["in_channels"] = len(config["data"]["input_variables"]) * config["data"]["history_days"]
    model_config["out_channels"] = len(config["data"]["target_variables"])

    datamodule = ERA5DataModule(**config["data"])
    model = LitUNetForecaster(**model_config)

    logger = WandbLogger(
        project=config["logging"]["project"],
        name=config["logging"]["run_name"],
        save_dir=config["logging"]["save_dir"],
        log_model=False,
        mode=config["logging"].get("mode", "online"),
    )
    logger.experiment.config.update(config)

    checkpoint_callback = ModelCheckpoint(**config["checkpoint"])

    trainer = pl.Trainer(
        logger=logger,
        callbacks=[checkpoint_callback],
        **config["trainer"],
    )
    trainer.fit(model=model, datamodule=datamodule)


if __name__ == "__main__":
    main()
