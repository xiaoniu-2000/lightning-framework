from __future__ import annotations

import pytorch_lightning as pl
import torch
import torch.nn.functional as F

from lightning_unet.models.unet import UNet


class LitUNetForecaster(pl.LightningModule):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        base_channels: int = 32,
        bilinear: bool = False,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()
        self.model = UNet(
            in_channels=in_channels,
            out_channels=out_channels,
            base_channels=base_channels,
            bilinear=bilinear,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def _shared_step(self, batch: tuple[torch.Tensor, torch.Tensor], stage: str) -> torch.Tensor:
        inputs, targets = batch
        predictions = self(inputs)

        mse = F.mse_loss(predictions, targets)
        mae = F.l1_loss(predictions, targets)
        rmse = torch.sqrt(mse)

        self.log(f"{stage}_loss", mse, prog_bar=True, on_step=False, on_epoch=True, batch_size=inputs.size(0))
        self.log(f"{stage}_mae", mae, prog_bar=True, on_step=False, on_epoch=True, batch_size=inputs.size(0))
        self.log(f"{stage}_rmse", rmse, prog_bar=True, on_step=False, on_epoch=True, batch_size=inputs.size(0))
        return mse

    def training_step(self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> torch.Tensor:
        return self._shared_step(batch, stage="train")

    def validation_step(self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> torch.Tensor:
        return self._shared_step(batch, stage="val")

    def configure_optimizers(self) -> torch.optim.Optimizer:
        return torch.optim.Adam(
            self.parameters(),
            lr=self.hparams.learning_rate,
            weight_decay=self.hparams.weight_decay,
        )
