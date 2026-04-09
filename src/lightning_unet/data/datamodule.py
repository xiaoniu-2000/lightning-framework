from __future__ import annotations

import pytorch_lightning as pl
from torch.utils.data import DataLoader

from lightning_unet.data.era5 import ERA5DailyDataset


class ERA5DataModule(pl.LightningDataModule):
    def __init__(
        self,
        data_dir: str,
        input_variables: list[str],
        target_variables: list[str],
        history_days: int,
        lead_days: int = 1,
        file_pattern: str = "*.nc",
        train_split: float = 0.7,
        val_split: float = 0.2,
        batch_size: int = 4,
        num_workers: int = 0,
        pin_memory: bool = True,
        normalization: dict | None = None,
    ) -> None:
        super().__init__()
        self.data_dir = data_dir
        self.input_variables = input_variables
        self.target_variables = target_variables
        self.history_days = history_days
        self.lead_days = lead_days
        self.file_pattern = file_pattern
        self.train_split = train_split
        self.val_split = val_split
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.normalization = normalization or {}

    def setup(self, stage: str | None = None) -> None:
        train_end = self.train_split
        val_end = self.train_split + self.val_split

        self.train_dataset = ERA5DailyDataset(
            data_dir=self.data_dir,
            input_variables=self.input_variables,
            target_variables=self.target_variables,
            history_days=self.history_days,
            lead_days=self.lead_days,
            file_pattern=self.file_pattern,
            split="train",
            split_range=(0.0, train_end),
            normalization=self.normalization,
        )
        self.val_dataset = ERA5DailyDataset(
            data_dir=self.data_dir,
            input_variables=self.input_variables,
            target_variables=self.target_variables,
            history_days=self.history_days,
            lead_days=self.lead_days,
            file_pattern=self.file_pattern,
            split="val",
            split_range=(train_end, val_end),
            normalization=self.normalization,
        )

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
        )
