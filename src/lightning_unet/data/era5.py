from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import xarray as xr
from torch.utils.data import Dataset


class ERA5DailyDataset(Dataset):
    def __init__(
        self,
        data_dir: str,
        input_variables: list[str],
        target_variables: list[str],
        history_days: int,
        lead_days: int = 1,
        file_pattern: str = "*.nc",
        split: str = "train",
        split_range: tuple[float, float] = (0.0, 0.7),
        normalization: dict | None = None,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.input_variables = input_variables
        self.target_variables = target_variables
        self.history_days = history_days
        self.lead_days = lead_days
        self.split = split
        self.normalization = normalization or {}

        self.files = sorted(self.data_dir.glob(file_pattern))
        if not self.files:
            raise FileNotFoundError(f"No NetCDF files matched pattern '{file_pattern}' in '{self.data_dir}'.")

        self.sample_indices = self._build_sample_indices()
        self.sample_indices = self._slice_indices(self.sample_indices, split_range)
        if not self.sample_indices:
            raise ValueError(f"No samples available for split '{split}'. Check file count and split settings.")

    def __len__(self) -> int:
        return len(self.sample_indices)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        start_idx = self.sample_indices[index]
        input_files = self.files[start_idx : start_idx + self.history_days]
        target_idx = start_idx + self.history_days - 1 + self.lead_days
        target_file = self.files[target_idx]

        input_tensors = [self._load_variables(file_path, self.input_variables) for file_path in input_files]
        target_tensor = self._load_variables(target_file, self.target_variables)

        inputs = np.concatenate(input_tensors, axis=0)
        targets = target_tensor

        return torch.from_numpy(inputs).float(), torch.from_numpy(targets).float()

    def _build_sample_indices(self) -> list[int]:
        max_start = len(self.files) - self.history_days - self.lead_days + 1
        if max_start <= 0:
            raise ValueError("Not enough files to construct ERA5 samples with the given history_days and lead_days.")
        return list(range(max_start))

    def _slice_indices(self, indices: list[int], split_range: tuple[float, float]) -> list[int]:
        start_ratio, end_ratio = split_range
        start = int(len(indices) * start_ratio)
        end = int(len(indices) * end_ratio)
        return indices[start:end]

    def _load_variables(self, file_path: Path, variable_names: list[str]) -> np.ndarray:
        with xr.open_dataset(file_path) as dataset:
            arrays = []
            for variable_name in variable_names:
                if variable_name not in dataset:
                    raise KeyError(f"Variable '{variable_name}' not found in '{file_path}'.")

                data_array = dataset[variable_name]
                data_array = self._select_time_if_needed(data_array)
                data_array = self._transpose_spatial_dims(data_array)

                values = data_array.values.astype(np.float32)
                values = np.nan_to_num(values, nan=0.0)
                values = self._normalize(values, variable_name)
                arrays.append(values[None, ...])

        return np.concatenate(arrays, axis=0)

    def _select_time_if_needed(self, data_array: xr.DataArray) -> xr.DataArray:
        if "time" in data_array.dims:
            data_array = data_array.isel(time=0)
        return data_array

    def _transpose_spatial_dims(self, data_array: xr.DataArray) -> xr.DataArray:
        lat_dim = self._find_first_existing_dim(data_array.dims, ["lat", "latitude"])
        lon_dim = self._find_first_existing_dim(data_array.dims, ["lon", "longitude"])
        if lat_dim is None or lon_dim is None:
            raise ValueError(
                f"Expected latitude/longitude dims in variable '{data_array.name}', got dims={data_array.dims}."
            )
        return data_array.transpose(lat_dim, lon_dim)

    def _find_first_existing_dim(self, dims: tuple[str, ...], candidates: list[str]) -> str | None:
        for candidate in candidates:
            if candidate in dims:
                return candidate
        return None

    def _normalize(self, values: np.ndarray, variable_name: str) -> np.ndarray:
        stats = self.normalization.get(variable_name)
        if not stats:
            return values

        mean = float(stats.get("mean", 0.0))
        std = float(stats.get("std", 1.0))
        std = std if std > 0 else 1.0
        return (values - mean) / std
