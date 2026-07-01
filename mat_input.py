from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import scipy.io as sio


EXCLUDED_FIELDS = {"RFfreq", "Pav_dbm"}


@dataclass(frozen=True)
class MatFeatureData:
    features: np.ndarray
    field_names: list[str]
    targets: np.ndarray | None


def _extract_struct_fields(struct_obj) -> dict[str, np.ndarray]:
    if isinstance(struct_obj, dict):
        return {
            key: value
            for key, value in struct_obj.items()
            if key not in EXCLUDED_FIELDS
        }

    if not hasattr(struct_obj, "dtype") or struct_obj.dtype is None:
        raise ValueError("Unsupported MATLAB struct format for XTrain.")

    fields: dict[str, np.ndarray] = {}
    for field_name, *_ in struct_obj.dtype.descr:
        if field_name in EXCLUDED_FIELDS:
            continue
        fields[field_name] = struct_obj[field_name][0, 0]
    return fields


def _select_fields(
    field_names: Sequence[str],
    channel_names: Sequence[str] | None,
    channel_indices: Sequence[int] | None,
) -> list[str]:
    if channel_names and channel_indices:
        raise ValueError("Use either channel_names or channel_indices, not both.")

    if channel_names:
        missing = [name for name in channel_names if name not in field_names]
        if missing:
            raise ValueError(f"Requested channel names not found: {missing}")
        return list(channel_names)

    if channel_indices:
        selected: list[str] = []
        for idx in channel_indices:
            if idx < 0 or idx >= len(field_names):
                raise ValueError(
                    f"Channel index {idx} is out of range for {len(field_names)} fields."
                )
            selected.append(field_names[idx])
        return selected

    if len(field_names) < 2:
        raise ValueError("At least two feature fields are required for default selection.")

    return list(field_names[:2])


def load_feature_data(
    mat_path: str | Path,
    *,
    x_key: str = "XTrain",
    y_key: str = "YTrain",
    channel_names: Sequence[str] | None = None,
    channel_indices: Sequence[int] | None = None,
) -> MatFeatureData:
    mat_path = Path(mat_path)
    mat_data = sio.loadmat(mat_path)

    if x_key not in mat_data:
        raise KeyError(f"'{x_key}' not found in {mat_path}.")

    feature_fields = _extract_struct_fields(mat_data[x_key])
    ordered_field_names = list(feature_fields.keys())
    selected_field_names = _select_fields(
        ordered_field_names,
        channel_names=channel_names,
        channel_indices=channel_indices,
    )

    stacked_features = [
        np.expand_dims(np.asarray(feature_fields[field_name]), axis=0)
        for field_name in selected_field_names
    ]
    features = np.concatenate(stacked_features, axis=0).astype(np.float32, copy=False)

    targets = None
    if y_key in mat_data:
        targets = np.asarray(mat_data[y_key], dtype=np.float32)

    return MatFeatureData(
        features=features,
        field_names=selected_field_names,
        targets=targets,
    )
