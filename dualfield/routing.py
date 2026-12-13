"""Field-aware routing for Body presence and host stratigraphic supervision."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class UnitSupervisionRoutes:
    """Boolean masks aligned to the input unit-row order."""

    body_inside: np.ndarray
    body_outside: np.ndarray
    host_lithology: np.ndarray


def route_unit_supervision(
    units: pd.DataFrame,
    *,
    body_field: str,
    host_field: str,
    body_class_id: int,
    host_unit_count: int,
) -> UnitSupervisionRoutes:
    """Route unit rows only to the field named by their explicit ``field_name``.

    Body field IDs ``1..K`` mean outside and ``K+1`` means inside. Host field
    IDs ``1..K`` are the configured host units. The numeric IDs are never
    cross-interpreted. Non-empty legacy unit tables without an explicit field
    role are rejected because values such as ID 1 are ambiguous between Body
    outside and Host unit 1.
    """
    if host_unit_count < 1 or body_class_id != host_unit_count + 1:
        raise ValueError("body_class_id must equal host_unit_count + 1")
    n = len(units)
    empty = np.zeros(n, dtype=bool)
    if n == 0:
        return UnitSupervisionRoutes(empty.copy(), empty.copy(), empty.copy())
    if "field_name" not in units.columns:
        raise ValueError(
            "non-empty unit supervision requires explicit field_name; legacy numeric labels alone are ambiguous"
        )
    if "unit_id" not in units.columns:
        raise ValueError("unit supervision requires unit_id")
    roles = units.field_name
    if roles.isna().any() or roles.astype(str).str.strip().eq("").any():
        raise ValueError("unit supervision field_name must be explicit for every row")
    unknown = sorted(set(roles.astype(str)) - {body_field, host_field})
    if unknown:
        raise ValueError(f"unit supervision has unrecognized field_name values: {unknown}")
    values = pd.to_numeric(units.unit_id, errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(values).all() or not np.equal(values, np.floor(values)).all():
        raise ValueError("unit_id values must be finite integers")
    labels = values.astype(np.int64)
    role_values = roles.astype(str).to_numpy()
    body_rows = role_values == body_field
    host_rows = role_values == host_field
    if np.any(body_rows & ((labels < 1) | (labels > body_class_id))):
        raise ValueError(f"Body-field unit_id values must lie in 1..{body_class_id}")
    if np.any(host_rows & ((labels < 1) | (labels > host_unit_count))):
        raise ValueError(f"Host-field unit_id values must lie in 1..{host_unit_count}")
    return UnitSupervisionRoutes(
        body_inside=body_rows & (labels == body_class_id),
        body_outside=body_rows & (labels != body_class_id),
        host_lithology=host_rows,
    )
