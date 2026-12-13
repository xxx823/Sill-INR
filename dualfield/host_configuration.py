"""Geology-facing configuration for host stratigraphic units and contacts."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def validate_host_configuration(config: dict[str, Any]) -> dict[str, Any]:
    """Validate mapped host units, relative order, contact IDs, and scalar codes.

    ``scalar_code`` is an internal decoder coordinate.  It is not a geological
    age, measured stratigraphic height, or value that must be supplied by a
    geologist.
    """
    if not isinstance(config, dict) or config.get("version") != 1:
        raise ValueError("host configuration must be a version-1 object")
    units = config.get("host_units")
    interfaces = config.get("interfaces")
    if not isinstance(units, list) or not units:
        raise ValueError("host_units must contain at least one mapped host-rock unit")
    if not isinstance(interfaces, list) or len(interfaces) != len(units) - 1:
        raise ValueError("K host units require exactly K-1 adjacent stratigraphic contacts")
    unit_ids, orders = [], []
    for row in units:
        if not isinstance(row, dict) or not row.get("name"):
            raise ValueError("each host unit requires a geology-readable name")
        uid = row.get("unit_id")
        order = row.get("relative_order")
        if isinstance(uid, bool) or not isinstance(uid, int) or uid < 1:
            raise ValueError("host unit IDs must be positive integers")
        if isinstance(order, bool) or not isinstance(order, int):
            raise ValueError("relative_order must be an integer stratigraphic rank")
        unit_ids.append(uid)
        orders.append(order)
    if unit_ids != list(range(1, len(units) + 1)):
        raise ValueError("host unit IDs must be contiguous in decoder order, starting at 1")
    if orders != list(range(1, len(units) + 1)):
        raise ValueError("host units must be listed from older/lower to younger/upper in relative order")
    interface_ids, codes = [], []
    for i, row in enumerate(interfaces, start=1):
        if not isinstance(row, dict) or not row.get("interface_id"):
            raise ValueError("each contact requires an interface_id")
        if row.get("older_unit_id") != i or row.get("younger_unit_id") != i + 1:
            raise ValueError("each interface must separate adjacent older and younger host units")
        if row.get("relative_order") != i:
            raise ValueError("interface relative_order must follow the listed host units")
        interface_ids.append(str(row["interface_id"]))
        try:
            codes.append(float(row["scalar_code"]))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("every interface requires an internal scalar_code") from exc
    if len(set(interface_ids)) != len(interface_ids):
        raise ValueError("interface_id values must be unique")
    if not np.isfinite(codes).all() or (len(codes) > 1 and not np.all(np.diff(codes) > 0)):
        raise ValueError("internal interface scalar codes must be finite and strictly increasing")
    body = config.get("body", {})
    if body.get("class_id") != len(units) + 1 or not body.get("name"):
        raise ValueError("Body class must follow the K host classes and have a geological name")
    fields = config.get("fields", {})
    if not fields.get("host") or not fields.get("body") or fields["host"] == fields["body"]:
        raise ValueError("host and intrusion-body scalar field names must be defined separately")
    inputs = config.get("input", {})
    bounds = np.asarray(inputs.get("coordinate_bounds"), dtype=float)
    if bounds.shape != (3, 2) or not np.isfinite(bounds).all() or np.any(bounds[:, 1] <= bounds[:, 0]):
        raise ValueError("input.coordinate_bounds must contain three finite increasing physical ranges")
    if inputs.get("orientation_frame") not in {"network", "physical"}:
        raise ValueError("orientation_frame must be network or physical")
    result = dict(config)
    result["host_unit_count"] = len(units)
    result["body_class_id"] = len(units) + 1
    result["interface_ids"] = interface_ids
    result["interface_scalar_codes"] = codes
    result["interface_target_to_id"] = {float(x["scalar_code"]): str(x["interface_id"]) for x in interfaces}
    return result


def load_host_configuration(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as stream:
        config = json.load(stream)
    checked = validate_host_configuration(config)
    checked["config_path"] = str(path)
    return checked
