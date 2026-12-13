"""Adapters from conventional contact, attitude, and lithology interval tables."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


NORMAL_COLUMNS = ["normal_x", "normal_y", "normal_z"]
COORD_COLUMNS = ["x", "y", "z"]
PHYSICAL_COLUMNS = ["x_physical", "y_physical", "z_physical"]


@dataclass
class PreparedObservations:
    observations: pd.DataFrame
    contacts: pd.DataFrame
    units: pd.DataFrame
    orientations: pd.DataFrame


def physical_normals_to_network(normals: np.ndarray, coordinate_bounds: np.ndarray) -> np.ndarray:
    """Transform physical-coordinate covectors by the normalization chain rule.

    With ``x_net = 2 (x_phys-lower)/(upper-lower)-1``, the scalar gradient in
    network coordinates is proportional to ``gradient_phys * (upper-lower)/2``.
    Normalize direction vectors only after applying this anisotropic scaling.
    """
    n = np.asarray(normals, dtype=float)
    bounds = np.asarray(coordinate_bounds, dtype=float)
    if n.ndim != 2 or n.shape[1] != 3 or bounds.shape != (3, 2):
        raise ValueError("normals must be n-by-3 and coordinate_bounds 3-by-2")
    transformed = n * ((bounds[:, 1] - bounds[:, 0]) / 2.0)[None, :]
    lengths = np.linalg.norm(transformed, axis=1, keepdims=True)
    valid = np.isfinite(transformed).all(axis=1, keepdims=True) & (lengths > 1e-12)
    return np.divide(transformed, lengths, out=np.full_like(transformed, np.nan), where=valid)


def _normalise_coordinates(frame: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    result = frame.copy()
    bounds = np.asarray(config["input"]["coordinate_bounds"], dtype=float)
    if not set(COORD_COLUMNS).issubset(result.columns):
        if not set(PHYSICAL_COLUMNS).issubset(result.columns):
            raise ValueError("observations need normalized x/y/z or physical x_physical/y_physical/z_physical")
        physical = result[PHYSICAL_COLUMNS].to_numpy(dtype=float)
        result[COORD_COLUMNS] = 2.0 * (physical - bounds[:, 0]) / (bounds[:, 1] - bounds[:, 0]) - 1.0
    elif set(PHYSICAL_COLUMNS).issubset(result.columns):
        # Existing normalized coordinates remain authoritative for historical P4/P5 rows.
        pass
    xyz = result[COORD_COLUMNS].to_numpy(dtype=float)
    if not np.isfinite(xyz).all() or np.max(np.abs(xyz), initial=0.0) > 1.0001:
        raise ValueError("network coordinates must be finite and normalized to [-1,1]")
    return result


def _prepare_normals(frame: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    result = frame.copy()
    for col in NORMAL_COLUMNS:
        if col not in result:
            result[col] = np.nan
    values = result[NORMAL_COLUMNS].to_numpy(dtype=float)
    finite = np.isfinite(values).all(axis=1)
    if config["input"].get("orientation_frame") == "physical":
        bounds = np.asarray(config["input"]["coordinate_bounds"], dtype=float)
        values[finite] = physical_normals_to_network(values[finite], bounds)
    lengths = np.linalg.norm(values, axis=1)
    valid = finite & np.isfinite(lengths) & (lengths > 1e-12)
    # Preserve network-frame inputs byte-for-byte in floating representation:
    # the normal-alignment loss normalizes them at use time. Physical-frame
    # vectors are normalized by physical_normals_to_network after chain rule.
    # Missing directions remain NaN; no replacement vector is ever inserted.
    values[~valid] = np.nan
    result[NORMAL_COLUMNS] = values
    return result


def _interface_name(target: float, config: dict[str, Any]) -> str:
    mapping = config["interface_target_to_id"]
    for code, interface_id in mapping.items():
        if np.isclose(float(target), float(code), rtol=0.0, atol=1e-8):
            return interface_id
    raise ValueError(f"contact target {target:g} has no configured stratigraphic interface")


def prepare_observations(frame: pd.DataFrame, config: dict[str, Any]) -> PreparedObservations:
    """Normalize a mixed table while retaining contacts without attitude data.

    Supported records are: interface contacts (directions optional), standalone
    attitudes, legacy unit-domain rows, and lithology interval/midpoint rows.
    """
    config = config if "host_unit_count" in config else __import__(
        "work.sill_complex.SILL_P6.host_configuration", fromlist=["validate_host_configuration"]
    ).validate_host_configuration(config)
    required = {"observation_type"}
    if not required.issubset(frame.columns):
        raise ValueError(f"observation table is missing required columns: {sorted(required - set(frame.columns))}")
    frame = frame.copy()
    if "split" not in frame:
        frame["split"] = "train"
    if "source_id" not in frame:
        frame["source_id"] = frame["well_id"].astype(str) if "well_id" in frame else ""
    if not frame["split"].isin(["train", "holdout"]).all():
        raise ValueError("split must be train or holdout")
    result = _prepare_normals(_normalise_coordinates(frame, config), config)
    result = result.copy()
    result["field_name"] = result.get("field_name", pd.Series(index=result.index, dtype=object))
    aliases = config.get("input", {}).get("field_aliases", {})
    result["field_name"] = result["field_name"].replace(aliases)
    role_column = result.get("contact_role", result.get("orientation_field", pd.Series(index=result.index, dtype=object)))
    inferred = role_column.replace(aliases)
    result["field_name"] = result["field_name"].where(result["field_name"].notna(), inferred)
    body_field, host_field = config["fields"]["body"], config["fields"]["host"]
    k, body_id = config["host_unit_count"], config["body_class_id"]

    # Expand geological lithology intervals into their compatible field roles.
    interval_mask = result.observation_type.astype(str).isin({"interval", "lithology_interval", "midpoint"})
    intervals = result.loc[interval_mask].copy()
    if len(intervals):
        additions = []
        for _, row in intervals.iterrows():
            raw_id = row.get("unit_id", np.nan)
            role = str(row.get("lithology_role", "")).strip().lower()
            mapping = config.get("input", {}).get("lithology_class_mapping", {})
            lithology_value = row.get("lithology_class", row.get("lithology_code", row.get("lithology", None)))
            mapped = mapping.get(str(lithology_value), mapping.get(lithology_value)) if lithology_value is not None else None
            if isinstance(mapped, dict):
                role = role or str(mapped.get("role", mapped.get("lithology_role", ""))).strip().lower()
                if pd.isna(raw_id) and "unit_id" in mapped:
                    raw_id = mapped["unit_id"]
            elif isinstance(mapped, (int, np.integer)) and pd.isna(raw_id):
                raw_id = int(mapped)
            is_body = role in {"body", "intrusion", "sill", "igneous_body"} or (
                pd.notna(raw_id) and int(raw_id) == body_id
            )
            if is_body:
                body_label = body_id
                host_label = None
            else:
                if pd.isna(raw_id) or int(raw_id) not in range(1, k + 1):
                    raise ValueError("host lithology intervals require unit_id in configured host-unit IDs")
                host_label = int(raw_id)
                body_label = 1  # binary Body-field role: outside the intrusion
            body_row = row.copy()
            body_row.update({"observation_type": "unit", "field_name": body_field, "unit_id": body_label})
            additions.append(body_row)
            if host_label is not None:
                host_row = row.copy()
                host_row.update({"observation_type": "unit", "field_name": host_field, "unit_id": host_label})
                additions.append(host_row)
        result = result.loc[~interval_mask].copy()
        result = pd.concat([result, pd.DataFrame(additions)], ignore_index=True)

    # Map legacy contact targets to the configured geological contact names.
    contact_mask = result.observation_type.eq("interface")
    if contact_mask.any():
        if "target" not in result:
            result["target"] = np.nan
        if "interface_id" not in result:
            result["interface_id"] = ""
        if "field_name" not in result:
            raise ValueError("interface observations require a mapped contact_role or field_name")
        interface_codes = {
            str(item["interface_id"]): float(item["scalar_code"])
            for item in config.get("interfaces", [])
        }
        aliases_for_interfaces = config.get("input", {}).get("interface_aliases", {})
        interface_codes.update({str(alias): interface_codes[str(ident)] for alias, ident in aliases_for_interfaces.items()})
        for index in result.index[contact_mask]:
            field = result.at[index, "field_name"]
            if field == host_field:
                raw_id = str(result.at[index, "interface_id"]).strip()
                raw_id = aliases_for_interfaces.get(raw_id, raw_id)
                target = pd.to_numeric(pd.Series([result.at[index, "target"]]), errors="coerce").iloc[0]
                if raw_id in interface_codes:
                    code = interface_codes[raw_id]
                    if np.isfinite(target) and not np.isclose(float(target), code, rtol=0.0, atol=1e-8):
                        raise ValueError(f"configured interface {raw_id!r} conflicts with its internal scalar code")
                    result.at[index, "interface_id"] = raw_id
                    result.at[index, "target"] = code
                elif np.isfinite(target):
                    interface_id = _interface_name(float(target), config)
                    result.at[index, "interface_id"] = interface_id
                    result.at[index, "target"] = interface_codes[interface_id]
                else:
                    raise ValueError("host contact rows need a configured interface name; scalar codes are filled from config")
            elif field == body_field:
                body_contact_id = str(config.get("body", {}).get("contact_id", "body_boundary"))
                result.at[index, "interface_id"] = body_contact_id
                target = pd.to_numeric(pd.Series([result.at[index, "target"]]), errors="coerce").iloc[0]
                result.at[index, "target"] = 0.0 if not np.isfinite(target) else float(target)

    # Standalone attitude rows use field_name to identify which continuous field
    # their measured planar direction constrains.
    orientation_mask = result.observation_type.eq("orientation")
    contact_rows = result.loc[contact_mask].copy()
    standalone = result.loc[orientation_mask].copy()
    valid_normals = np.isfinite(result[NORMAL_COLUMNS].to_numpy(dtype=float)).all(axis=1)
    direction_rows = result.loc[contact_mask | orientation_mask].copy()
    direction_rows = direction_rows.loc[
        np.isfinite(direction_rows[NORMAL_COLUMNS].to_numpy(dtype=float)).all(axis=1)
        & (np.linalg.norm(direction_rows[NORMAL_COLUMNS].to_numpy(dtype=float), axis=1) > 1e-12)
    ].copy()
    if len(direction_rows):
        if not direction_rows.field_name.isin([body_field, host_field]).all():
            raise ValueError("direction observations must name the Body or host structural field")
    # Contact table excludes stand-alone attitudes, but retains contacts whose
    # direction is absent. Unit rows include both legacy unit and expanded interval rows.
    contacts = result.loc[contact_mask].copy().reset_index(drop=True)
    units = result.loc[result.observation_type.eq("unit")].copy().reset_index(drop=True)
    orientations = direction_rows.reset_index(drop=True)
    return PreparedObservations(result.reset_index(drop=True), contacts, units, orientations)


def validate_prepared_observations(
    prepared: PreparedObservations, config: dict[str, Any], *, require_unit_supervision: bool = True
) -> dict[str, Any]:
    """Validate geological labels with separate Body-presence and host-unit rules."""
    config = config if "host_unit_count" in config else __import__(
        "work.sill_complex.SILL_P6.host_configuration", fromlist=["validate_host_configuration"]
    ).validate_host_configuration(config)
    train = prepared.observations.loc[prepared.observations.split.eq("train")]
    contacts = train.loc[train.observation_type.eq("interface")]
    if contacts.empty:
        raise ValueError("at least one training geological contact is required")
    body_field, host_field = config["fields"]["body"], config["fields"]["host"]
    body_contacts = contacts.loc[contacts.field_name.eq(body_field)]
    host_contacts = contacts.loc[contacts.field_name.eq(host_field)]
    if body_contacts.empty:
        raise ValueError("training data need contacts bounding the intrusion body")
    expected = set(config["interface_ids"])
    actual = set(host_contacts.interface_id.astype(str))
    if config["host_unit_count"] > 1 and actual != expected:
        raise ValueError(f"host contact groups differ from configured stratigraphic interfaces: {actual}")
    for field, subset in ((body_field, body_contacts), (host_field, host_contacts)):
        for col in COORD_COLUMNS + ["target"]:
            values = subset[col].to_numpy(dtype=float)
            if not np.isfinite(values).all():
                raise ValueError(f"{field} contact {col} values must be finite")
    direction = prepared.orientations.loc[prepared.orientations.split.eq("train")]
    if len(direction) and not np.isfinite(direction[NORMAL_COLUMNS].to_numpy(dtype=float)).all():
        raise ValueError("retained attitude vectors must be finite")
    units = train.loc[train.observation_type.eq("unit")]
    host_ids = set(pd.to_numeric(units.loc[units.field_name.eq(host_field), "unit_id"], errors="coerce").dropna().astype(int))
    body_ids = set(pd.to_numeric(units.loc[units.field_name.eq(body_field), "unit_id"], errors="coerce").dropna().astype(int))
    if require_unit_supervision:
        required_host = set(range(1, config["host_unit_count"] + 1))
        if host_ids != required_host:
            raise ValueError(f"host unit observations must represent configured units: {host_ids} != {required_host}")
        required_body_presence = {1, config["body_class_id"]}
        if not required_body_presence.issubset(body_ids):
            raise ValueError(f"Body field needs outside/inside observations labelled {sorted(required_body_presence)}")
        if not body_ids.issubset(set(range(1, config["body_class_id"] + 1))):
            raise ValueError("Body-field labels must be valid lithology IDs; the loss reduces them to inside/outside")
    source_split = prepared.observations.loc[
        prepared.observations.source_id.notna() & prepared.observations.source_id.astype(str).ne("")
    ].groupby("source_id").split.nunique()
    if (source_split > 1).any():
        raise ValueError("a whole-well or whole-profile source crosses the train/holdout split")
    return {
        "training_contacts": int(len(contacts)),
        "training_attitudes": int(len(direction)),
        "training_unit_rows": int(len(units)),
        "host_unit_labels": sorted(host_ids),
        "body_presence_labels": sorted(body_ids),
        "whole_source_split_preserved": True,
    }
