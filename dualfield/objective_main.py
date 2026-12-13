"""P6 main objective with strict field-aware unit-label routing.

All scalar, direction, Eikonal, aggregation, and weighting terms mirror the
frozen P6 objective. Only unit rows entering the Body and Host hinges differ.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from . import helpers as p72
from .helpers import horizon_loss
from .helpers import field_contact_normal_loss
from .helpers import host_unit_order_hinge
from .routing import route_unit_supervision


def build_objective_context(prepared, config, device: torch.device) -> dict:
    train = prepared.observations.loc[prepared.observations.split.eq("train")].copy()
    contacts = train.loc[train.observation_type.eq("interface")].reset_index(drop=True)
    units = train.loc[train.observation_type.eq("unit")].reset_index(drop=True)
    directions = prepared.orientations.loc[prepared.orientations.split.eq("train")].reset_index(drop=True)
    if contacts.empty:
        raise ValueError("objective context requires training contacts")
    if "target" not in contacts:
        raise ValueError("contact rows require scalar targets")
    field_names = [config["fields"]["body"], config["fields"]["host"]]
    contact_xyz = contacts[["x", "y", "z"]].to_numpy(dtype=np.float32)
    unit_xyz = units[["x", "y", "z"]].to_numpy(dtype=np.float32)
    xyz = np.concatenate((contact_xyz, unit_xyz), axis=0)
    return {
        "scene": "X06",
        "obs_train": train.reset_index(drop=True),
        "field_names": field_names,
        "contacts": contacts,
        "units": units,
        "orientations": directions,
        "xyz": torch.as_tensor(xyz, dtype=torch.float32, device=device),
        "n_contacts": len(contacts),
        "device": device,
        "config": config,
    }


def generalized_objective(context: dict, model: torch.nn.Module, config: dict):
    contacts, units = context["contacts"], context["units"]
    orientations = context["orientations"]
    field_names, xyz = context["field_names"], context["xyz"]
    n_contacts = int(context["n_contacts"])
    field_index = {name: i for i, name in enumerate(field_names)}
    host_field, body_field = config["fields"]["host"], config["fields"]["body"]
    if set((host_field, body_field)) != set(field_names):
        raise ValueError("A0-G requires the intrusion-body and host structural-coordinate fields")
    output, coords = model(xyz, None)
    targets = contacts.target.to_numpy(dtype=float)
    names = contacts.interface_id.astype(str).to_numpy()
    interface_terms, variance_terms, orientation_terms = [], [], []
    iso: dict[str, dict[str, torch.Tensor]] = {}
    for name, fidx in field_index.items():
        rows_field = np.flatnonzero(contacts.field_name.astype(str).to_numpy() == name)
        groups, group_names = [], []
        for interface_id in p72.pd_unique(names[rows_field]):
            rows = rows_field[names[rows_field] == interface_id]
            groups.append(rows.tolist())
            group_names.append(str(interface_id))
        grad = p72.scalar_gradient(output[:, fidx], coords)
        residual, variance, means = horizon_loss(
            output[:n_contacts, fidx], groups, grad[:n_contacts]
        )
        interface_terms.append(residual.mean())
        variance_terms.append(variance.mean())
        iso[name] = {key: means[i] for i, key in enumerate(group_names)}
        direction_for_field = orientations.loc[orientations.field_name.astype(str).eq(name)]
        if len(direction_for_field):
            points = torch.as_tensor(
                direction_for_field[["x", "y", "z"]].to_numpy(dtype=np.float32), dtype=xyz.dtype, device=xyz.device
            )
            normals = torch.as_tensor(
                direction_for_field[["normal_x", "normal_y", "normal_z"]].to_numpy(dtype=np.float32),
                dtype=xyz.dtype, device=xyz.device,
            )
            orientation_terms.append(field_contact_normal_loss(model, points, normals, fidx))
        else:
            orientation_terms.append(output.new_zeros(()))
        order = sorted(range(len(group_names)), key=lambda i: float(np.mean(targets[groups[i]])))
        if len(order) > 1:
            orientation_terms.extend(F.relu(means[a] - means[b]) for a, b in zip(order, order[1:]))

    l_interface = torch.stack(interface_terms).sum()
    l_variance = torch.stack(variance_terms).sum()
    l_orientation = torch.stack(orientation_terms).sum() if orientation_terms else output.new_zeros(())
    unit_start = n_contacts
    body_id = int(config["body_class_id"])
    routes = route_unit_supervision(
        units, body_field=body_field, host_field=host_field,
        body_class_id=body_id, host_unit_count=int(config["host_unit_count"]),
    )
    host_mask = torch.as_tensor(routes.host_lithology, dtype=torch.bool, device=output.device)
    q = output[unit_start:, field_index[host_field]]
    level_keys = _ordered_interface_keys(host_field, contacts, iso)
    levels = torch.stack([iso[host_field][key] for key in level_keys])
    host_labels = torch.as_tensor(units.unit_id.to_numpy(dtype=np.int64), device=output.device)
    host_loss = (
        host_unit_order_hinge(q[host_mask], host_labels[host_mask], levels)
        if torch.any(host_mask) else output.new_zeros(())
    )
    body_values = output[unit_start:, field_index[body_field]]
    body_level = next(iter(iso[body_field].values()))
    inside = torch.as_tensor(routes.body_inside, dtype=torch.bool, device=output.device)
    outside = torch.as_tensor(routes.body_outside, dtype=torch.bool, device=output.device)
    body_loss = output.new_zeros(())
    if torch.any(inside):
        body_loss = body_loss + F.relu(body_values[inside] - body_level).mean()
    if torch.any(outside):
        body_loss = body_loss + F.relu(body_level - body_values[outside]).mean()
    l_domain = host_loss + body_loss

    eikonal = output.new_zeros(())
    for fidx in range(output.shape[1]):
        grad = p72.scalar_gradient(output[:, fidx], coords)
        eikonal = eikonal + torch.abs(torch.linalg.vector_norm(grad, dim=1) - 1.0).mean()
    total = l_interface + l_variance + 0.1 * l_orientation + l_domain + 0.05 * eikonal
    terms = {
        "interface": l_interface,
        "variance": l_variance,
        "normal_and_order": l_orientation,
        "normal_alignment": sum((term for term in orientation_terms[:len(field_names)]), output.new_zeros(())),
        "legacy_domain_hinge": l_domain,
        "eikonal": eikonal,
        "body_hinge_raw": body_loss,
        "host_domain_hinge": host_loss,
    }
    return total, terms, iso


def _ordered_interface_keys(field: str, contacts, iso: dict) -> list[str]:
    subset = contacts.loc[contacts.field_name.astype(str).eq(field)]
    ordering = subset.groupby("interface_id", sort=False).target.first().sort_values()
    keys = [str(key) for key in ordering.index]
    if set(keys) != set(iso[field]):
        raise ValueError("configured stratigraphic contacts and learned decoder levels differ")
    return keys
