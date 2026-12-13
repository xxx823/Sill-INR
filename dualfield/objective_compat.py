"""P5-compatible A0-G objective with strict field-aware unit-label routing."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from . import helpers as p72
from .helpers import host_unit_order_hinge, validate_host_configuration
from .routing import route_unit_supervision


def generalized_objective(context: dict, model: torch.nn.Module, host_unit_count: int):
    contacts, units = context["contacts"], context["units"]
    field_names = context["field_names"]
    body_field, host_field = "body_signed_distance", "stratigraphic_coordinate"
    if body_field not in field_names or host_field not in field_names:
        raise ValueError("P6-Fix P5 compatibility requires explicit Body and Host field names")
    targets = contacts.loc[
        contacts.observation_type.eq("interface")
        & contacts.split.eq("train")
        & contacts.field_name.eq(host_field)
    ].groupby("interface_id", sort=False).target.first().sort_values().to_numpy(dtype=float)
    validate_host_configuration(host_unit_count, targets.tolist())
    body_unit_id = host_unit_count + 1
    routes = route_unit_supervision(
        units, body_field=body_field, host_field=host_field,
        body_class_id=body_unit_id, host_unit_count=host_unit_count,
    )
    captured: dict[str, torch.Tensor] = {}

    def split_domain(scene_id, unit_frame, output, field_indices, iso_by_field, unit_start):
        masks = route_unit_supervision(
            unit_frame, body_field=body_field, host_field=host_field,
            body_class_id=body_unit_id, host_unit_count=host_unit_count,
        )
        labels = torch.as_tensor(unit_frame.unit_id.to_numpy(dtype=np.int64), device=output.device)
        host_mask = torch.as_tensor(masks.host_lithology, dtype=torch.bool, device=output.device)
        host_rows = unit_start + torch.nonzero(host_mask, as_tuple=False).reshape(-1)
        q = output[host_rows, field_indices[host_field]]
        levels = torch.stack([
            iso_by_field[host_field][key] for key in _ordered_host_keys(iso_by_field[host_field], context)
        ])
        host_loss = host_unit_order_hinge(q, labels[host_mask], levels) if torch.any(host_mask) else output.new_zeros(())

        body_loss = output.new_zeros(())
        if scene_id in {"X06", "X07"}:
            body = output[unit_start:, field_indices[body_field]]
            body_level = next(iter(iso_by_field[body_field].values()))
            inside = torch.as_tensor(masks.body_inside, dtype=torch.bool, device=output.device)
            outside = torch.as_tensor(masks.body_outside, dtype=torch.bool, device=output.device)
            if torch.any(inside):
                body_loss = body_loss + F.relu(body[inside] - body_level).mean()
            if torch.any(outside):
                body_loss = body_loss + F.relu(body_level - body[outside]).mean()
        captured["host_domain"] = host_loss
        captured["body_hinge"] = body_loss
        return host_loss + body_loss

    original = p72._domain_loss
    p72._domain_loss = split_domain
    try:
        total, terms, iso = p72._compute_objective(
            model, context["obs_train"], field_names, None, context["xyz"],
            context["n_contacts"], "B1", {"field_margin": 0.0, "temperature": 1.0, "relation_weight": 0.0},
        )
    finally:
        p72._domain_loss = original
    terms = dict(terms)
    terms["body_hinge_raw"] = captured.get("body_hinge", total.new_zeros(()))
    terms["host_domain_hinge"] = captured.get("host_domain", total.new_zeros(()))
    return total, terms, iso


def _ordered_host_keys(host_isovalues: dict, context: dict) -> list[str]:
    contacts = context["contacts"]
    rows = contacts[contacts.field_name.eq("stratigraphic_coordinate")]
    pairs = rows.groupby("interface_id", sort=False).target.first().sort_values()
    keys = [str(key) for key in pairs.index]
    if set(keys) != set(host_isovalues):
        raise ValueError("host contact groups and learned decoder levels differ")
    return keys
