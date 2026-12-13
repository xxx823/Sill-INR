from __future__ import annotations
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from collections.abc import Sequence

def scalar_gradient(values: torch.Tensor, xyz: torch.Tensor) -> torch.Tensor:
    return torch.autograd.grad(values.sum(), xyz, create_graph=True, retain_graph=True)[0]

def pd_unique(values):
    seen = set()
    out = []
    for value in values:
        if value not in seen:
            seen.add(value)
            out.append(value)
    return out

def _domain_loss(scene_id, units, output, field_indices, iso_by_field, unit_start):
    if units.empty:
        return output.new_zeros(())
    labels = torch.as_tensor(units.unit_id.to_numpy(dtype=np.int64), device=output.device)
    zero = output.new_zeros(())
    loss = zero
    q = output[unit_start:, field_indices["stratigraphic_coordinate"]]
    means = [v for _, v in sorted(iso_by_field.get("stratigraphic_coordinate", {}).items())]
    if len(means) >= 3:
        for unit, low, high in ((1, None, means[0]), (2, means[0], means[1]), (3, means[1], means[2]), (4, means[2], None)):
            mask = labels == unit
            if torch.any(mask):
                if low is not None:
                    loss = loss + F.relu(low - q[mask]).mean()
                if high is not None:
                    loss = loss + F.relu(q[mask] - high).mean()
    if scene_id in {"X06", "X07"} and "body_signed_distance" in field_indices:
        body = output[unit_start:, field_indices["body_signed_distance"]]
        level = next(iter(iso_by_field.get("body_signed_distance", {}).values()), zero)
        inside, outside = labels == 5, labels != 5
        if torch.any(inside):
            loss = loss + F.relu(body[inside] - level).mean()
        if torch.any(outside):
            loss = loss + F.relu(level - body[outside]).mean()
    if scene_id == "X05":
        lower = output[unit_start:, field_indices["onlap_lower_margin"]]
        upper = output[unit_start:, field_indices["onlap_upper_margin"]]
        ll = next(iter(iso_by_field.get("onlap_lower_margin", {}).values()), zero)
        ul = next(iter(iso_by_field.get("onlap_upper_margin", {}).values()), zero)
        young = labels == 5
        old = labels != 5
        if torch.any(young):
            loss = loss + F.relu(ll - lower[young]).mean() + F.relu(ul - upper[young]).mean()
        if torch.any(old):
            outside_residual = torch.minimum(lower[old] - ll, upper[old] - ul)
            loss = loss + F.relu(outside_residual).mean()
    return loss

def _positive_scale(value: float, name: str) -> float:
    value = float(value)
    if not torch.isfinite(torch.tensor(value)) or value <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return value

def body_sign_margin_loss(
    body_values: torch.Tensor,
    unit_ids: torch.Tensor,
    body_unit_id: int,
    level: torch.Tensor | float,
    margin: float,
    temperature: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Balanced soft sign margins around the learned contact isovalue.

    Body observations are constrained below ``level - margin`` and host
    observations above ``level + margin``. Multiplication by temperature keeps
    the loss in the units of the scalar field and avoids a temperature-dependent
    change in its overall scale.
    """
    margin = _positive_scale(margin, "margin")
    temperature = _positive_scale(temperature, "temperature")
    if body_values.ndim != 1 or unit_ids.ndim != 1 or len(body_values) != len(unit_ids):
        raise ValueError("body_values and unit_ids must be one-dimensional and equally sized")
    level_tensor = torch.as_tensor(level, dtype=body_values.dtype, device=body_values.device)
    labels = unit_ids.to(device=body_values.device)
    inside = labels == int(body_unit_id)
    outside = ~inside
    zero = body_values.new_zeros(())
    inside_loss = (
        temperature * F.softplus((body_values[inside] - level_tensor + margin) / temperature).mean()
        if torch.any(inside) else zero
    )
    outside_loss = (
        temperature * F.softplus((level_tensor + margin - body_values[outside]) / temperature).mean()
        if torch.any(outside) else zero
    )
    # Equal class weighting prevents the more numerous host labels from
    # overwhelming the smaller set of body labels.
    total = 0.5 * (inside_loss + outside_loss)
    return total, {"inside": inside_loss, "outside": outside_loss}

def field_contact_normal_loss(
    model,
    contact_points: torch.Tensor,
    observed_normals: torch.Tensor,
    field_index: int,
    feature_geometry=None,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Normal alignment loss for one scalar head at its own contact picks."""
    if contact_points.ndim != 2 or contact_points.shape[1] != 3:
        raise ValueError("contact_points must have shape (n, 3)")
    if observed_normals.shape != contact_points.shape:
        raise ValueError("observed_normals must match contact_points shape")
    if len(contact_points) == 0:
        raise ValueError("at least one field-specific contact is required")
    output, coords = model(contact_points, feature_geometry)
    if field_index < 0 or field_index >= output.shape[1]:
        raise ValueError("field_index is outside the model output range")
    gradient = torch.autograd.grad(
        output[:, field_index].sum(), coords, create_graph=True, retain_graph=True
    )[0]
    pred_norm = torch.linalg.vector_norm(gradient, dim=1, keepdim=True)
    normal_norm = torch.linalg.vector_norm(observed_normals, dim=1, keepdim=True)
    valid = (pred_norm[:, 0] > eps) & (normal_norm[:, 0] > eps)
    if not torch.any(valid):
        return output.new_ones(())
    pred_unit = gradient[valid] / pred_norm[valid].clamp_min(eps)
    normal_unit = observed_normals[valid] / normal_norm[valid].clamp_min(eps)
    cosine = torch.sum(pred_unit * normal_unit, dim=1).clamp(-1.0, 1.0)
    return (1.0 - cosine).mean()

def validate_host_configuration(
    host_unit_count: int,
    host_interface_targets: Sequence[float],
    *,
    require_structural_field: bool = False,
) -> dict:
    """Validate K host units and their K-1 ordered contact/horizon groups.

    For K=1, the configuration supports one host lithology/domain class. A
    single class without interface, attitude, or scalar-anchor observations
    cannot identify a continuous host structural field.
    """
    if isinstance(host_unit_count, bool) or int(host_unit_count) != host_unit_count or host_unit_count < 1:
        raise ValueError("host_unit_count must be a positive integer")
    k = int(host_unit_count)
    targets = np.asarray(host_interface_targets, dtype=float)
    if targets.ndim != 1 or len(targets) != k - 1:
        raise ValueError(f"{k} host units require exactly {k - 1} ordered interface targets")
    if not np.isfinite(targets).all() or (len(targets) > 1 and not np.all(np.diff(targets) > 0)):
        raise ValueError("host interface targets must be finite and strictly increasing")
    if k == 1 and require_structural_field:
        raise ValueError(
            "a single host unit supports lithology/domain classification only; "
            "the observations do not identify a continuous host structural field"
        )
    return {
        "host_unit_count": k,
        "host_interface_count": k - 1,
        "host_structure_identifiable_from_interfaces": k > 1,
        "host_interface_targets": targets.tolist(),
    }

def host_unit_order_hinge(
    host_values: torch.Tensor,
    unit_ids: torch.Tensor,
    host_levels: torch.Tensor | Sequence[float],
) -> torch.Tensor:
    """Penalize host scalar values outside the interval for each mapped unit."""
    if host_values.ndim != 1 or unit_ids.ndim != 1 or len(host_values) != len(unit_ids):
        raise ValueError("host_values and unit_ids must be equal-length one-dimensional tensors")
    levels = torch.as_tensor(host_levels, dtype=host_values.dtype, device=host_values.device).reshape(-1)
    if not torch.isfinite(levels).all():
        raise ValueError("host decoder levels must be finite")
    k = len(levels) + 1
    labels = unit_ids.to(device=host_values.device, dtype=torch.long)
    if torch.any((labels < 1) | (labels > k)):
        raise ValueError(f"host unit labels must be in 1..{k}")
    loss = host_values.new_zeros(())
    for unit in range(1, k + 1):
        selected = labels == unit
        if not torch.any(selected):
            continue
        if unit > 1:
            loss = loss + F.relu(levels[unit - 2] - host_values[selected]).mean()
        if unit < k:
            loss = loss + F.relu(host_values[selected] - levels[unit - 1]).mean()
    return loss

def horizon_loss(scalar_pred, horizon_interface_indices, scalar_grad_pred):
    grad_norm_pred = torch.norm(scalar_grad_pred, p=2, dim=1)
    horizon_scalar_values = [scalar_pred[horizon_interface_indices[i]]
                             for i in range(len(horizon_interface_indices))]
    horizon_scalar_norms = [grad_norm_pred[horizon_interface_indices[i]]
                            for i in range(len(horizon_interface_indices))]

    horizon_scalar_mean = [horizon_scalar_values[i].mean() for i in range(len(horizon_scalar_values))]
    horizon_scalar_mean = torch.stack(horizon_scalar_mean)

    horizon_scalar_var = [torch.var(horizon_scalar_values[i]) for i in range(len(horizon_scalar_values))]
    horizon_scalar_var = torch.stack(horizon_scalar_var)

    horizon_dist_residuals = [
        torch.abs(horizon_scalar_mean[i] - horizon_scalar_values[i]) / (horizon_scalar_norms[i] + 1e-6)
        for i in range(len(horizon_interface_indices))]
    horizon_dist_mean_residuals = torch.stack([torch.mean(horizon_dist_residuals[i])
                                               for i in range(len(horizon_interface_indices))])

    return horizon_dist_mean_residuals, horizon_scalar_var, horizon_scalar_mean

def _compute_objective(
    model,
    obs: pd.DataFrame,
    field_names: list[str],
    geometry: FeatureGeometry,
    xyz: torch.Tensor,
    n_contacts: int,
    variant: str,
    margin_config: dict,
) -> tuple[torch.Tensor, dict[str, torch.Tensor], dict[str, dict[str, torch.Tensor]]]:

    contacts = obs[(obs.observation_type == "interface") & (obs.split == "train")].reset_index(drop=True)
    units = obs[(obs.observation_type == "unit") & (obs.split == "train")].reset_index(drop=True)
    field_indices = {name: i for i, name in enumerate(field_names)}
    interface_names = contacts.interface_id.astype(str).to_numpy()
    targets = contacts.target.to_numpy(dtype=np.float32)
    normals_np = contacts[["normal_x", "normal_y", "normal_z"]].to_numpy(dtype=np.float32)
    normals = torch.as_tensor(normals_np, device=xyz.device)
    output, coords = model(xyz, geometry)
    interface_terms: list[torch.Tensor] = []
    variance_terms: list[torch.Tensor] = []
    orientation_terms: list[torch.Tensor] = []
    iso: dict[str, dict[str, torch.Tensor]] = {}

    for name, field_id in field_indices.items():
        rows_field = np.flatnonzero(contacts.field_name.to_numpy() == name)
        groups: list[list[int]] = []
        group_names: list[str] = []
        for interface_id in pd_unique(interface_names[rows_field]):
            rows = rows_field[interface_names[rows_field] == interface_id]
            groups.append(rows.tolist())
            group_names.append(interface_id)
        grad = scalar_gradient(output[:, field_id], coords)
        distance_residual, variance, means = horizon_loss(output[:n_contacts, field_id], groups, grad[:n_contacts])
        interface_terms.append(distance_residual.mean())
        variance_terms.append(variance.mean())
        iso[name] = {key: means[i] for i, key in enumerate(group_names)}

        selected = torch.as_tensor(rows_field, dtype=torch.long, device=xyz.device)
        # Each scalar field receives normals only from its own interface picks.
        orientation_terms.append(
            field_contact_normal_loss(
                model,
                xyz[selected],
                normals[selected],
                field_index=field_id,
                feature_geometry=geometry,
            )
        )
        order = sorted(range(len(group_names)), key=lambda i: float(np.mean(targets[groups[i]])))
        if len(order) > 1:
            ordered_means = [means[i] for i in order]
            orientation_terms.append(torch.stack([F.relu(a - b) for a, b in zip(ordered_means, ordered_means[1:])]).sum())

    l_interface = torch.stack(interface_terms).sum()
    l_variance = torch.stack(variance_terms).sum()
    l_orientation = torch.stack(orientation_terms).sum()
    unit_start = n_contacts
    l_domain = _domain_loss("X06", units, output, field_indices, iso, unit_start)
    eikonal = output.new_zeros(())
    for field_id in range(output.shape[1]):
        grad = scalar_gradient(output[:, field_id], coords)
        eikonal = eikonal + torch.abs(torch.linalg.vector_norm(grad, dim=1) - 1.0).mean()

    relation = output.new_zeros(())
    relation_terms = {"inside": output.new_zeros(()), "outside": output.new_zeros(())}
    if variant == "B2":
        labels = torch.as_tensor(units.unit_id.to_numpy(dtype=np.int64), device=output.device)
        body_id = field_indices["body_signed_distance"]
        body_level = next(iter(iso["body_signed_distance"].values()))
        relation, relation_terms = body_sign_margin_loss(
            output[unit_start:, body_id],
            labels,
            body_unit_id=5,
            level=body_level,
            margin=margin_config["field_margin"],
            temperature=margin_config["temperature"],
        )

    terms = {
        "interface": l_interface,
        "variance": l_variance,
        "normal_and_order": l_orientation,
        "legacy_domain_hinge": l_domain,
        "eikonal": eikonal,
        "body_relation": relation,
        "body_relation_inside": relation_terms["inside"],
        "body_relation_outside": relation_terms["outside"],
    }
    total = l_interface + l_variance + 0.1 * l_orientation + l_domain + 0.05 * eikonal
    if variant == "B2":
        total = total + float(margin_config["relation_weight"]) * relation
    return total, terms, iso
