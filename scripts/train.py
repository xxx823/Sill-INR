"""Isolated P6-Fix trainer: frozen P6 architecture/objective weights, corrected label routing."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from dualfield.model import DualField
from dualfield.host_configuration import load_host_configuration
from dualfield.input_adapter import prepare_observations, validate_prepared_observations
from dualfield.objective_main import build_objective_context, generalized_objective
from dualfield.objective_compat import generalized_objective as p5_compat_objective


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def state_sha256(state: dict) -> str:
    digest = hashlib.sha256()
    for name in sorted(state):
        value = state[name].detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def _objective(context, model, config):
    if context.get("legacy_p5_exact_path"):
        return p5_compat_objective(context, model, config["host_unit_count"])
    return generalized_objective(context, model, config)


def checkpoint_payload(model, optimizer, context, config, *, seed: int, epoch: int,
                       center: float, scale: float, phase: str) -> dict:
    _, _, iso = _objective(context, model, config)
    body_field, host_field = config["fields"]["body"], config["fields"]["host"]
    body_levels = iso[body_field]
    if len(body_levels) != 1:
        raise ValueError("intrusion contact must yield exactly one Body decoder level")
    host_keys = [item["interface_id"] for item in config["interfaces"]]
    host_levels = [float(iso[host_field][key].detach().cpu()) for key in host_keys]
    body_level = float(next(iter(body_levels.values())).detach().cpu())
    if not np.isfinite([body_level, *host_levels]).all():
        raise FloatingPointError("checkpoint decoder levels are non-finite")
    state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    payload = {
        "state_dict": state,
        "scene": config.get("scene") or config.get("study") or Path(config["config_path"]).stem,
        "method": "FB-GeoINR-A0G-P6-Fix",
        "implementation_revision": "field-aware Body/Host unit supervision routing",
        "network_seed": int(seed),
        "epoch": int(epoch),
        "input_dimension": 6,
        "host_unit_count": config["host_unit_count"],
        "host_interface_targets": config["interface_scalar_codes"],
        "host_interface_ids": host_keys,
        "field_names": context["field_names"],
        "q_feature_center": float(center),
        "q_feature_scale": float(scale),
        "state_sha256": state_sha256(state),
        "parameter_count": int(sum(parameter.numel() for parameter in model.parameters())),
        "body_contact_level": body_level,
        "learned_host_decoder_levels": host_levels,
        "decoder_level_state_phase": phase,
        "unit_supervision": bool(len(context["units"])),
        "orientation_rows": int(len(context["orientations"])),
        "full_reference_grid_used_as_training_labels": False,
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = copy.deepcopy(optimizer.state_dict())
    return payload


def run_training(config_path: Path, observations_path: Path, output_dir: Path, *,
                 seed: int = 46, epochs: int = 1200, device: str | None = None) -> dict:
    config_path, observations_path, output_dir = map(Path, (config_path, observations_path, output_dir))
    if epochs != 1200:
        raise ValueError("P6-Fix protocol freezes the 1200-epoch training budget")
    if seed not in {46, 11, 23}:
        raise ValueError("P6-Fix seed must be 46, 11, or 23")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite a non-empty P6-Fix run: {output_dir}")

    config = load_host_configuration(config_path)
    frame = pd.read_csv(observations_path)
    prepared = prepare_observations(frame, config)
    data_audit = validate_prepared_observations(prepared, config, require_unit_supervision=True)
    context_device = torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    context = build_objective_context(prepared, config, context_device)
    directed_contacts = context["orientations"].loc[context["orientations"].observation_type.eq("interface")]
    context["legacy_p5_exact_path"] = bool(
        len(context["units"]) > 0
        and len(directed_contacts) == context["n_contacts"]
        and context["orientations"].observation_type.eq("interface").all()
    )

    torch.manual_seed(seed)
    np.random.seed(seed)
    if context_device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    model = DualField().to(context_device)
    initial_series = {key: value.detach().cpu().clone() for key, value in model.series_heads.state_dict().items()}
    initial_hash = state_sha256(initial_series)
    with torch.no_grad():
        points = context["xyz"].detach()
        initial_host = model.series_heads[1].net(torch.cat((points, torch.zeros_like(points)), dim=1)).reshape(-1)
        center = float(initial_host.mean().cpu())
        scale = float(initial_host.std(unbiased=False).clamp_min(1e-3).cpu())
        model.q_center.fill_(center)
        model.q_scale.fill_(scale)
    parameter_count = int(sum(parameter.numel() for parameter in model.parameters()))
    if parameter_count != 267266:
        raise RuntimeError(f"frozen dual-field parameter count changed: {parameter_count}")

    output_dir.mkdir(parents=True, exist_ok=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
    initial, initial_terms, _ = _objective(context, model, config)
    if not torch.isfinite(initial):
        raise FloatingPointError("initial P6-Fix objective is non-finite")
    torch.save(checkpoint_payload(model, None, context, config, seed=seed, epoch=0,
                                  center=center, scale=scale, phase="initialization"),
               output_dir / "checkpoint_epoch_0000.pt")

    history = []
    start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad(set_to_none=True)
        loss, terms, _ = _objective(context, model, config)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at epoch {epoch}")
        loss.backward()
        for name, parameter in model.named_parameters():
            if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                raise FloatingPointError(f"non-finite gradient in {name} at epoch {epoch}")
        optimizer.step()
        if epoch in {1000, epochs}:
            torch.save(checkpoint_payload(model, optimizer, context, config, seed=seed,
                                          epoch=epoch, center=center, scale=scale,
                                          phase="post_optimizer_step"),
                       output_dir / f"checkpoint_epoch_{epoch:04d}.pt")
        record = {"epoch": epoch, "total": float(loss.detach().cpu())}
        record.update({name: float(value.detach().cpu()) for name, value in terms.items()})
        history.append(record)
        if epoch % 100 == 0:
            print(f"[P6-Fix] seed={seed} epoch={epoch} loss={record['total']:.6g}", flush=True)

    if context_device.type == "cuda":
        torch.cuda.synchronize(context_device)
    elapsed = time.perf_counter() - start
    history_path = output_dir / "loss_history.csv"
    pd.DataFrame(history).to_csv(history_path, index=False)
    checkpoints = sorted(output_dir.glob("checkpoint_epoch_*.pt"))
    result = {
        "complete": True,
        "method": "FB-GeoINR-A0G-P6-Fix",
        "implementation_revision": "field-aware Body/Host unit supervision routing only",
        "seed": seed,
        "epochs": epochs,
        "device": str(context_device),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "python": platform.python_version(),
        "observation_file": str(observations_path.resolve()),
        "observation_sha256": sha256_file(observations_path),
        "config_file": str(config_path.resolve()),
        "config_sha256": sha256_file(config_path),
        "training_rows_audit": data_audit,
        "unit_supervision_routing": "Body hinge uses only field_name=body rows; Host hinge uses only field_name=host rows",
        "objective_compatibility_path": "P6-Fix P5-compatible objective" if context["legacy_p5_exact_path"] else "P6-Fix masked-attitude objective",
        "architecture_parameter_count": parameter_count,
        "initial_series_state_sha256": initial_hash,
        "q_feature_center": float(center),
        "q_feature_scale": float(scale),
        "training_seconds": elapsed,
        "initial_objective": float(initial.detach().cpu()),
        "initial_terms": {key: float(value.detach().cpu()) for key, value in initial_terms.items()},
        "checkpoint_file_sha256": {path.name: sha256_file(path) for path in checkpoints},
        "checkpoint_state_sha256": {
            path.name: torch.load(path, map_location="cpu", weights_only=False)["state_sha256"]
            for path in checkpoints
        },
        "checkpoint_decoder_phase": "post_optimizer_step; levels recomputed after the saved parameter update",
        "loss_history_sha256": sha256_file(history_path),
        "source_hashes": {
            "fixed_trainer": sha256_file(Path(__file__)),
            "fixed_routing": sha256_file(ROOT / "dualfield/routing.py"),
            "fixed_p6_objective": sha256_file(ROOT / "dualfield/objective_main.py"),
            "fixed_p5_compat_objective": sha256_file(ROOT / "dualfield/objective_compat.py"),
            "frozen_network": sha256_file(ROOT / "dualfield/model.py"),
            "historical_p6_input_adapter": sha256_file(ROOT / "dualfield/input_adapter.py"),
        },
    }
    (output_dir / "training_config.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--observations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=(46, 11, 23), default=46)
    parser.add_argument("--epochs", type=int, default=1200)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    print(json.dumps(run_training(args.config, args.observations, args.output,
                                  seed=args.seed, epochs=args.epochs, device=args.device),
                     ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
