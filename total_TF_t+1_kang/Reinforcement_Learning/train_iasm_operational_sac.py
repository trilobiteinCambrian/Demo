"""Operationally constrained SAC using only an IASM task-decoupled surrogate.

This entrypoint reuses the established operational SAC environment and its
hard IW projection.  It only replaces the frozen-surrogate loader, so legacy
surrogates and legacy SAC results cannot be mixed into this experiment.
"""

from __future__ import annotations

import argparse

import torch

import train_token_empirical_guardrail_sac as operational_sac
from models.sparse_well_control_dual_output_iasm_task_decoupled_rate import (
    MODEL_ARCHITECTURE,
    SparseWellControlTokenNetFromU,
)


def load_iasm_safe_surrogate(
    args: argparse.Namespace, device: torch.device
) -> tuple[SparseWellControlTokenNetFromU, dict, int]:
    """Load and validate the frozen IASM task-decoupled checkpoint."""
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    if checkpoint.get("model_architecture") != MODEL_ARCHITECTURE:
        raise ValueError(
            "checkpoint architecture mismatch: expected "
            f"{MODEL_ARCHITECTURE!r}, found {checkpoint.get('model_architecture')!r}."
        )
    meta = checkpoint["meta"]
    checkpoint_args = checkpoint.get("args", {})
    model_in_channels = int(
        args.model_in_channels or checkpoint_args.get("model_in_channels", 3)
    )
    model = SparseWellControlTokenNetFromU(
        meta=meta,
        field_in_channels=model_in_channels,
        posw_out_channels=int(meta["state_channels"]),
        token_dim=int(checkpoint_args.get("token_dim", args.token_dim)),
        base_channels=int(checkpoint_args.get("base_channels", args.base_channels)),
        num_downsamples=int(
            checkpoint_args.get("num_downsamples", args.num_downsamples)
        ),
        num_heads=int(checkpoint_args.get("num_heads", args.num_heads)),
        dropout=float(checkpoint_args.get("dropout", 0.0)),
        use_prod_bhp=True,
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model, meta, model_in_channels


def main() -> None:
    operational_sac.load_safe_surrogate = load_iasm_safe_surrogate
    operational_sac.main()


if __name__ == "__main__":
    main()
