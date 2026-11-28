from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable

import torch


def _matches_prefix(name: str, prefixes: Iterable[str]) -> bool:
    return any(name.startswith(prefix) for prefix in prefixes)


def mix_state_dicts(
    base: Dict[str, torch.Tensor],
    donor: Dict[str, torch.Tensor],
    donor_prefixes: Iterable[str],
    *,
    donor_alpha: float = 1.0,
) -> tuple[Dict[str, torch.Tensor], dict]:
    """Use ``base`` everywhere except selected and donor-only tensors.

    Donor-only tensors are retained because they commonly belong to a newly
    introduced adapter whose architecture is required to load the donor model.
    Common tensors must have identical shapes so a typo cannot silently create
    a malformed checkpoint.
    """
    prefixes = tuple(donor_prefixes)
    if not prefixes:
        raise ValueError("At least one donor prefix is required")
    if not 0.0 <= donor_alpha <= 1.0:
        raise ValueError("donor_alpha must be in [0, 1]")

    mixed: Dict[str, torch.Tensor] = {}
    donor_selected = []
    donor_interpolated = []
    donor_only = []
    base_selected = []
    for name, donor_tensor in donor.items():
        base_tensor = base.get(name)
        if base_tensor is not None and base_tensor.shape != donor_tensor.shape:
            raise ValueError(
                f"Shape mismatch for {name}: base={tuple(base_tensor.shape)} "
                f"donor={tuple(donor_tensor.shape)}"
            )
        if base_tensor is None:
            mixed[name] = donor_tensor
            donor_only.append(name)
        elif _matches_prefix(name, prefixes):
            if donor_alpha == 1.0:
                mixed[name] = donor_tensor
            elif donor_alpha == 0.0:
                mixed[name] = base_tensor
            elif torch.is_floating_point(base_tensor):
                mixed[name] = torch.lerp(
                    base_tensor.float(), donor_tensor.float(), donor_alpha
                ).to(dtype=base_tensor.dtype)
                donor_interpolated.append(name)
            else:
                raise ValueError(
                    f"Cannot interpolate non-floating selected tensor {name}"
                )
            donor_selected.append(name)
        else:
            mixed[name] = base_tensor
            base_selected.append(name)

    missing_from_donor = sorted(set(base) - set(donor))
    if missing_from_donor:
        raise ValueError(
            "The donor architecture is missing tensors present in the base: "
            + ", ".join(missing_from_donor[:8])
        )
    provenance = {
        "donor_prefixes": list(prefixes),
        "donor_alpha": donor_alpha,
        "tensor_count": len(mixed),
        "donor_selected_count": len(donor_selected),
        "donor_interpolated_count": len(donor_interpolated),
        "donor_only_count": len(donor_only),
        "base_selected_count": len(base_selected),
        "donor_selected": donor_selected,
        "donor_interpolated": donor_interpolated,
        "donor_only": donor_only,
    }
    return mixed, provenance


def load_safetensors(path: Path) -> Dict[str, torch.Tensor]:
    from safetensors import safe_open

    with safe_open(path, framework="pt", device="cpu") as handle:
        return {name: handle.get_tensor(name) for name in handle.keys()}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a diagnostic checkpoint by selecting donor tensor prefixes."
    )
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--donor", type=Path, required=True)
    parser.add_argument("--donor-prefix", action="append", required=True)
    parser.add_argument(
        "--donor-alpha",
        type=float,
        default=1.0,
        help="Interpolate selected common tensors: base + alpha * (donor - base).",
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    from safetensors.torch import save_file

    args = parse_args()
    base = load_safetensors(args.base)
    donor = load_safetensors(args.donor)
    mixed, provenance = mix_state_dicts(
        base, donor, args.donor_prefix, donor_alpha=args.donor_alpha
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_file(mixed, args.output)
    provenance.update(
        {
            "base": str(args.base),
            "donor": str(args.donor),
            "output": str(args.output),
        }
    )
    provenance_path = args.output.with_suffix(args.output.suffix + ".json")
    provenance_path.write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(provenance, ensure_ascii=False))


if __name__ == "__main__":
    main()
