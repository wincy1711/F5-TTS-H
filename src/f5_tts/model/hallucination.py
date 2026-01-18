from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import torch

VALID_HALLUCINATION_MODES = {"latent_noise", "latent_drift", "latent_resample"}
VALID_APPLY_TO = {"generated", "conditioned", "all"}
VALID_APPLY_AT = {"pre", "post", "both"}


@dataclass
class HallucinationConfig:
    """
    Opt-in hallucination injection configuration.

    This is only applied during inference when explicitly passed to CFM.sample.
    """

    mode: str = "latent_noise"
    strength: float = 0.1
    block_indices: Sequence[int] | None = None
    apply_to: str = "generated"
    apply_at: str = "post"
    cond_drop_prob: float = 0.0
    cond_drop_seed: int | None = None
    noise_seed: int | None = None
    drift_seed: int | None = None
    _drift_cache: dict[int, torch.Tensor] = field(default_factory=dict, init=False, repr=False)
    _noise_gen: torch.Generator | None = field(default=None, init=False, repr=False)

    def resolved_blocks(self, depth: int) -> set[int]:
        if self.block_indices is None:
            return set(range(depth))
        return set(self.block_indices)

    def validate(self) -> None:
        if self.mode not in VALID_HALLUCINATION_MODES:
            raise ValueError(f"Unsupported hallucination mode: {self.mode}")
        if self.apply_to not in VALID_APPLY_TO:
            raise ValueError(f"Unsupported apply_to: {self.apply_to}")
        if self.apply_at not in VALID_APPLY_AT:
            raise ValueError(f"Unsupported apply_at: {self.apply_at}")
        if self.strength < 0:
            raise ValueError("Hallucination strength must be non-negative.")
        if self.cond_drop_prob < 0 or self.cond_drop_prob > 1:
            raise ValueError("cond_drop_prob must be in [0, 1].")

    def public_dict(self) -> dict:
        return {
            name: getattr(self, name)
            for name in self.__dataclass_fields__  # type: ignore[attr-defined]
            if not name.startswith("_")
        }

    def get_noise_generator(self, device: torch.device) -> torch.Generator:
        if self._noise_gen is None:
            gen = torch.Generator(device=device)
            if self.noise_seed is not None:
                gen.manual_seed(self.noise_seed)
            self._noise_gen = gen
        return self._noise_gen

    def get_drift(self, block_idx: int, shape: torch.Size, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if block_idx not in self._drift_cache:
            gen = torch.Generator(device=device)
            if self.drift_seed is not None:
                gen.manual_seed(self.drift_seed + block_idx)
            drift = torch.randn(shape, device=device, dtype=dtype, generator=gen)
            drift = drift / (drift.norm(dim=-1, keepdim=True) + 1e-6)
            self._drift_cache[block_idx] = drift
        return self._drift_cache[block_idx]


def apply_conditioning_dropout(
    cond_mask: torch.Tensor, config: HallucinationConfig | None
) -> torch.Tensor:
    if config is None or config.cond_drop_prob <= 0:
        return cond_mask
    gen = torch.Generator(device=cond_mask.device)
    if config.cond_drop_seed is not None:
        gen.manual_seed(config.cond_drop_seed)
    drop = torch.rand(cond_mask.shape, device=cond_mask.device, generator=gen) < config.cond_drop_prob
    return cond_mask & ~drop


def apply_hallucination(
    x: torch.Tensor,
    config: HallucinationConfig | None,
    block_idx: int,
    cond_mask: torch.Tensor | None,
) -> torch.Tensor:
    if config is None:
        return x
    if config.block_indices is not None and block_idx not in config.block_indices:
        return x
    config.validate()

    if cond_mask is None or config.apply_to == "all":
        mask = None
    elif config.apply_to == "generated":
        mask = ~cond_mask
    elif config.apply_to == "conditioned":
        mask = cond_mask
    else:
        mask = None

    if mask is None:
        mask_scale = 1.0
    else:
        mask_scale = mask.to(dtype=x.dtype)

    if config.mode == "latent_noise":
        noise = torch.randn_like(x, generator=config.get_noise_generator(x.device))
        return x + noise * config.strength * mask_scale
    if config.mode == "latent_resample":
        noise = torch.randn_like(x, generator=config.get_noise_generator(x.device))
        return x * (1.0 - config.strength * mask_scale) + noise * config.strength * mask_scale
    if config.mode == "latent_drift":
        drift = config.get_drift(block_idx, x.shape, x.device, x.dtype)
        return x + drift * config.strength * mask_scale
    return x
