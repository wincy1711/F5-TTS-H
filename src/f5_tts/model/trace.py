from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch


@dataclass
class TraceConfig:
    """
    Trace configuration for inference-time diagnostics.

    This is only used when explicitly passed to CFM.sample.
    """

    token_count: int | None = 256
    token_stride: int | None = None
    token_sample: str = "uniform"
    token_seed: int | None = None
    batch_index: int = 0
    record_steps: Sequence[int] | None = None
    record_blocks: Sequence[int] | None = None
    record_pre: bool = False
    record_post: bool = True
    block_trace_steps: Sequence[int] | None = None
    store_dtype: str = "float32"
    include_trajectory: bool = True
    include_flow: bool = True


class TraceCollector:
    def __init__(self, config: TraceConfig):
        self.config = config
        self.token_indices: torch.Tensor | None = None
        self.cond_mask: torch.Tensor | None = None
        self.block_records: list[dict] = []
        self._record_steps = set(config.record_steps) if config.record_steps is not None else None
        self._block_steps = set(config.block_trace_steps) if config.block_trace_steps is not None else None
        self._record_blocks = set(config.record_blocks) if config.record_blocks is not None else None

    def prepare(self, seq_len: int, cond_mask: torch.Tensor | None, device: torch.device) -> None:
        self.token_indices = self._select_token_indices(seq_len, device)
        if cond_mask is not None:
            self.cond_mask = cond_mask[self.config.batch_index, self.token_indices, 0].detach().cpu()

    def _select_token_indices(self, seq_len: int, device: torch.device) -> torch.Tensor:
        if self.config.token_count is not None:
            if self.config.token_sample == "random":
                rng = np.random.default_rng(self.config.token_seed)
                indices = rng.choice(seq_len, size=min(self.config.token_count, seq_len), replace=False)
                indices = np.sort(indices)
            else:
                count = min(self.config.token_count, seq_len)
                indices = np.linspace(0, seq_len - 1, num=count, dtype=int)
        elif self.config.token_stride is not None and self.config.token_stride > 0:
            indices = np.arange(0, seq_len, self.config.token_stride, dtype=int)
        else:
            indices = np.arange(0, seq_len, dtype=int)
        return torch.tensor(indices, device=device, dtype=torch.long)

    def should_record_step(self, step_idx: int) -> bool:
        if self._record_steps is None:
            return True
        return step_idx in self._record_steps

    def should_record_block(self, step_idx: int, block_idx: int) -> bool:
        if self._block_steps is not None and step_idx not in self._block_steps:
            return False
        if self._record_blocks is not None and block_idx not in self._record_blocks:
            return False
        return True

    def maybe_record_block(
        self,
        x: torch.Tensor,
        step_idx: int,
        block_idx: int,
        time_value: float,
        kind: str,
        cfg_infer: bool,
        batch_size: int,
    ) -> None:
        if kind == "pre" and not self.config.record_pre:
            return
        if kind == "post" and not self.config.record_post:
            return
        if not self.should_record_block(step_idx, block_idx):
            return
        if self.token_indices is None:
            return

        if cfg_infer:
            x = x[:batch_size]
        x = x[self.config.batch_index, self.token_indices, :]
        x = x.detach().to(dtype=getattr(torch, self.config.store_dtype))
        self.block_records.append(
            {
                "step": step_idx,
                "block": block_idx,
                "time": float(time_value),
                "kind": kind,
                "latent": x.cpu().numpy(),
            }
        )

    def finalize(
        self, trajectory: torch.Tensor, timesteps: torch.Tensor, cond_mask: torch.Tensor | None
    ) -> dict:
        trace: dict[str, np.ndarray | list | dict] = {}
        if self.token_indices is None:
            return trace

        if cond_mask is not None:
            trace["cond_mask"] = cond_mask[self.config.batch_index, self.token_indices, 0].detach().cpu().numpy()
        trace["token_indices"] = self.token_indices.detach().cpu().numpy()
        trace["timesteps"] = timesteps.detach().cpu().numpy()

        if self.config.include_trajectory:
            latents = trajectory[:, self.config.batch_index, self.token_indices, :]
            latents = latents.detach().to(dtype=getattr(torch, self.config.store_dtype)).cpu().numpy()
            trace["latent"] = latents

        if self.config.include_flow:
            dt = (timesteps[1:] - timesteps[:-1]).view(-1, 1, 1, 1)
            flow = (trajectory[1:] - trajectory[:-1]) / dt
            flow = flow[:, self.config.batch_index, self.token_indices, :]
            flow = flow.detach().to(dtype=getattr(torch, self.config.store_dtype)).cpu().numpy()
            trace["flow"] = flow

        if self.block_records:
            block_latent = np.stack([item["latent"] for item in self.block_records], axis=0)
            trace["block_latent"] = block_latent
            trace["block_step"] = np.array([item["step"] for item in self.block_records], dtype=np.int32)
            trace["block_index"] = np.array([item["block"] for item in self.block_records], dtype=np.int32)
            trace["block_time"] = np.array([item["time"] for item in self.block_records], dtype=np.float32)
            trace["block_kind"] = np.array([item["kind"] for item in self.block_records])

        return trace
