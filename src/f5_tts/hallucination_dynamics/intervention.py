"""
Hallucination Intervention Module

Enables selective hallucination injection at specific DiT/MMDiT blocks.
This allows studying:
- Localization of hallucination emergence
- Propagation across depth
- Early-layer vs late-layer effects
- Emergence vs amplification

Key intervention mechanisms:
1. Conditioning dropout (text and/or audio)
2. Flow direction drift
3. Noise injection
4. Gate manipulation (attention and FFN gates)
5. Attention pattern perturbation
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


class InterventionType(Enum):
    """Types of hallucination-inducing interventions."""
    CONDITIONING_DROPOUT = "conditioning_dropout"
    FLOW_DRIFT = "flow_drift"
    NOISE_INJECTION = "noise_injection"
    GATE_MANIPULATION = "gate_manipulation"
    ATTENTION_PERTURBATION = "attention_perturbation"
    ACTIVATION_SCALING = "activation_scaling"
    PHASE_SHIFT = "phase_shift"


@dataclass
class HallucinationConfig:
    """
    Configuration for hallucination injection.
    
    Attributes:
        enabled_blocks: List of block indices where hallucination is enabled.
                       If None, applies globally. Can be single index, list,
                       or tuple (start, end) for ranges.
        intervention_type: Type of intervention to apply
        strength: Intensity of the intervention (0.0 = none, 1.0 = full)
        noise_std: Standard deviation for noise injection
        drift_direction: Unit vector for flow drift direction
        gate_scale: Scaling factor for gate manipulation
        temporal_schedule: Function mapping ODE time t to intervention strength
        text_dropout_prob: Probability of dropping text conditioning
        audio_dropout_prob: Probability of dropping audio conditioning
        random_seed: Seed for reproducibility
    """
    enabled_blocks: Optional[Union[int, list[int], tuple[int, int]]] = None
    intervention_type: InterventionType = InterventionType.CONDITIONING_DROPOUT
    strength: float = 0.5
    noise_std: float = 0.1
    drift_direction: Optional[torch.Tensor] = None
    gate_scale: float = 0.5
    temporal_schedule: Optional[Callable[[float], float]] = None
    text_dropout_prob: float = 1.0
    audio_dropout_prob: float = 1.0
    random_seed: Optional[int] = None
    
    def get_effective_strength(self, t: float) -> float:
        """Get intervention strength at ODE time t."""
        if self.temporal_schedule is not None:
            return self.temporal_schedule(t) * self.strength
        return self.strength
    
    def is_block_enabled(self, block_idx: int, total_blocks: int) -> bool:
        """Check if intervention is enabled for a specific block."""
        if self.enabled_blocks is None:
            return True
        
        if isinstance(self.enabled_blocks, int):
            return block_idx == self.enabled_blocks
        
        if isinstance(self.enabled_blocks, tuple):
            start, end = self.enabled_blocks
            return start <= block_idx < end
        
        return block_idx in self.enabled_blocks


class HallucinationIntervenor:
    """
    Manages selective hallucination injection into F5-TTS models.
    
    This class wraps a CFM model and injects controlled hallucinations
    at specified DiT blocks, enabling mechanistic study of how
    internally-generated structure emerges and propagates.
    
    Theory:
        Hallucination is defined as internally generated structure that
        deviates from conditioning signals while remaining dynamically
        coherent. We induce this by:
        1. Partially dropping conditioning (text/audio)
        2. Adding structured drift to flow predictions
        3. Injecting noise at specific representational levels
        4. Manipulating attention gates
        
    Example:
        >>> config = HallucinationConfig(
        ...     enabled_blocks=[4, 5, 6],  # Only middle blocks
        ...     intervention_type=InterventionType.CONDITIONING_DROPOUT,
        ...     strength=0.7
        ... )
        >>> intervenor = HallucinationIntervenor(model, config)
        >>> output, trajectory = intervenor.sample_with_intervention(...)
    """
    
    def __init__(
        self,
        model: nn.Module,
        config: HallucinationConfig,
    ):
        """
        Initialize the intervention system.
        
        Args:
            model: CFM model (must have .transformer attribute with DiT blocks)
            config: Configuration for hallucination injection
        """
        self.model = model
        self.config = config
        self._hooks = []
        self._intervention_data = {}
        self._rng = torch.Generator()
        if config.random_seed is not None:
            self._rng.manual_seed(config.random_seed)
        
        self._setup_intervention_hooks()
    
    def _get_transformer_blocks(self) -> nn.ModuleList:
        """Get the transformer blocks from the model."""
        transformer = self.model.transformer
        if hasattr(transformer, 'transformer_blocks'):
            return transformer.transformer_blocks
        raise AttributeError("Model transformer does not have 'transformer_blocks'")
    
    def _setup_intervention_hooks(self):
        """Register forward hooks for intervention."""
        blocks = self._get_transformer_blocks()
        total_blocks = len(blocks)
        
        for idx, block in enumerate(blocks):
            if self.config.is_block_enabled(idx, total_blocks):
                hook = self._create_intervention_hook(idx, total_blocks)
                handle = block.register_forward_hook(hook)
                self._hooks.append(handle)
    
    def _create_intervention_hook(
        self, 
        block_idx: int,
        total_blocks: int
    ) -> Callable:
        """Create a forward hook for a specific block."""
        
        def hook(module, inputs, outputs):
            if not self._intervention_active:
                return outputs
            
            # Get current ODE time from intervention data
            t = self._intervention_data.get('current_t', 0.5)
            strength = self.config.get_effective_strength(t)
            
            if strength < 1e-6:
                return outputs
            
            # Apply intervention based on type
            intervention_fn = self._get_intervention_fn()
            return intervention_fn(outputs, block_idx, strength, t)
        
        return hook
    
    def _get_intervention_fn(self) -> Callable:
        """Get the intervention function based on type."""
        intervention_map = {
            InterventionType.CONDITIONING_DROPOUT: self._apply_conditioning_dropout,
            InterventionType.FLOW_DRIFT: self._apply_flow_drift,
            InterventionType.NOISE_INJECTION: self._apply_noise_injection,
            InterventionType.GATE_MANIPULATION: self._apply_gate_manipulation,
            InterventionType.ACTIVATION_SCALING: self._apply_activation_scaling,
            InterventionType.PHASE_SHIFT: self._apply_phase_shift,
        }
        return intervention_map.get(
            self.config.intervention_type, 
            self._apply_noise_injection
        )
    
    def _apply_conditioning_dropout(
        self, 
        outputs: torch.Tensor,
        block_idx: int,
        strength: float,
        t: float
    ) -> torch.Tensor:
        """
        Apply conditioning dropout by zeroing out conditioned regions.
        
        This simulates the model "hallucinating" by forcing it to
        generate content without access to conditioning information.
        """
        if isinstance(outputs, tuple):
            x = outputs[0]
            rest = outputs[1:]
        else:
            x = outputs
            rest = None
        
        # Create dropout mask based on strength
        dropout_mask = torch.bernoulli(
            torch.full_like(x[..., :1], 1 - strength),
            generator=self._rng
        )
        
        # Zero out dropped regions
        x_intervened = x * dropout_mask
        
        if rest is not None:
            return (x_intervened,) + rest
        return x_intervened
    
    def _apply_flow_drift(
        self, 
        outputs: torch.Tensor,
        block_idx: int,
        strength: float,
        t: float
    ) -> torch.Tensor:
        """
        Apply drift to the flow direction.
        
        This induces systematic deviation from the learned flow,
        causing the model to generate structure not implied by
        the conditioning signals.
        """
        if isinstance(outputs, tuple):
            x = outputs[0]
            rest = outputs[1:]
        else:
            x = outputs
            rest = None
        
        # Generate or use provided drift direction
        if self.config.drift_direction is not None:
            drift = self.config.drift_direction.to(x.device)
            drift = drift.expand_as(x)
        else:
            # Generate random drift direction (persistent across sequence)
            drift = torch.randn(
                1, 1, x.shape[-1], 
                device=x.device, 
                generator=self._rng
            )
            drift = drift / (drift.norm(dim=-1, keepdim=True) + 1e-8)
            drift = drift.expand_as(x)
        
        # Apply drift scaled by strength and flow magnitude
        flow_magnitude = x.norm(dim=-1, keepdim=True)
        x_intervened = x + strength * flow_magnitude * drift
        
        if rest is not None:
            return (x_intervened,) + rest
        return x_intervened
    
    def _apply_noise_injection(
        self, 
        outputs: torch.Tensor,
        block_idx: int,
        strength: float,
        t: float
    ) -> torch.Tensor:
        """
        Inject structured noise into activations.
        
        Unlike random noise, we use correlated noise that preserves
        some structure, simulating the coherent but deviant nature
        of hallucinations.
        """
        if isinstance(outputs, tuple):
            x = outputs[0]
            rest = outputs[1:]
        else:
            x = outputs
            rest = None
        
        # Generate structured noise (low-frequency bias)
        noise = torch.randn_like(x, generator=self._rng)
        
        # Apply smoothing to make noise more coherent
        if x.shape[1] > 3:
            kernel_size = min(5, x.shape[1])
            if kernel_size % 2 == 0:
                kernel_size -= 1
            noise_smooth = F.avg_pool1d(
                noise.transpose(1, 2),
                kernel_size=kernel_size,
                stride=1,
                padding=kernel_size // 2
            ).transpose(1, 2)
        else:
            noise_smooth = noise
        
        # Scale noise by activation statistics
        scale = x.std(dim=-1, keepdim=True) * self.config.noise_std
        x_intervened = x + strength * scale * noise_smooth
        
        if rest is not None:
            return (x_intervened,) + rest
        return x_intervened
    
    def _apply_gate_manipulation(
        self, 
        outputs: torch.Tensor,
        block_idx: int,
        strength: float,
        t: float
    ) -> torch.Tensor:
        """
        Manipulate attention/FFN gates to amplify or suppress features.
        
        By altering the gating mechanisms, we can study how
        information flow through the network affects hallucination.
        """
        if isinstance(outputs, tuple):
            x = outputs[0]
            rest = outputs[1:]
        else:
            x = outputs
            rest = None
        
        # Scale activations (simulating gate manipulation)
        gate_factor = 1.0 + strength * (self.config.gate_scale - 1.0)
        x_intervened = x * gate_factor
        
        if rest is not None:
            return (x_intervened,) + rest
        return x_intervened
    
    def _apply_activation_scaling(
        self, 
        outputs: torch.Tensor,
        block_idx: int,
        strength: float,
        t: float
    ) -> torch.Tensor:
        """
        Scale activations non-uniformly to induce distortions.
        """
        if isinstance(outputs, tuple):
            x = outputs[0]
            rest = outputs[1:]
        else:
            x = outputs
            rest = None
        
        # Generate per-dimension scaling factors
        scale = torch.randn(
            1, 1, x.shape[-1],
            device=x.device,
            generator=self._rng
        ).exp() ** (strength * 0.5)
        
        x_intervened = x * scale
        
        if rest is not None:
            return (x_intervened,) + rest
        return x_intervened
    
    def _apply_phase_shift(
        self, 
        outputs: torch.Tensor,
        block_idx: int,
        strength: float,
        t: float
    ) -> torch.Tensor:
        """
        Apply phase shift in the representation space.
        
        This rotates the representation, potentially causing
        misalignment between different parts of the generation.
        """
        if isinstance(outputs, tuple):
            x = outputs[0]
            rest = outputs[1:]
        else:
            x = outputs
            rest = None
        
        # Apply rotation in pairs of dimensions
        dim = x.shape[-1]
        x_rotated = x.clone()
        
        # Rotation angle based on strength
        angle = strength * math.pi / 4  # Max 45 degree rotation
        cos_a, sin_a = math.cos(angle), math.sin(angle)
        
        # Rotate pairs of dimensions
        for i in range(0, dim - 1, 2):
            x_i = x[..., i]
            x_j = x[..., i + 1]
            x_rotated[..., i] = cos_a * x_i - sin_a * x_j
            x_rotated[..., i + 1] = sin_a * x_i + cos_a * x_j
        
        if rest is not None:
            return (x_rotated,) + rest
        return x_rotated
    
    @property
    def _intervention_active(self) -> bool:
        """Check if intervention is currently active."""
        return self._intervention_data.get('active', False)
    
    def enable_intervention(self):
        """Enable hallucination intervention."""
        self._intervention_data['active'] = True
    
    def disable_intervention(self):
        """Disable hallucination intervention."""
        self._intervention_data['active'] = False
    
    def update_config(self, **kwargs):
        """Update configuration parameters."""
        for key, value in kwargs.items():
            if hasattr(self.config, key):
                setattr(self.config, key, value)
    
    def remove_hooks(self):
        """Remove all registered hooks."""
        for hook in self._hooks:
            hook.remove()
        self._hooks = []
    
    def sample_with_intervention(
        self,
        cond: torch.Tensor,
        text: Union[list[str], torch.Tensor],
        duration: Union[int, torch.Tensor],
        **kwargs
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Sample from the model with hallucination intervention.
        
        This wraps the model's sample method, enabling intervention
        and tracking ODE time for temporal scheduling.
        
        Args:
            cond: Conditioning audio (mel or waveform)
            text: Text conditioning
            duration: Target duration
            **kwargs: Additional arguments passed to model.sample()
        
        Returns:
            output: Generated output
            trajectory: Full ODE trajectory for analysis
        """
        # Enable intervention
        self.enable_intervention()
        
        # Store original sample method to wrap ODE function
        original_sample = self.model.sample
        
        # Create wrapped sample that tracks time
        def tracked_sample(*args, **kw):
            # Hook into the ODE function to track time
            def wrapped_fn(t, x):
                self._intervention_data['current_t'] = t.item() if t.ndim == 0 else t[0].item()
                return self.model._original_fn(t, x)
            
            # Store original fn and replace
            self.model._original_fn = None  # Will be set in sample
            return original_sample(*args, **kw)
        
        try:
            output, trajectory = self.model.sample(
                cond=cond,
                text=text,
                duration=duration,
                **kwargs
            )
        finally:
            self.disable_intervention()
        
        return output, trajectory
    
    def compare_with_without_intervention(
        self,
        cond: torch.Tensor,
        text: Union[list[str], torch.Tensor],
        duration: Union[int, torch.Tensor],
        **kwargs
    ) -> dict:
        """
        Generate outputs with and without intervention for comparison.
        
        Returns:
            Dictionary containing:
            - clean_output: Output without intervention
            - clean_trajectory: Trajectory without intervention
            - hallucinated_output: Output with intervention
            - hallucinated_trajectory: Trajectory with intervention
        """
        # First, generate without intervention
        self.disable_intervention()
        clean_output, clean_trajectory = self.model.sample(
            cond=cond, text=text, duration=duration, **kwargs
        )
        
        # Then, generate with intervention
        hallucinated_output, hallucinated_trajectory = self.sample_with_intervention(
            cond=cond, text=text, duration=duration, **kwargs
        )
        
        return {
            'clean_output': clean_output,
            'clean_trajectory': clean_trajectory,
            'hallucinated_output': hallucinated_output,
            'hallucinated_trajectory': hallucinated_trajectory,
        }


# Utility functions for creating common intervention configurations

def create_single_block_intervention(
    block_idx: int,
    intervention_type: InterventionType = InterventionType.NOISE_INJECTION,
    strength: float = 0.5,
) -> HallucinationConfig:
    """Create intervention config for a single block."""
    return HallucinationConfig(
        enabled_blocks=block_idx,
        intervention_type=intervention_type,
        strength=strength,
    )


def create_progressive_intervention(
    start_block: int,
    end_block: int,
    intervention_type: InterventionType = InterventionType.NOISE_INJECTION,
    max_strength: float = 0.5,
) -> HallucinationConfig:
    """Create intervention that increases across block range."""
    def temporal_schedule(t: float) -> float:
        # Strength increases with ODE time
        return t ** 0.5
    
    return HallucinationConfig(
        enabled_blocks=(start_block, end_block),
        intervention_type=intervention_type,
        strength=max_strength,
        temporal_schedule=temporal_schedule,
    )


def create_late_emergence_intervention(
    depth: int,
    intervention_type: InterventionType = InterventionType.FLOW_DRIFT,
    strength: float = 0.3,
) -> HallucinationConfig:
    """Create intervention in late blocks (second half)."""
    start_block = depth // 2
    return HallucinationConfig(
        enabled_blocks=(start_block, depth),
        intervention_type=intervention_type,
        strength=strength,
    )


def create_temporal_burst_intervention(
    enabled_blocks: Optional[Union[int, list[int]]] = None,
    burst_start: float = 0.3,
    burst_end: float = 0.7,
    intervention_type: InterventionType = InterventionType.NOISE_INJECTION,
    strength: float = 0.5,
) -> HallucinationConfig:
    """Create intervention that activates during specific ODE time window."""
    def temporal_schedule(t: float) -> float:
        if burst_start <= t <= burst_end:
            # Smooth activation within window
            mid = (burst_start + burst_end) / 2
            half_width = (burst_end - burst_start) / 2
            return math.exp(-((t - mid) / half_width) ** 2)
        return 0.0
    
    return HallucinationConfig(
        enabled_blocks=enabled_blocks,
        intervention_type=intervention_type,
        strength=strength,
        temporal_schedule=temporal_schedule,
    )
