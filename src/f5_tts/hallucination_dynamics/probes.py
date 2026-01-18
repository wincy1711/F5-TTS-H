"""
Dynamics Probing Module

Provides hooks and utilities for extracting internal model dynamics:
- Per-block activations (pre/post attention, pre/post FFN)
- Attention patterns and scores
- Flow vectors at each ODE step
- Gate values (attention and FFN gating)
- Residual stream analysis

These probes enable mechanistic analysis of where and how
hallucination dynamics emerge in the model.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Optional, Union

import torch
import torch.nn as nn


class ProbeLocation(Enum):
    """Locations where probes can be attached."""
    BLOCK_INPUT = "block_input"
    PRE_ATTENTION = "pre_attention"
    POST_ATTENTION = "post_attention"
    PRE_FFN = "pre_ffn"
    POST_FFN = "post_ffn"
    BLOCK_OUTPUT = "block_output"
    ATTENTION_SCORES = "attention_scores"
    GATE_MSA = "gate_msa"
    GATE_MLP = "gate_mlp"
    RESIDUAL_STREAM = "residual_stream"


@dataclass
class ProbeConfig:
    """
    Configuration for dynamics probing.
    
    Attributes:
        enabled_blocks: Which blocks to probe (None = all)
        probe_locations: Which locations to probe within each block
        capture_gradients: Whether to capture gradients (for training analysis)
        max_sequence_length: Maximum sequence length to capture (for memory)
        subsample_rate: Subsample sequence positions (1 = all)
        detach_tensors: Whether to detach captured tensors from graph
    """
    enabled_blocks: Optional[Union[int, list[int], tuple[int, int]]] = None
    probe_locations: list[ProbeLocation] = field(
        default_factory=lambda: [ProbeLocation.BLOCK_OUTPUT]
    )
    capture_gradients: bool = False
    max_sequence_length: Optional[int] = None
    subsample_rate: int = 1
    detach_tensors: bool = True
    
    def is_block_enabled(self, block_idx: int, total_blocks: int) -> bool:
        """Check if probing is enabled for a specific block."""
        if self.enabled_blocks is None:
            return True
        
        if isinstance(self.enabled_blocks, int):
            return block_idx == self.enabled_blocks
        
        if isinstance(self.enabled_blocks, tuple):
            start, end = self.enabled_blocks
            return start <= block_idx < end
        
        return block_idx in self.enabled_blocks


@dataclass
class ProbeData:
    """Container for probed data from a single forward pass."""
    block_activations: dict[int, dict[ProbeLocation, torch.Tensor]] = field(
        default_factory=dict
    )
    attention_patterns: dict[int, torch.Tensor] = field(default_factory=dict)
    gate_values: dict[int, dict[str, torch.Tensor]] = field(default_factory=dict)
    ode_time: float = 0.0
    metadata: dict = field(default_factory=dict)
    
    def get_activation_trajectory(
        self,
        block_idx: int,
        location: ProbeLocation = ProbeLocation.BLOCK_OUTPUT
    ) -> Optional[torch.Tensor]:
        """Get activation at specific block and location."""
        if block_idx in self.block_activations:
            return self.block_activations[block_idx].get(location)
        return None
    
    def get_all_block_outputs(self) -> list[torch.Tensor]:
        """Get block outputs for all probed blocks in order."""
        outputs = []
        for idx in sorted(self.block_activations.keys()):
            if ProbeLocation.BLOCK_OUTPUT in self.block_activations[idx]:
                outputs.append(self.block_activations[idx][ProbeLocation.BLOCK_OUTPUT])
        return outputs
    
    def to_device(self, device: torch.device) -> 'ProbeData':
        """Move all tensors to specified device."""
        for block_idx in self.block_activations:
            for loc in self.block_activations[block_idx]:
                self.block_activations[block_idx][loc] = \
                    self.block_activations[block_idx][loc].to(device)
        
        for block_idx in self.attention_patterns:
            self.attention_patterns[block_idx] = \
                self.attention_patterns[block_idx].to(device)
        
        for block_idx in self.gate_values:
            for key in self.gate_values[block_idx]:
                self.gate_values[block_idx][key] = \
                    self.gate_values[block_idx][key].to(device)
        
        return self


class DynamicsProbe:
    """
    Probes internal model dynamics during forward passes.
    
    This class registers hooks on transformer blocks to capture
    activations, attention patterns, and other internal states
    that are crucial for understanding hallucination dynamics.
    
    Theory:
        To understand hallucination as emergent internal dynamics,
        we need to observe the representational trajectory through
        the network. Key quantities include:
        - Residual stream: How information accumulates
        - Attention patterns: Where information flows from
        - Gate values: How strongly features are modulated
        - Per-block activations: Layer-wise representation
    
    Example:
        >>> config = ProbeConfig(
        ...     enabled_blocks=[0, 4, 8, 12],  # Probe specific layers
        ...     probe_locations=[ProbeLocation.BLOCK_OUTPUT, ProbeLocation.ATTENTION_SCORES]
        ... )
        >>> probe = DynamicsProbe(model, config)
        >>> probe.enable()
        >>> output = model(x)
        >>> data = probe.get_data()
        >>> probe.disable()
    """
    
    def __init__(
        self,
        model: nn.Module,
        config: ProbeConfig,
    ):
        """
        Initialize the probe.
        
        Args:
            model: CFM model to probe
            config: Probe configuration
        """
        self.model = model
        self.config = config
        self._hooks = []
        self._data = ProbeData()
        self._enabled = False
        self._trajectory_history: list[ProbeData] = []
        
    def _get_transformer_blocks(self) -> nn.ModuleList:
        """Get transformer blocks from model."""
        transformer = self.model.transformer
        if hasattr(transformer, 'transformer_blocks'):
            return transformer.transformer_blocks
        raise AttributeError("Model transformer does not have 'transformer_blocks'")
    
    def _setup_hooks(self):
        """Register forward hooks for probing."""
        blocks = self._get_transformer_blocks()
        total_blocks = len(blocks)
        
        for idx, block in enumerate(blocks):
            if self.config.is_block_enabled(idx, total_blocks):
                # Main block output hook
                if ProbeLocation.BLOCK_OUTPUT in self.config.probe_locations:
                    hook = self._create_output_hook(idx)
                    handle = block.register_forward_hook(hook)
                    self._hooks.append(handle)
                
                # Attention module hooks
                if hasattr(block, 'attn'):
                    if ProbeLocation.POST_ATTENTION in self.config.probe_locations:
                        hook = self._create_attention_output_hook(idx)
                        handle = block.attn.register_forward_hook(hook)
                        self._hooks.append(handle)
                    
                    if ProbeLocation.ATTENTION_SCORES in self.config.probe_locations:
                        # Hook into attention processor for scores
                        self._setup_attention_score_hook(block.attn, idx)
                
                # FFN hooks
                if hasattr(block, 'ff') and ProbeLocation.POST_FFN in self.config.probe_locations:
                    hook = self._create_ffn_output_hook(idx)
                    handle = block.ff.register_forward_hook(hook)
                    self._hooks.append(handle)
                
                # Normalization/gate hooks (for DiT blocks)
                if hasattr(block, 'attn_norm'):
                    if ProbeLocation.GATE_MSA in self.config.probe_locations or \
                       ProbeLocation.GATE_MLP in self.config.probe_locations:
                        hook = self._create_norm_hook(idx)
                        handle = block.attn_norm.register_forward_hook(hook)
                        self._hooks.append(handle)
    
    def _create_output_hook(self, block_idx: int) -> Callable:
        """Create hook for block output."""
        def hook(module, inputs, outputs):
            if not self._enabled:
                return
            
            if isinstance(outputs, tuple):
                x = outputs[0]
            else:
                x = outputs
            
            # Process and store
            x_processed = self._process_tensor(x)
            
            if block_idx not in self._data.block_activations:
                self._data.block_activations[block_idx] = {}
            self._data.block_activations[block_idx][ProbeLocation.BLOCK_OUTPUT] = x_processed
        
        return hook
    
    def _create_attention_output_hook(self, block_idx: int) -> Callable:
        """Create hook for attention output."""
        def hook(module, inputs, outputs):
            if not self._enabled:
                return
            
            if isinstance(outputs, tuple):
                x = outputs[0]
            else:
                x = outputs
            
            x_processed = self._process_tensor(x)
            
            if block_idx not in self._data.block_activations:
                self._data.block_activations[block_idx] = {}
            self._data.block_activations[block_idx][ProbeLocation.POST_ATTENTION] = x_processed
        
        return hook
    
    def _create_ffn_output_hook(self, block_idx: int) -> Callable:
        """Create hook for FFN output."""
        def hook(module, inputs, outputs):
            if not self._enabled:
                return
            
            x_processed = self._process_tensor(outputs)
            
            if block_idx not in self._data.block_activations:
                self._data.block_activations[block_idx] = {}
            self._data.block_activations[block_idx][ProbeLocation.POST_FFN] = x_processed
        
        return hook
    
    def _create_norm_hook(self, block_idx: int) -> Callable:
        """Create hook for AdaLayerNorm to capture gate values."""
        def hook(module, inputs, outputs):
            if not self._enabled:
                return
            
            # AdaLayerNorm returns (x, gate_msa, shift_mlp, scale_mlp, gate_mlp)
            if isinstance(outputs, tuple) and len(outputs) >= 5:
                _, gate_msa, _, _, gate_mlp = outputs[:5]
                
                if block_idx not in self._data.gate_values:
                    self._data.gate_values[block_idx] = {}
                
                if ProbeLocation.GATE_MSA in self.config.probe_locations:
                    self._data.gate_values[block_idx]['gate_msa'] = \
                        self._process_tensor(gate_msa)
                
                if ProbeLocation.GATE_MLP in self.config.probe_locations:
                    self._data.gate_values[block_idx]['gate_mlp'] = \
                        self._process_tensor(gate_mlp)
        
        return hook
    
    def _setup_attention_score_hook(self, attn_module: nn.Module, block_idx: int):
        """Setup hook to capture attention scores (requires modifying attention)."""
        # Note: This requires the attention module to expose scores
        # For now, we'll capture Q, K, V projections and compute scores
        if hasattr(attn_module, 'to_q'):
            # Store original forward
            original_forward = attn_module.forward
            probe = self
            
            def hooked_forward(*args, **kwargs):
                result = original_forward(*args, **kwargs)
                if probe._enabled and hasattr(attn_module, '_last_attention_scores'):
                    probe._data.attention_patterns[block_idx] = \
                        probe._process_tensor(attn_module._last_attention_scores)
                return result
            
            # Note: Full implementation would require deeper integration
            # For now, we capture what's available through standard hooks
    
    def _process_tensor(self, x: torch.Tensor) -> torch.Tensor:
        """Process tensor according to config (subsampling, truncation, detach)."""
        # Subsample sequence
        if self.config.subsample_rate > 1:
            x = x[:, ::self.config.subsample_rate, :]
        
        # Truncate sequence
        if self.config.max_sequence_length is not None:
            x = x[:, :self.config.max_sequence_length, :]
        
        # Detach from graph
        if self.config.detach_tensors:
            x = x.detach()
        
        # Clone to avoid issues with in-place operations
        return x.clone()
    
    def enable(self):
        """Enable probing."""
        if not self._hooks:
            self._setup_hooks()
        self._enabled = True
        self.reset_data()
    
    def disable(self):
        """Disable probing (keeps hooks registered)."""
        self._enabled = False
    
    def remove_hooks(self):
        """Remove all registered hooks."""
        for hook in self._hooks:
            hook.remove()
        self._hooks = []
        self._enabled = False
    
    def reset_data(self):
        """Reset captured data."""
        self._data = ProbeData()
    
    def get_data(self) -> ProbeData:
        """Get captured probe data."""
        return self._data
    
    def save_snapshot(self, ode_time: float = 0.0):
        """Save current data as a snapshot in trajectory history."""
        import copy
        self._data.ode_time = ode_time
        self._trajectory_history.append(copy.deepcopy(self._data))
        self.reset_data()
    
    def get_trajectory_history(self) -> list[ProbeData]:
        """Get all saved snapshots."""
        return self._trajectory_history
    
    def clear_trajectory_history(self):
        """Clear trajectory history."""
        self._trajectory_history = []
    
    def extract_residual_stream(self, input_x: torch.Tensor) -> dict[int, torch.Tensor]:
        """
        Extract residual stream analysis.
        
        The residual stream shows how information accumulates through
        the network. This is key for understanding where hallucination
        content is introduced.
        
        Args:
            input_x: Input to the transformer
        
        Returns:
            Dictionary mapping block index to residual contribution
        """
        residual_stream = {}
        prev_output = input_x
        
        for block_idx, activations in sorted(self._data.block_activations.items()):
            if ProbeLocation.BLOCK_OUTPUT in activations:
                curr_output = activations[ProbeLocation.BLOCK_OUTPUT]
                # Residual contribution is the difference
                residual_stream[block_idx] = curr_output - prev_output
                prev_output = curr_output
        
        return residual_stream
    
    def compute_attention_entropy(self) -> dict[int, torch.Tensor]:
        """
        Compute attention entropy for each probed block.
        
        High entropy indicates diffuse attention (uncertainty),
        low entropy indicates focused attention (confident retrieval).
        Changes in entropy patterns may indicate hallucination.
        
        Returns:
            Dictionary mapping block index to attention entropy
        """
        entropy_dict = {}
        
        for block_idx, attn_pattern in self._data.attention_patterns.items():
            # attn_pattern shape: [batch, heads, query_len, key_len]
            # Compute entropy along key dimension
            attn_probs = attn_pattern + 1e-10  # Avoid log(0)
            entropy = -(attn_probs * attn_probs.log()).sum(dim=-1)
            entropy_dict[block_idx] = entropy.mean(dim=1)  # Average over heads
        
        return entropy_dict
    
    def compute_gate_statistics(self) -> dict[str, dict[int, dict[str, float]]]:
        """
        Compute statistics on gate values.
        
        Gate values control information flow. Anomalous gate patterns
        may correlate with hallucination emergence.
        
        Returns:
            Statistics for each gate type and block
        """
        stats = {'gate_msa': {}, 'gate_mlp': {}}
        
        for block_idx, gates in self._data.gate_values.items():
            for gate_name, gate_tensor in gates.items():
                if gate_name not in stats:
                    stats[gate_name] = {}
                
                stats[gate_name][block_idx] = {
                    'mean': gate_tensor.mean().item(),
                    'std': gate_tensor.std().item(),
                    'min': gate_tensor.min().item(),
                    'max': gate_tensor.max().item(),
                    'sparsity': (gate_tensor.abs() < 0.1).float().mean().item(),
                }
        
        return stats


class FlowVectorProbe:
    """
    Specialized probe for capturing flow vectors during ODE integration.
    
    This probe tracks the predicted flow direction at each ODE step,
    enabling visualization of the vector field that guides generation.
    """
    
    def __init__(self, model: nn.Module):
        """
        Initialize flow vector probe.
        
        Args:
            model: CFM model to probe
        """
        self.model = model
        self.flow_vectors: list[torch.Tensor] = []
        self.time_steps: list[float] = []
        self.latent_states: list[torch.Tensor] = []
        self._original_fn = None
    
    def wrap_ode_fn(self, fn: Callable) -> Callable:
        """
        Wrap the ODE function to capture flow vectors.
        
        Args:
            fn: Original ODE function f(t, x) -> flow
        
        Returns:
            Wrapped function that records flow vectors
        """
        self._original_fn = fn
        
        def wrapped_fn(t, x):
            flow = fn(t, x)
            
            # Record
            t_val = t.item() if t.ndim == 0 else t[0].item()
            self.time_steps.append(t_val)
            self.latent_states.append(x.detach().cpu().clone())
            self.flow_vectors.append(flow.detach().cpu().clone())
            
            return flow
        
        return wrapped_fn
    
    def reset(self):
        """Reset recorded data."""
        self.flow_vectors = []
        self.time_steps = []
        self.latent_states = []
    
    def get_flow_field_data(self) -> dict:
        """
        Get flow field data for visualization.
        
        Returns:
            Dictionary with:
            - positions: Latent positions at each time step
            - flows: Flow vectors at each position
            - times: ODE time values
        """
        if not self.flow_vectors:
            return {'positions': None, 'flows': None, 'times': None}
        
        return {
            'positions': torch.stack(self.latent_states),
            'flows': torch.stack(self.flow_vectors),
            'times': torch.tensor(self.time_steps),
        }
    
    def compute_flow_statistics(self) -> dict:
        """
        Compute statistics on captured flow vectors.
        
        Returns:
            Dictionary with flow statistics
        """
        if not self.flow_vectors:
            return {}
        
        flows = torch.stack(self.flow_vectors)
        
        # Compute magnitudes
        magnitudes = flows.norm(dim=-1)
        
        # Compute directional consistency (cosine similarity between consecutive flows)
        if len(flows) > 1:
            cos_sims = []
            for i in range(len(flows) - 1):
                f1 = flows[i].flatten()
                f2 = flows[i + 1].flatten()
                cos_sim = (f1 * f2).sum() / (f1.norm() * f2.norm() + 1e-8)
                cos_sims.append(cos_sim.item())
            directional_consistency = sum(cos_sims) / len(cos_sims)
        else:
            directional_consistency = 1.0
        
        return {
            'mean_magnitude': magnitudes.mean().item(),
            'std_magnitude': magnitudes.std().item(),
            'max_magnitude': magnitudes.max().item(),
            'directional_consistency': directional_consistency,
            'num_steps': len(self.flow_vectors),
            'time_range': (min(self.time_steps), max(self.time_steps)),
        }


class ComparativeProbe:
    """
    Probe for comparing clean vs hallucinated dynamics.
    
    This probe enables side-by-side analysis of how model dynamics
    differ between normal generation and hallucination-injected generation.
    """
    
    def __init__(self, model: nn.Module, probe_config: ProbeConfig):
        """
        Initialize comparative probe.
        
        Args:
            model: CFM model
            probe_config: Configuration for probing
        """
        self.model = model
        self.config = probe_config
        self.clean_probe = DynamicsProbe(model, probe_config)
        self.hallucinated_probe = DynamicsProbe(model, probe_config)
        
        self.clean_data: Optional[ProbeData] = None
        self.hallucinated_data: Optional[ProbeData] = None
    
    def capture_clean(self, forward_fn: Callable):
        """Capture clean dynamics."""
        self.clean_probe.enable()
        forward_fn()
        self.clean_data = self.clean_probe.get_data()
        self.clean_probe.disable()
    
    def capture_hallucinated(self, forward_fn: Callable):
        """Capture hallucinated dynamics."""
        self.hallucinated_probe.enable()
        forward_fn()
        self.hallucinated_data = self.hallucinated_probe.get_data()
        self.hallucinated_probe.disable()
    
    def compute_divergence(self) -> dict[int, dict[str, float]]:
        """
        Compute divergence metrics between clean and hallucinated dynamics.
        
        Returns:
            Per-block divergence metrics
        """
        if self.clean_data is None or self.hallucinated_data is None:
            return {}
        
        divergence = {}
        
        for block_idx in self.clean_data.block_activations:
            if block_idx not in self.hallucinated_data.block_activations:
                continue
            
            clean_act = self.clean_data.block_activations[block_idx]
            hall_act = self.hallucinated_data.block_activations[block_idx]
            
            if ProbeLocation.BLOCK_OUTPUT in clean_act and \
               ProbeLocation.BLOCK_OUTPUT in hall_act:
                clean_out = clean_act[ProbeLocation.BLOCK_OUTPUT]
                hall_out = hall_act[ProbeLocation.BLOCK_OUTPUT]
                
                # L2 distance
                l2_dist = (clean_out - hall_out).norm(dim=-1).mean().item()
                
                # Cosine distance
                cos_sim = (clean_out * hall_out).sum(dim=-1) / \
                         (clean_out.norm(dim=-1) * hall_out.norm(dim=-1) + 1e-8)
                cos_dist = (1 - cos_sim.mean()).item()
                
                # Relative magnitude change
                clean_mag = clean_out.norm(dim=-1).mean().item()
                hall_mag = hall_out.norm(dim=-1).mean().item()
                mag_change = (hall_mag - clean_mag) / (clean_mag + 1e-8)
                
                divergence[block_idx] = {
                    'l2_distance': l2_dist,
                    'cosine_distance': cos_dist,
                    'magnitude_change': mag_change,
                }
        
        return divergence
    
    def cleanup(self):
        """Remove all hooks."""
        self.clean_probe.remove_hooks()
        self.hallucinated_probe.remove_hooks()
