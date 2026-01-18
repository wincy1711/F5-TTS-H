"""
Trajectory Analysis Module

Provides tools for analyzing ODE trajectories in flow-matching models.
Key capabilities:
- Trajectory capture during sampling
- Flow field analysis
- Phase space visualization preparation
- Divergence detection
- Stability analysis

Theoretical Background:
    In flow matching, generation proceeds by integrating an ODE:
        dx/dt = v(x, t, c)
    where v is the learned velocity field conditioned on c.
    
    Hallucination can be understood as the trajectory entering regions
    where v(x, t, c) generates structure not implied by c. This module
    enables analysis of these dynamics.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional, Union

import torch
import torch.nn as nn
import numpy as np


@dataclass
class TrajectoryData:
    """
    Container for ODE trajectory data.
    
    Attributes:
        latent_states: Sequence of latent states [num_steps, batch, seq_len, dim]
        flow_vectors: Predicted flow at each state [num_steps, batch, seq_len, dim]
        time_steps: ODE time values [num_steps]
        conditioning_mask: Mask indicating conditioned regions [batch, seq_len]
        metadata: Additional information (model config, intervention params, etc.)
    """
    latent_states: torch.Tensor = None
    flow_vectors: torch.Tensor = None
    time_steps: torch.Tensor = None
    conditioning_mask: Optional[torch.Tensor] = None
    metadata: dict = field(default_factory=dict)
    
    @property
    def num_steps(self) -> int:
        """Number of ODE steps."""
        return len(self.time_steps) if self.time_steps is not None else 0
    
    @property
    def batch_size(self) -> int:
        """Batch size."""
        if self.latent_states is not None:
            return self.latent_states.shape[1]
        return 0
    
    @property
    def seq_len(self) -> int:
        """Sequence length."""
        if self.latent_states is not None:
            return self.latent_states.shape[2]
        return 0
    
    @property
    def dim(self) -> int:
        """Feature dimension."""
        if self.latent_states is not None:
            return self.latent_states.shape[3]
        return 0
    
    def get_state_at_time(self, t: float) -> torch.Tensor:
        """Get latent state closest to specified time."""
        if self.time_steps is None or self.latent_states is None:
            return None
        
        idx = (self.time_steps - t).abs().argmin()
        return self.latent_states[idx]
    
    def get_flow_at_time(self, t: float) -> torch.Tensor:
        """Get flow vector closest to specified time."""
        if self.time_steps is None or self.flow_vectors is None:
            return None
        
        idx = (self.time_steps - t).abs().argmin()
        return self.flow_vectors[idx]
    
    def slice_sequence(
        self, 
        start: int, 
        end: int
    ) -> 'TrajectoryData':
        """Extract trajectory for a subsequence."""
        return TrajectoryData(
            latent_states=self.latent_states[:, :, start:end, :] if self.latent_states is not None else None,
            flow_vectors=self.flow_vectors[:, :, start:end, :] if self.flow_vectors is not None else None,
            time_steps=self.time_steps,
            conditioning_mask=self.conditioning_mask[:, start:end] if self.conditioning_mask is not None else None,
            metadata=self.metadata,
        )
    
    def get_conditioned_trajectory(self) -> 'TrajectoryData':
        """Extract trajectory only for conditioned regions."""
        if self.conditioning_mask is None:
            return self
        
        # Get indices of conditioned positions
        # This assumes batch size 1 for simplicity
        mask = self.conditioning_mask[0]
        return TrajectoryData(
            latent_states=self.latent_states[:, :, mask, :] if self.latent_states is not None else None,
            flow_vectors=self.flow_vectors[:, :, mask, :] if self.flow_vectors is not None else None,
            time_steps=self.time_steps,
            conditioning_mask=None,
            metadata={**self.metadata, 'region': 'conditioned'},
        )
    
    def get_generated_trajectory(self) -> 'TrajectoryData':
        """Extract trajectory only for generated (unconditioned) regions."""
        if self.conditioning_mask is None:
            return self
        
        mask = ~self.conditioning_mask[0]
        return TrajectoryData(
            latent_states=self.latent_states[:, :, mask, :] if self.latent_states is not None else None,
            flow_vectors=self.flow_vectors[:, :, mask, :] if self.flow_vectors is not None else None,
            time_steps=self.time_steps,
            conditioning_mask=None,
            metadata={**self.metadata, 'region': 'generated'},
        )
    
    def to_numpy(self) -> 'TrajectoryData':
        """Convert tensors to numpy arrays."""
        return TrajectoryData(
            latent_states=self.latent_states.numpy() if isinstance(self.latent_states, torch.Tensor) else self.latent_states,
            flow_vectors=self.flow_vectors.numpy() if isinstance(self.flow_vectors, torch.Tensor) else self.flow_vectors,
            time_steps=self.time_steps.numpy() if isinstance(self.time_steps, torch.Tensor) else self.time_steps,
            conditioning_mask=self.conditioning_mask.numpy() if isinstance(self.conditioning_mask, torch.Tensor) else self.conditioning_mask,
            metadata=self.metadata,
        )
    
    def save(self, path: str):
        """Save trajectory data to file."""
        data = {
            'latent_states': self.latent_states,
            'flow_vectors': self.flow_vectors,
            'time_steps': self.time_steps,
            'conditioning_mask': self.conditioning_mask,
            'metadata': self.metadata,
        }
        torch.save(data, path)
    
    @classmethod
    def load(cls, path: str) -> 'TrajectoryData':
        """Load trajectory data from file."""
        data = torch.load(path, weights_only=False)
        return cls(**data)


class TrajectoryAnalyzer:
    """
    Analyzes ODE trajectories for hallucination dynamics.
    
    This class provides tools for understanding the generation dynamics
    through the lens of flow-matching ODEs. Key analyses include:
    - Flow field characteristics (magnitude, direction, stability)
    - Trajectory divergence from conditioning
    - Phase transitions in generation
    - Temporal patterns of hallucination emergence
    
    Theory:
        Flow matching models learn to transport a prior distribution
        (noise) to the data distribution. The trajectory x(t) follows
        the learned velocity field v(x, t, c). Hallucination occurs
        when the model generates coherent structure not supported by c.
        
        We can detect this by analyzing:
        1. Flow direction relative to conditioning gradient
        2. Trajectory stability (Lyapunov exponents)
        3. Information geometry (Fisher information)
    
    Example:
        >>> analyzer = TrajectoryAnalyzer()
        >>> trajectory_data = analyzer.capture_trajectory(model, cond, text, duration)
        >>> divergence = analyzer.compute_trajectory_divergence(trajectory_data)
        >>> stability = analyzer.compute_stability_metrics(trajectory_data)
    """
    
    def __init__(self):
        """Initialize the trajectory analyzer."""
        self._captured_states = []
        self._captured_flows = []
        self._captured_times = []
    
    def capture_trajectory(
        self,
        model: nn.Module,
        cond: torch.Tensor,
        text: Union[list[str], torch.Tensor],
        duration: Union[int, torch.Tensor],
        **sample_kwargs
    ) -> TrajectoryData:
        """
        Capture full ODE trajectory during sampling.
        
        Args:
            model: CFM model
            cond: Conditioning audio
            text: Text conditioning
            duration: Target duration
            **sample_kwargs: Additional arguments for model.sample()
        
        Returns:
            TrajectoryData containing the full trajectory
        """
        # Reset capture buffers
        self._captured_states = []
        self._captured_flows = []
        self._captured_times = []
        
        # Get the original ODE function from the model's sample method
        # We need to wrap it to capture states
        original_sample = model.sample
        
        # The CFM model already returns trajectory, so we just use it
        output, trajectory = model.sample(
            cond=cond,
            text=text,
            duration=duration,
            **sample_kwargs
        )
        
        # trajectory shape: [num_steps+1, batch, seq_len, dim]
        num_steps = trajectory.shape[0] - 1
        
        # Compute flow vectors (finite difference approximation)
        # This is approximate since we don't have access to the actual predicted flow
        flow_vectors = []
        for i in range(num_steps):
            dt = 1.0 / num_steps
            flow = (trajectory[i+1] - trajectory[i]) / dt
            flow_vectors.append(flow)
        
        if flow_vectors:
            flow_vectors = torch.stack(flow_vectors)
        else:
            flow_vectors = None
        
        # Create time steps
        time_steps = torch.linspace(0, 1, num_steps + 1, device=trajectory.device)
        
        # Determine conditioning mask
        # In F5-TTS, conditioned regions are where cond != 0
        if cond.ndim == 3:  # [batch, seq, dim]
            conditioning_mask = (cond.abs().sum(dim=-1) > 0)
        else:
            conditioning_mask = None
        
        return TrajectoryData(
            latent_states=trajectory.cpu(),
            flow_vectors=flow_vectors.cpu() if flow_vectors is not None else None,
            time_steps=time_steps.cpu(),
            conditioning_mask=conditioning_mask.cpu() if conditioning_mask is not None else None,
            metadata={
                'num_steps': num_steps,
                'duration': duration if isinstance(duration, int) else duration.tolist(),
            }
        )
    
    def compute_flow_statistics(
        self, 
        trajectory: TrajectoryData
    ) -> dict:
        """
        Compute statistics on flow vectors.
        
        Args:
            trajectory: Trajectory data to analyze
        
        Returns:
            Dictionary of flow statistics
        """
        if trajectory.flow_vectors is None:
            return {}
        
        flows = trajectory.flow_vectors  # [num_steps, batch, seq, dim]
        
        # Magnitude statistics
        magnitudes = flows.norm(dim=-1)  # [num_steps, batch, seq]
        
        # Per-timestep statistics
        per_step_stats = []
        for t in range(len(magnitudes)):
            per_step_stats.append({
                'time': trajectory.time_steps[t].item() if t < len(trajectory.time_steps) else t / len(magnitudes),
                'mean_magnitude': magnitudes[t].mean().item(),
                'std_magnitude': magnitudes[t].std().item(),
                'max_magnitude': magnitudes[t].max().item(),
            })
        
        # Overall statistics
        overall_stats = {
            'global_mean_magnitude': magnitudes.mean().item(),
            'global_std_magnitude': magnitudes.std().item(),
            'magnitude_range': (magnitudes.min().item(), magnitudes.max().item()),
            'per_step_stats': per_step_stats,
        }
        
        # Directional consistency (cosine similarity between consecutive steps)
        if len(flows) > 1:
            cos_sims = []
            for i in range(len(flows) - 1):
                f1 = flows[i].flatten()
                f2 = flows[i + 1].flatten()
                cos_sim = (f1 * f2).sum() / (f1.norm() * f2.norm() + 1e-8)
                cos_sims.append(cos_sim.item())
            overall_stats['directional_consistency'] = sum(cos_sims) / len(cos_sims)
            overall_stats['consistency_per_step'] = cos_sims
        
        return overall_stats
    
    def compute_trajectory_divergence(
        self, 
        trajectory: TrajectoryData,
        reference_trajectory: Optional[TrajectoryData] = None
    ) -> dict:
        """
        Compute divergence metrics for the trajectory.
        
        If reference_trajectory is provided, computes divergence between them.
        Otherwise, computes internal divergence metrics.
        
        Args:
            trajectory: Trajectory to analyze
            reference_trajectory: Optional reference for comparison
        
        Returns:
            Dictionary of divergence metrics
        """
        states = trajectory.latent_states  # [num_steps, batch, seq, dim]
        
        if reference_trajectory is not None:
            ref_states = reference_trajectory.latent_states
            
            # Compute per-step divergence
            divergences = []
            for t in range(min(len(states), len(ref_states))):
                l2_div = (states[t] - ref_states[t]).norm(dim=-1).mean().item()
                
                # Cosine divergence
                cos_sim = (states[t] * ref_states[t]).sum(dim=-1) / \
                         (states[t].norm(dim=-1) * ref_states[t].norm(dim=-1) + 1e-8)
                cos_div = (1 - cos_sim.mean()).item()
                
                divergences.append({
                    'time': trajectory.time_steps[t].item(),
                    'l2_divergence': l2_div,
                    'cosine_divergence': cos_div,
                })
            
            return {
                'per_step_divergence': divergences,
                'total_l2_divergence': sum(d['l2_divergence'] for d in divergences),
                'max_l2_divergence': max(d['l2_divergence'] for d in divergences),
                'divergence_increase_rate': (divergences[-1]['l2_divergence'] - divergences[0]['l2_divergence']) / len(divergences) if divergences else 0,
            }
        
        else:
            # Internal divergence: how much the trajectory deviates from linear interpolation
            start_state = states[0]
            end_state = states[-1]
            
            deviations = []
            for t in range(len(states)):
                # Linear interpolation
                alpha = t / (len(states) - 1)
                linear_state = (1 - alpha) * start_state + alpha * end_state
                
                deviation = (states[t] - linear_state).norm(dim=-1).mean().item()
                deviations.append({
                    'time': trajectory.time_steps[t].item() if t < len(trajectory.time_steps) else alpha,
                    'deviation_from_linear': deviation,
                })
            
            return {
                'per_step_deviation': deviations,
                'max_deviation': max(d['deviation_from_linear'] for d in deviations),
                'mean_deviation': sum(d['deviation_from_linear'] for d in deviations) / len(deviations),
            }
    
    def compute_stability_metrics(
        self, 
        trajectory: TrajectoryData
    ) -> dict:
        """
        Compute stability metrics (approximate Lyapunov exponents).
        
        Stability analysis helps understand whether small perturbations
        (like those introduced by hallucination injection) will grow
        or decay over the trajectory.
        
        Args:
            trajectory: Trajectory to analyze
        
        Returns:
            Dictionary of stability metrics
        """
        states = trajectory.latent_states
        
        if len(states) < 3:
            return {'insufficient_data': True}
        
        # Compute local expansion rates
        expansion_rates = []
        for t in range(1, len(states) - 1):
            # Finite difference approximation of local expansion
            dx = states[t + 1] - states[t - 1]
            x = states[t]
            
            # Local expansion rate (normalized)
            rate = dx.norm(dim=-1) / (x.norm(dim=-1) + 1e-8)
            expansion_rates.append(rate.mean().item())
        
        # Approximate largest Lyapunov exponent
        mean_expansion = sum(expansion_rates) / len(expansion_rates)
        
        # Check for stability transitions
        stable_steps = sum(1 for r in expansion_rates if r < 1.0)
        unstable_steps = len(expansion_rates) - stable_steps
        
        return {
            'mean_expansion_rate': mean_expansion,
            'max_expansion_rate': max(expansion_rates),
            'min_expansion_rate': min(expansion_rates),
            'expansion_rates': expansion_rates,
            'stable_fraction': stable_steps / len(expansion_rates) if expansion_rates else 1.0,
            'approximate_lyapunov': np.log(mean_expansion + 1e-8),
        }
    
    def detect_phase_transitions(
        self, 
        trajectory: TrajectoryData,
        threshold: float = 2.0
    ) -> list[dict]:
        """
        Detect sudden changes (phase transitions) in the trajectory.
        
        Phase transitions may indicate moments when hallucination
        emerges or when the model switches between generation modes.
        
        Args:
            trajectory: Trajectory to analyze
            threshold: Sensitivity threshold for detecting transitions
        
        Returns:
            List of detected transitions with metadata
        """
        states = trajectory.latent_states
        
        if len(states) < 3:
            return []
        
        transitions = []
        
        # Compute velocity and acceleration
        velocities = []
        for t in range(len(states) - 1):
            v = (states[t + 1] - states[t]).norm(dim=-1).mean()
            velocities.append(v.item())
        
        # Detect sudden changes in velocity (acceleration spikes)
        mean_vel = sum(velocities) / len(velocities)
        std_vel = np.std(velocities)
        
        for t in range(1, len(velocities)):
            accel = abs(velocities[t] - velocities[t-1])
            if accel > threshold * std_vel:
                transitions.append({
                    'time_index': t,
                    'time': trajectory.time_steps[t].item() if t < len(trajectory.time_steps) else t / len(states),
                    'acceleration_magnitude': accel,
                    'velocity_before': velocities[t-1],
                    'velocity_after': velocities[t],
                    'type': 'acceleration_spike',
                })
        
        # Detect direction changes
        for t in range(1, len(states) - 1):
            v1 = states[t] - states[t-1]
            v2 = states[t+1] - states[t]
            
            cos_sim = (v1 * v2).sum() / (v1.norm() * v2.norm() + 1e-8)
            cos_sim = cos_sim.mean().item()
            
            if cos_sim < 0:  # Direction reversal
                transitions.append({
                    'time_index': t,
                    'time': trajectory.time_steps[t].item() if t < len(trajectory.time_steps) else t / len(states),
                    'cosine_similarity': cos_sim,
                    'type': 'direction_reversal',
                })
        
        return transitions
    
    def compute_information_flow(
        self, 
        trajectory: TrajectoryData
    ) -> dict:
        """
        Analyze information flow through the trajectory.
        
        This helps understand how conditioning information propagates
        and where internally-generated information emerges.
        
        Args:
            trajectory: Trajectory to analyze
        
        Returns:
            Dictionary of information flow metrics
        """
        states = trajectory.latent_states
        
        # Compute mutual information proxy (correlation-based)
        # Between conditioned and generated regions
        if trajectory.conditioning_mask is not None:
            cond_traj = trajectory.get_conditioned_trajectory()
            gen_traj = trajectory.get_generated_trajectory()
            
            if cond_traj.latent_states is not None and gen_traj.latent_states is not None:
                correlations = []
                for t in range(len(states)):
                    cond_state = cond_traj.latent_states[t].flatten()
                    gen_state = gen_traj.latent_states[t].flatten()
                    
                    # Truncate to match sizes
                    min_len = min(len(cond_state), len(gen_state))
                    cond_state = cond_state[:min_len]
                    gen_state = gen_state[:min_len]
                    
                    corr = torch.corrcoef(torch.stack([cond_state, gen_state]))[0, 1]
                    correlations.append(corr.item() if not torch.isnan(corr) else 0.0)
                
                return {
                    'cond_gen_correlation': correlations,
                    'mean_correlation': sum(correlations) / len(correlations),
                    'correlation_trend': correlations[-1] - correlations[0] if correlations else 0,
                }
        
        return {'no_conditioning_mask': True}
    
    def export_for_visualization(
        self, 
        trajectory: TrajectoryData,
        subsample_steps: int = 10,
        subsample_positions: int = 100
    ) -> dict:
        """
        Export trajectory data in a format suitable for visualization.
        
        Args:
            trajectory: Trajectory to export
            subsample_steps: Number of time steps to include
            subsample_positions: Number of sequence positions to include
        
        Returns:
            Dictionary with visualization-ready data
        """
        states = trajectory.latent_states
        flows = trajectory.flow_vectors
        times = trajectory.time_steps
        
        # Subsample time steps
        if len(states) > subsample_steps:
            step_indices = torch.linspace(0, len(states) - 1, subsample_steps).long()
            states = states[step_indices]
            if flows is not None and len(flows) > 0:
                flow_indices = step_indices[:-1]  # flows has one less element
                flow_indices = flow_indices[flow_indices < len(flows)]
                flows = flows[flow_indices] if len(flow_indices) > 0 else None
            times = times[step_indices]
        
        # Subsample positions
        seq_len = states.shape[2]
        if seq_len > subsample_positions:
            pos_indices = torch.linspace(0, seq_len - 1, subsample_positions).long()
            states = states[:, :, pos_indices, :]
            if flows is not None:
                flows = flows[:, :, pos_indices, :]
        
        # Convert to numpy for plotting
        return {
            'positions': states.numpy(),  # [steps, batch, pos, dim]
            'flows': flows.numpy() if flows is not None else None,
            'times': times.numpy(),
            'conditioning_mask': trajectory.conditioning_mask.numpy() if trajectory.conditioning_mask is not None else None,
            'metadata': trajectory.metadata,
        }
