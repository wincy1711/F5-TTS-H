"""
Visualization Module

Provides static visualization tools for hallucination dynamics:
- Scatter plots of projected latents
- Quiver plots for flow vectors
- 2D and 3D trajectory visualizations
- Comparison plots (clean vs hallucinated)
- Per-block activation visualizations

Design Philosophy:
    Visualization is the primary scientific output. Every plot should
    enable the researcher to see where the model starts to invent
    structure and how it propagates.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Union, Callable
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.colors import Normalize
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.patches as mpatches


class ColorScheme(Enum):
    """Available color schemes for visualization."""
    TIME = "time"  # Color by ODE time
    BLOCK = "block"  # Color by block index
    CONDITION = "condition"  # Color by conditioned vs generated
    HALLUCINATION = "hallucination"  # Color by hallucination strength
    DIVERGENCE = "divergence"  # Color by divergence from reference
    MAGNITUDE = "magnitude"  # Color by activation/flow magnitude


@dataclass
class VisualizationConfig:
    """
    Configuration for visualizations.
    
    Attributes:
        figsize: Figure size (width, height)
        dpi: Resolution
        color_scheme: How to color points/vectors
        cmap: Matplotlib colormap name
        alpha: Transparency (0-1)
        point_size: Size of scatter points
        arrow_scale: Scale factor for quiver arrows
        show_colorbar: Whether to show colorbar
        show_legend: Whether to show legend
        title_fontsize: Title font size
        label_fontsize: Axis label font size
        style: Matplotlib style ('default', 'seaborn', 'dark_background', etc.)
    """
    figsize: tuple[float, float] = (10, 8)
    dpi: int = 150
    color_scheme: ColorScheme = ColorScheme.TIME
    cmap: str = "viridis"
    alpha: float = 0.7
    point_size: float = 20.0
    arrow_scale: float = 1.0
    show_colorbar: bool = True
    show_legend: bool = True
    title_fontsize: int = 14
    label_fontsize: int = 12
    style: str = "default"
    grid: bool = True
    tight_layout: bool = True


class Visualizer:
    """
    Main visualization class for hallucination dynamics.
    
    Provides methods for creating various plots that reveal
    the internal dynamics of flow-matching models during generation.
    
    Interpretation Guide:
        - Scatter plots: Show where samples cluster in latent space.
          Separation between clean and hallucinated suggests
          distinct generation modes.
        
        - Quiver plots: Show flow direction and magnitude.
          Diverging arrows indicate unstable dynamics.
          Convergent arrows indicate attractor behavior.
        
        - Trajectory plots: Show how generation evolves over time.
          Smooth curves suggest stable generation.
          Sharp turns may indicate phase transitions.
    
    Example:
        >>> config = VisualizationConfig(color_scheme=ColorScheme.TIME)
        >>> viz = Visualizer(config)
        >>> fig = viz.plot_trajectory_2d(projected_data)
        >>> viz.save_figure(fig, "trajectory.png")
    """
    
    def __init__(self, config: VisualizationConfig = None):
        """
        Initialize visualizer.
        
        Args:
            config: Visualization configuration
        """
        self.config = config or VisualizationConfig()
        
        # Set matplotlib style
        if self.config.style != "default":
            try:
                plt.style.use(self.config.style)
            except:
                pass
    
    def _create_figure(
        self, 
        dim: int = 2,
        figsize: tuple = None
    ) -> tuple[plt.Figure, plt.Axes]:
        """Create figure and axes."""
        figsize = figsize or self.config.figsize
        fig = plt.figure(figsize=figsize, dpi=self.config.dpi)
        
        if dim == 3:
            ax = fig.add_subplot(111, projection='3d')
        else:
            ax = fig.add_subplot(111)
        
        if self.config.grid and dim == 2:
            ax.grid(True, alpha=0.3)
        
        return fig, ax
    
    def _get_colors(
        self,
        data: dict,
        n_points: int,
        custom_values: np.ndarray = None
    ) -> tuple[np.ndarray, str]:
        """Get colors based on color scheme."""
        if custom_values is not None:
            return custom_values, self.config.cmap
        
        if self.config.color_scheme == ColorScheme.TIME:
            times = data.get('times')
            if times is not None:
                # Expand times to match points
                positions = data.get('positions')
                if positions is not None:
                    n_steps = positions.shape[0]
                    n_pos = np.prod(positions.shape[1:-1])
                    colors = np.repeat(times, n_pos)
                else:
                    colors = times
            else:
                colors = np.linspace(0, 1, n_points)
            return colors, self.config.cmap
        
        elif self.config.color_scheme == ColorScheme.CONDITION:
            mask = data.get('conditioning_mask')
            if mask is not None:
                # Expand mask to match points
                colors = mask.flatten().astype(float)
            else:
                colors = np.zeros(n_points)
            return colors, "RdBu"
        
        elif self.config.color_scheme == ColorScheme.MAGNITUDE:
            positions = data.get('positions')
            if positions is not None:
                magnitudes = np.linalg.norm(positions, axis=-1).flatten()
                colors = magnitudes
            else:
                colors = np.zeros(n_points)
            return colors, self.config.cmap
        
        else:
            return np.linspace(0, 1, n_points), self.config.cmap
    
    def plot_scatter_2d(
        self,
        data: dict,
        title: str = "Latent Space Scatter",
        ax: plt.Axes = None,
        custom_colors: np.ndarray = None,
        labels: list[str] = None
    ) -> tuple[plt.Figure, plt.Axes]:
        """
        Create 2D scatter plot of projected latents.
        
        Args:
            data: Dictionary with 'positions' key [steps, batch, pos, 2]
            title: Plot title
            ax: Existing axes (optional)
            custom_colors: Custom color values
            labels: Labels for legend
        
        Returns:
            Figure and axes
        """
        if ax is None:
            fig, ax = self._create_figure(dim=2)
        else:
            fig = ax.figure
        
        positions = data['positions']
        
        # Flatten positions
        flat_pos = positions.reshape(-1, positions.shape[-1])
        n_points = len(flat_pos)
        
        # Get colors
        colors, cmap = self._get_colors(data, n_points, custom_colors)
        
        # Plot
        scatter = ax.scatter(
            flat_pos[:, 0], 
            flat_pos[:, 1],
            c=colors,
            cmap=cmap,
            s=self.config.point_size,
            alpha=self.config.alpha,
        )
        
        if self.config.show_colorbar:
            cbar = plt.colorbar(scatter, ax=ax)
            cbar.set_label(self.config.color_scheme.value.capitalize())
        
        ax.set_xlabel("Dimension 1", fontsize=self.config.label_fontsize)
        ax.set_ylabel("Dimension 2", fontsize=self.config.label_fontsize)
        ax.set_title(title, fontsize=self.config.title_fontsize)
        
        if self.config.tight_layout:
            fig.tight_layout()
        
        return fig, ax
    
    def plot_scatter_3d(
        self,
        data: dict,
        title: str = "Latent Space Scatter (3D)",
        ax: plt.Axes = None,
        custom_colors: np.ndarray = None,
        elevation: float = 30,
        azimuth: float = 45
    ) -> tuple[plt.Figure, plt.Axes]:
        """
        Create 3D scatter plot of projected latents.
        
        Args:
            data: Dictionary with 'positions' key [steps, batch, pos, 3]
            title: Plot title
            ax: Existing 3D axes (optional)
            custom_colors: Custom color values
            elevation: View elevation angle
            azimuth: View azimuth angle
        
        Returns:
            Figure and axes
        """
        if ax is None:
            fig, ax = self._create_figure(dim=3)
        else:
            fig = ax.figure
        
        positions = data['positions']
        
        # Flatten positions
        flat_pos = positions.reshape(-1, positions.shape[-1])
        n_points = len(flat_pos)
        
        # Get colors
        colors, cmap = self._get_colors(data, n_points, custom_colors)
        
        # Plot
        scatter = ax.scatter(
            flat_pos[:, 0], 
            flat_pos[:, 1],
            flat_pos[:, 2],
            c=colors,
            cmap=cmap,
            s=self.config.point_size,
            alpha=self.config.alpha,
        )
        
        ax.view_init(elev=elevation, azim=azimuth)
        
        if self.config.show_colorbar:
            cbar = plt.colorbar(scatter, ax=ax, shrink=0.6)
            cbar.set_label(self.config.color_scheme.value.capitalize())
        
        ax.set_xlabel("Dim 1", fontsize=self.config.label_fontsize)
        ax.set_ylabel("Dim 2", fontsize=self.config.label_fontsize)
        ax.set_zlabel("Dim 3", fontsize=self.config.label_fontsize)
        ax.set_title(title, fontsize=self.config.title_fontsize)
        
        return fig, ax
    
    def plot_quiver_2d(
        self,
        data: dict,
        title: str = "Flow Vector Field",
        ax: plt.Axes = None,
        subsample: int = 1,
        normalize_arrows: bool = True
    ) -> tuple[plt.Figure, plt.Axes]:
        """
        Create 2D quiver plot showing flow vectors.
        
        Args:
            data: Dictionary with 'positions' and 'flows' keys
            title: Plot title
            ax: Existing axes (optional)
            subsample: Subsample factor for arrow density
            normalize_arrows: Whether to normalize arrow lengths
        
        Returns:
            Figure and axes
        """
        if ax is None:
            fig, ax = self._create_figure(dim=2)
        else:
            fig = ax.figure
        
        positions = data['positions']
        flows = data.get('flows')
        
        if flows is None:
            # No flow data, just plot positions
            return self.plot_scatter_2d(data, title, ax)
        
        # Match dimensions (flows has one less time step)
        min_steps = min(len(positions), len(flows))
        positions = positions[:min_steps]
        flows = flows[:min_steps]
        
        # Flatten and subsample
        flat_pos = positions.reshape(-1, positions.shape[-1])[::subsample]
        flat_flow = flows.reshape(-1, flows.shape[-1])[::subsample]
        n_points = len(flat_pos)
        
        # Normalize if requested
        if normalize_arrows:
            magnitudes = np.linalg.norm(flat_flow, axis=-1, keepdims=True)
            flat_flow = flat_flow / (magnitudes + 1e-8)
            color_values = magnitudes.squeeze()
        else:
            color_values = np.linalg.norm(flat_flow, axis=-1)
        
        # Get colors
        colors, cmap = self._get_colors(data, n_points, color_values)
        
        # Plot quiver
        quiver = ax.quiver(
            flat_pos[:, 0],
            flat_pos[:, 1],
            flat_flow[:, 0],
            flat_flow[:, 1],
            colors,
            cmap=cmap,
            alpha=self.config.alpha,
            scale=1.0 / self.config.arrow_scale if self.config.arrow_scale else None,
            scale_units='xy',
        )
        
        if self.config.show_colorbar:
            cbar = plt.colorbar(quiver, ax=ax)
            cbar.set_label("Flow Magnitude" if normalize_arrows else self.config.color_scheme.value.capitalize())
        
        ax.set_xlabel("Dimension 1", fontsize=self.config.label_fontsize)
        ax.set_ylabel("Dimension 2", fontsize=self.config.label_fontsize)
        ax.set_title(title, fontsize=self.config.title_fontsize)
        
        if self.config.tight_layout:
            fig.tight_layout()
        
        return fig, ax
    
    def plot_trajectory_2d(
        self,
        data: dict,
        title: str = "Generation Trajectory",
        ax: plt.Axes = None,
        show_arrows: bool = True,
        show_start_end: bool = True,
        sample_idx: int = 0,
        position_idx: int = 0
    ) -> tuple[plt.Figure, plt.Axes]:
        """
        Plot 2D trajectory for a specific position over time.
        
        Args:
            data: Dictionary with 'positions' [steps, batch, pos, 2]
            title: Plot title
            ax: Existing axes (optional)
            show_arrows: Whether to show direction arrows
            show_start_end: Whether to mark start/end points
            sample_idx: Which sample in batch to plot
            position_idx: Which position in sequence to plot
        
        Returns:
            Figure and axes
        """
        if ax is None:
            fig, ax = self._create_figure(dim=2)
        else:
            fig = ax.figure
        
        positions = data['positions']
        times = data.get('times', np.linspace(0, 1, len(positions)))
        
        # Extract single trajectory
        trajectory = positions[:, sample_idx, position_idx, :]  # [steps, 2]
        
        # Color by time
        norm = Normalize(vmin=0, vmax=1)
        colors = cm.get_cmap(self.config.cmap)(norm(times))
        
        # Plot trajectory segments
        for i in range(len(trajectory) - 1):
            ax.plot(
                [trajectory[i, 0], trajectory[i+1, 0]],
                [trajectory[i, 1], trajectory[i+1, 1]],
                color=colors[i],
                linewidth=2,
                alpha=self.config.alpha,
            )
        
        # Show direction arrows
        if show_arrows:
            arrow_indices = np.linspace(0, len(trajectory) - 2, min(10, len(trajectory) - 1)).astype(int)
            for i in arrow_indices:
                dx = trajectory[i+1, 0] - trajectory[i, 0]
                dy = trajectory[i+1, 1] - trajectory[i, 1]
                ax.annotate(
                    '',
                    xy=(trajectory[i+1, 0], trajectory[i+1, 1]),
                    xytext=(trajectory[i, 0], trajectory[i, 1]),
                    arrowprops=dict(
                        arrowstyle='->',
                        color=colors[i],
                        lw=1.5,
                    ),
                )
        
        # Mark start and end
        if show_start_end:
            ax.scatter(
                trajectory[0, 0], trajectory[0, 1],
                marker='o', s=100, c='green', label='Start (t=0)', zorder=5
            )
            ax.scatter(
                trajectory[-1, 0], trajectory[-1, 1],
                marker='s', s=100, c='red', label='End (t=1)', zorder=5
            )
        
        if self.config.show_legend:
            ax.legend()
        
        ax.set_xlabel("Dimension 1", fontsize=self.config.label_fontsize)
        ax.set_ylabel("Dimension 2", fontsize=self.config.label_fontsize)
        ax.set_title(title, fontsize=self.config.title_fontsize)
        
        if self.config.tight_layout:
            fig.tight_layout()
        
        return fig, ax
    
    def plot_comparison(
        self,
        clean_data: dict,
        hallucinated_data: dict,
        title: str = "Clean vs Hallucinated",
        figsize: tuple = (16, 6)
    ) -> plt.Figure:
        """
        Create side-by-side comparison of clean and hallucinated dynamics.
        
        Args:
            clean_data: Projected clean trajectory data
            hallucinated_data: Projected hallucinated trajectory data
            title: Overall title
            figsize: Figure size
        
        Returns:
            Figure
        """
        fig, axes = plt.subplots(1, 3, figsize=figsize, dpi=self.config.dpi)
        
        # Clean scatter
        self.plot_scatter_2d(clean_data, "Clean Generation", ax=axes[0])
        
        # Hallucinated scatter
        self.plot_scatter_2d(hallucinated_data, "Hallucinated Generation", ax=axes[1])
        
        # Overlay comparison
        clean_pos = clean_data['positions'].reshape(-1, 2)
        hall_pos = hallucinated_data['positions'].reshape(-1, 2)
        
        axes[2].scatter(
            clean_pos[:, 0], clean_pos[:, 1],
            c='blue', alpha=0.3, s=self.config.point_size,
            label='Clean'
        )
        axes[2].scatter(
            hall_pos[:, 0], hall_pos[:, 1],
            c='red', alpha=0.3, s=self.config.point_size,
            label='Hallucinated'
        )
        axes[2].set_xlabel("Dimension 1", fontsize=self.config.label_fontsize)
        axes[2].set_ylabel("Dimension 2", fontsize=self.config.label_fontsize)
        axes[2].set_title("Overlay Comparison", fontsize=self.config.title_fontsize)
        axes[2].legend()
        axes[2].grid(True, alpha=0.3)
        
        fig.suptitle(title, fontsize=self.config.title_fontsize + 2)
        fig.tight_layout()
        
        return fig
    
    def plot_per_block_activations(
        self,
        block_activations: dict[int, np.ndarray],
        title: str = "Per-Block Activations",
        figsize: tuple = (14, 8)
    ) -> plt.Figure:
        """
        Visualize activations at each transformer block.
        
        Args:
            block_activations: Dictionary mapping block index to activations
            title: Plot title
            figsize: Figure size
        
        Returns:
            Figure
        """
        n_blocks = len(block_activations)
        n_cols = min(4, n_blocks)
        n_rows = (n_blocks + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize, dpi=self.config.dpi)
        if n_blocks == 1:
            axes = np.array([[axes]])
        elif n_rows == 1:
            axes = axes.reshape(1, -1)
        
        for idx, (block_idx, activations) in enumerate(sorted(block_activations.items())):
            row, col = idx // n_cols, idx % n_cols
            ax = axes[row, col]
            
            # Compute statistics
            if len(activations.shape) > 2:
                act_flat = activations.reshape(-1, activations.shape[-1])
            else:
                act_flat = activations
            
            # Plot activation magnitude distribution
            magnitudes = np.linalg.norm(act_flat, axis=-1)
            ax.hist(magnitudes, bins=50, alpha=0.7, color='steelblue')
            ax.axvline(magnitudes.mean(), color='red', linestyle='--', label=f'Mean: {magnitudes.mean():.2f}')
            ax.set_title(f"Block {block_idx}")
            ax.set_xlabel("Activation Magnitude")
            ax.set_ylabel("Count")
            ax.legend()
        
        # Hide empty subplots
        for idx in range(n_blocks, n_rows * n_cols):
            row, col = idx // n_cols, idx % n_cols
            axes[row, col].axis('off')
        
        fig.suptitle(title, fontsize=self.config.title_fontsize + 2)
        fig.tight_layout()
        
        return fig
    
    def plot_divergence_over_time(
        self,
        divergence_data: list[dict],
        title: str = "Divergence Over ODE Time",
        figsize: tuple = (10, 6)
    ) -> plt.Figure:
        """
        Plot divergence metrics as a function of ODE time.
        
        Args:
            divergence_data: List of dicts with 'time', 'l2_divergence', etc.
            title: Plot title
            figsize: Figure size
        
        Returns:
            Figure
        """
        fig, ax = plt.subplots(figsize=figsize, dpi=self.config.dpi)
        
        times = [d['time'] for d in divergence_data]
        
        # Plot different divergence metrics
        if 'l2_divergence' in divergence_data[0]:
            l2_divs = [d['l2_divergence'] for d in divergence_data]
            ax.plot(times, l2_divs, 'b-', label='L2 Divergence', linewidth=2)
        
        if 'cosine_divergence' in divergence_data[0]:
            cos_divs = [d['cosine_divergence'] for d in divergence_data]
            ax2 = ax.twinx()
            ax2.plot(times, cos_divs, 'r--', label='Cosine Divergence', linewidth=2)
            ax2.set_ylabel("Cosine Divergence", color='red')
            ax2.tick_params(axis='y', labelcolor='red')
        
        ax.set_xlabel("ODE Time (t)", fontsize=self.config.label_fontsize)
        ax.set_ylabel("L2 Divergence", color='blue', fontsize=self.config.label_fontsize)
        ax.tick_params(axis='y', labelcolor='blue')
        ax.set_title(title, fontsize=self.config.title_fontsize)
        
        # Combined legend
        lines1, labels1 = ax.get_legend_handles_labels()
        if 'cosine_divergence' in divergence_data[0]:
            lines2, labels2 = ax2.get_legend_handles_labels()
            ax.legend(lines1 + lines2, labels1 + labels2, loc='upper left')
        else:
            ax.legend()
        
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        
        return fig
    
    def plot_flow_statistics(
        self,
        stats: dict,
        title: str = "Flow Field Statistics",
        figsize: tuple = (12, 8)
    ) -> plt.Figure:
        """
        Plot flow statistics over time.
        
        Args:
            stats: Dictionary from TrajectoryAnalyzer.compute_flow_statistics()
            title: Plot title
            figsize: Figure size
        
        Returns:
            Figure
        """
        fig, axes = plt.subplots(2, 2, figsize=figsize, dpi=self.config.dpi)
        
        per_step = stats.get('per_step_stats', [])
        if not per_step:
            return fig
        
        times = [s['time'] for s in per_step]
        mean_mags = [s['mean_magnitude'] for s in per_step]
        std_mags = [s['std_magnitude'] for s in per_step]
        max_mags = [s['max_magnitude'] for s in per_step]
        
        # Mean magnitude over time
        axes[0, 0].plot(times, mean_mags, 'b-', linewidth=2)
        axes[0, 0].fill_between(
            times,
            [m - s for m, s in zip(mean_mags, std_mags)],
            [m + s for m, s in zip(mean_mags, std_mags)],
            alpha=0.3
        )
        axes[0, 0].set_xlabel("Time")
        axes[0, 0].set_ylabel("Mean Flow Magnitude")
        axes[0, 0].set_title("Flow Magnitude (mean ± std)")
        axes[0, 0].grid(True, alpha=0.3)
        
        # Max magnitude over time
        axes[0, 1].plot(times, max_mags, 'r-', linewidth=2)
        axes[0, 1].set_xlabel("Time")
        axes[0, 1].set_ylabel("Max Flow Magnitude")
        axes[0, 1].set_title("Peak Flow Magnitude")
        axes[0, 1].grid(True, alpha=0.3)
        
        # Directional consistency
        consistency = stats.get('consistency_per_step', [])
        if consistency:
            axes[1, 0].plot(times[1:len(consistency)+1], consistency, 'g-', linewidth=2)
            axes[1, 0].axhline(y=0, color='k', linestyle='--', alpha=0.5)
            axes[1, 0].set_xlabel("Time")
            axes[1, 0].set_ylabel("Cosine Similarity")
            axes[1, 0].set_title("Directional Consistency")
            axes[1, 0].set_ylim(-1, 1)
            axes[1, 0].grid(True, alpha=0.3)
        
        # Summary stats
        ax_text = axes[1, 1]
        ax_text.axis('off')
        summary = f"""Flow Statistics Summary
        
Global Mean Magnitude: {stats.get('global_mean_magnitude', 0):.4f}
Global Std Magnitude: {stats.get('global_std_magnitude', 0):.4f}
Magnitude Range: [{stats.get('magnitude_range', (0,0))[0]:.4f}, {stats.get('magnitude_range', (0,0))[1]:.4f}]
Directional Consistency: {stats.get('directional_consistency', 0):.4f}
"""
        ax_text.text(0.1, 0.5, summary, fontsize=12, verticalalignment='center',
                    fontfamily='monospace',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        fig.suptitle(title, fontsize=self.config.title_fontsize + 2)
        fig.tight_layout()
        
        return fig
    
    def save_figure(
        self, 
        fig: plt.Figure, 
        path: Union[str, Path],
        close_after: bool = True
    ):
        """
        Save figure to file.
        
        Args:
            fig: Figure to save
            path: Output path
            close_after: Whether to close figure after saving
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        fig.savefig(
            path,
            dpi=self.config.dpi,
            bbox_inches='tight',
            facecolor='white',
            edgecolor='none'
        )
        
        if close_after:
            plt.close(fig)
    
    def create_dashboard(
        self,
        trajectory_data: dict,
        stats: dict = None,
        divergence: list = None,
        title: str = "Hallucination Dynamics Dashboard",
        figsize: tuple = (16, 12)
    ) -> plt.Figure:
        """
        Create comprehensive dashboard visualization.
        
        Args:
            trajectory_data: Projected trajectory data
            stats: Flow statistics (optional)
            divergence: Divergence data (optional)
            title: Dashboard title
            figsize: Figure size
        
        Returns:
            Figure
        """
        fig = plt.figure(figsize=figsize, dpi=self.config.dpi)
        
        # Create grid
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
        
        # Main scatter (large)
        ax_main = fig.add_subplot(gs[0:2, 0:2])
        self.plot_scatter_2d(trajectory_data, "Latent Space", ax=ax_main)
        
        # Trajectory (single position)
        ax_traj = fig.add_subplot(gs[0, 2])
        self.plot_trajectory_2d(trajectory_data, "Sample Trajectory", ax=ax_traj)
        
        # Flow quiver (subsample)
        ax_quiver = fig.add_subplot(gs[1, 2])
        if 'flows' in trajectory_data and trajectory_data['flows'] is not None:
            self.plot_quiver_2d(trajectory_data, "Flow Field", ax=ax_quiver, subsample=10)
        else:
            ax_quiver.text(0.5, 0.5, "No flow data", ha='center', va='center')
            ax_quiver.set_title("Flow Field")
        
        # Statistics text
        ax_stats = fig.add_subplot(gs[2, 0])
        ax_stats.axis('off')
        if stats:
            stats_text = f"""Statistics:
Mean Flow: {stats.get('global_mean_magnitude', 0):.4f}
Std Flow: {stats.get('global_std_magnitude', 0):.4f}
Consistency: {stats.get('directional_consistency', 0):.4f}"""
            ax_stats.text(0.1, 0.5, stats_text, fontsize=10,
                        verticalalignment='center', fontfamily='monospace')
        
        # Divergence plot
        ax_div = fig.add_subplot(gs[2, 1:])
        if divergence:
            times = [d['time'] for d in divergence]
            values = [d.get('l2_divergence', d.get('deviation_from_linear', 0)) for d in divergence]
            ax_div.plot(times, values, 'b-', linewidth=2)
            ax_div.set_xlabel("Time")
            ax_div.set_ylabel("Divergence")
            ax_div.set_title("Trajectory Divergence")
            ax_div.grid(True, alpha=0.3)
        
        fig.suptitle(title, fontsize=self.config.title_fontsize + 4, y=1.02)
        
        return fig
