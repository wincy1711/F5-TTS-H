"""
Temporal Visualization Module

Provides tools for creating animations and GIFs of hallucination dynamics:
- Frame-by-frame trajectory evolution
- 2D and 3D animations
- Camera rotation in 3D
- Side-by-side comparison animations

Design Philosophy:
    Static plots show structure; animations show dynamics.
    Understanding hallucination requires seeing how it emerges
    and propagates over time.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union, Callable
import tempfile
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib import cm
from matplotlib.colors import Normalize


@dataclass
class AnimationConfig:
    """
    Configuration for temporal visualizations.
    
    Attributes:
        fps: Frames per second
        duration: Total duration in seconds (alternative to fps)
        figsize: Figure size
        dpi: Resolution
        cmap: Colormap for time coloring
        trail_length: Number of past frames to show as trail
        trail_alpha_decay: How quickly trail fades (0-1)
        point_size: Size of scatter points
        save_format: Output format ('gif', 'mp4', 'webm')
        
        # 3D specific
        rotation_speed: Degrees per frame for 3D rotation
        elevation_range: (min, max) elevation angles
        azimuth_range: (min, max) azimuth angles
    """
    fps: int = 10
    duration: Optional[float] = None
    figsize: tuple[float, float] = (10, 8)
    dpi: int = 100
    cmap: str = "viridis"
    trail_length: int = 10
    trail_alpha_decay: float = 0.8
    point_size: float = 30.0
    save_format: str = "gif"
    
    # 3D specific
    rotation_speed: float = 2.0  # degrees per frame
    elevation_range: tuple[float, float] = (20, 40)
    azimuth_range: tuple[float, float] = (0, 360)


class TemporalVisualizer:
    """
    Creates temporal visualizations (animations, GIFs) of hallucination dynamics.
    
    Animations are crucial for understanding:
    - How hallucination emerges over ODE time
    - Propagation patterns through the latent space
    - Phase transitions in generation
    - Comparison between clean and hallucinated trajectories
    
    Example:
        >>> config = AnimationConfig(fps=15, trail_length=5)
        >>> viz = TemporalVisualizer(config)
        >>> viz.create_trajectory_gif(data, "trajectory.gif")
    """
    
    def __init__(self, config: AnimationConfig = None):
        """
        Initialize temporal visualizer.
        
        Args:
            config: Animation configuration
        """
        self.config = config or AnimationConfig()
    
    def _compute_num_frames(self, data_length: int) -> int:
        """Compute number of frames for animation."""
        if self.config.duration:
            return int(self.config.duration * self.config.fps)
        return data_length
    
    def create_trajectory_animation_2d(
        self,
        data: dict,
        title: str = "Trajectory Evolution",
        sample_idx: int = 0,
        position_indices: Union[int, list[int]] = None
    ) -> animation.FuncAnimation:
        """
        Create 2D animation of trajectory evolution.
        
        Args:
            data: Projected trajectory data
            title: Animation title
            sample_idx: Which batch sample to animate
            position_indices: Which sequence positions to show
        
        Returns:
            Matplotlib animation object
        """
        positions = data['positions']  # [steps, batch, pos, dim]
        times = data.get('times', np.linspace(0, 1, len(positions)))
        
        n_steps = len(positions)
        
        # Handle position selection
        if position_indices is None:
            # Select subset for visibility
            n_pos = positions.shape[2]
            position_indices = np.linspace(0, n_pos - 1, min(50, n_pos)).astype(int)
        elif isinstance(position_indices, int):
            position_indices = [position_indices]
        
        # Extract trajectories for selected positions
        trajectories = positions[:, sample_idx, position_indices, :]  # [steps, n_pos, 2]
        
        # Create figure
        fig, ax = plt.subplots(figsize=self.config.figsize, dpi=self.config.dpi)
        
        # Set axis limits
        all_x = trajectories[..., 0].flatten()
        all_y = trajectories[..., 1].flatten()
        margin = 0.1
        x_range = all_x.max() - all_x.min()
        y_range = all_y.max() - all_y.min()
        ax.set_xlim(all_x.min() - margin * x_range, all_x.max() + margin * x_range)
        ax.set_ylim(all_y.min() - margin * y_range, all_y.max() + margin * y_range)
        
        ax.set_xlabel("Dimension 1")
        ax.set_ylabel("Dimension 2")
        ax.grid(True, alpha=0.3)
        
        # Initialize plot elements
        scatter = ax.scatter([], [], c=[], cmap=self.config.cmap, 
                           s=self.config.point_size, alpha=0.8)
        trails = [ax.plot([], [], alpha=0.3, linewidth=1)[0] for _ in position_indices]
        time_text = ax.text(0.02, 0.98, '', transform=ax.transAxes, 
                          verticalalignment='top', fontsize=12,
                          bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        title_obj = ax.set_title(title)
        
        def init():
            scatter.set_offsets(np.empty((0, 2)))
            for trail in trails:
                trail.set_data([], [])
            time_text.set_text('')
            return [scatter] + trails + [time_text]
        
        def update(frame):
            # Current positions
            current_pos = trajectories[frame]
            scatter.set_offsets(current_pos)
            
            # Color by position index
            colors = np.linspace(0, 1, len(position_indices))
            scatter.set_array(colors)
            
            # Update trails
            trail_start = max(0, frame - self.config.trail_length)
            for i, trail in enumerate(trails):
                trail_data = trajectories[trail_start:frame+1, i, :]
                trail.set_data(trail_data[:, 0], trail_data[:, 1])
                alpha = self.config.trail_alpha_decay ** (frame - trail_start)
                trail.set_alpha(max(0.1, alpha * 0.3))
            
            # Update time text
            t = times[frame] if frame < len(times) else frame / n_steps
            time_text.set_text(f't = {t:.3f}')
            
            return [scatter] + trails + [time_text]
        
        anim = animation.FuncAnimation(
            fig, update, init_func=init,
            frames=n_steps, interval=1000 / self.config.fps,
            blit=True
        )
        
        return anim
    
    def create_trajectory_animation_3d(
        self,
        data: dict,
        title: str = "3D Trajectory Evolution",
        sample_idx: int = 0,
        position_indices: Union[int, list[int]] = None,
        rotate: bool = True
    ) -> animation.FuncAnimation:
        """
        Create 3D animation of trajectory evolution.
        
        Args:
            data: Projected trajectory data (3D)
            title: Animation title
            sample_idx: Which batch sample to animate
            position_indices: Which sequence positions to show
            rotate: Whether to rotate view during animation
        
        Returns:
            Matplotlib animation object
        """
        positions = data['positions']  # [steps, batch, pos, 3]
        times = data.get('times', np.linspace(0, 1, len(positions)))
        
        n_steps = len(positions)
        
        # Handle position selection
        if position_indices is None:
            n_pos = positions.shape[2]
            position_indices = np.linspace(0, n_pos - 1, min(30, n_pos)).astype(int)
        elif isinstance(position_indices, int):
            position_indices = [position_indices]
        
        # Extract trajectories
        trajectories = positions[:, sample_idx, position_indices, :]  # [steps, n_pos, 3]
        
        # Create figure
        fig = plt.figure(figsize=self.config.figsize, dpi=self.config.dpi)
        ax = fig.add_subplot(111, projection='3d')
        
        # Set axis limits
        all_x = trajectories[..., 0].flatten()
        all_y = trajectories[..., 1].flatten()
        all_z = trajectories[..., 2].flatten()
        margin = 0.1
        
        ax.set_xlim(all_x.min() - margin * (all_x.max() - all_x.min()),
                   all_x.max() + margin * (all_x.max() - all_x.min()))
        ax.set_ylim(all_y.min() - margin * (all_y.max() - all_y.min()),
                   all_y.max() + margin * (all_y.max() - all_y.min()))
        ax.set_zlim(all_z.min() - margin * (all_z.max() - all_z.min()),
                   all_z.max() + margin * (all_z.max() - all_z.min()))
        
        ax.set_xlabel("Dim 1")
        ax.set_ylabel("Dim 2")
        ax.set_zlabel("Dim 3")
        ax.set_title(title)
        
        # Initialize scatter
        scatter = ax.scatter([], [], [], c=[], cmap=self.config.cmap,
                           s=self.config.point_size, alpha=0.8)
        
        # Initialize trails (3D lines)
        trails = [ax.plot([], [], [], alpha=0.3, linewidth=1)[0] for _ in position_indices]
        
        # Time text
        time_text = ax.text2D(0.02, 0.98, '', transform=ax.transAxes,
                            verticalalignment='top', fontsize=12,
                            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        # Initial view
        init_elev = np.mean(self.config.elevation_range)
        init_azim = self.config.azimuth_range[0]
        ax.view_init(elev=init_elev, azim=init_azim)
        
        def update(frame):
            # Current positions
            current_pos = trajectories[frame]
            scatter._offsets3d = (current_pos[:, 0], current_pos[:, 1], current_pos[:, 2])
            
            # Colors
            colors = np.linspace(0, 1, len(position_indices))
            scatter.set_array(colors)
            
            # Update trails
            trail_start = max(0, frame - self.config.trail_length)
            for i, trail in enumerate(trails):
                trail_data = trajectories[trail_start:frame+1, i, :]
                trail.set_data(trail_data[:, 0], trail_data[:, 1])
                trail.set_3d_properties(trail_data[:, 2])
            
            # Update time text
            t = times[frame] if frame < len(times) else frame / n_steps
            time_text.set_text(f't = {t:.3f}')
            
            # Rotate view
            if rotate:
                azim = init_azim + frame * self.config.rotation_speed
                elev = init_elev + 5 * np.sin(frame * np.pi / n_steps)
                ax.view_init(elev=elev, azim=azim)
            
            return [scatter] + trails + [time_text]
        
        anim = animation.FuncAnimation(
            fig, update, frames=n_steps,
            interval=1000 / self.config.fps, blit=False
        )
        
        return anim
    
    def create_comparison_animation(
        self,
        clean_data: dict,
        hallucinated_data: dict,
        title: str = "Clean vs Hallucinated Evolution",
        sample_idx: int = 0,
        position_idx: int = 0
    ) -> animation.FuncAnimation:
        """
        Create side-by-side comparison animation.
        
        Args:
            clean_data: Clean trajectory data
            hallucinated_data: Hallucinated trajectory data
            title: Animation title
            sample_idx: Which batch sample
            position_idx: Which sequence position
        
        Returns:
            Matplotlib animation object
        """
        clean_pos = clean_data['positions'][:, sample_idx, position_idx, :]
        hall_pos = hallucinated_data['positions'][:, sample_idx, position_idx, :]
        times = clean_data.get('times', np.linspace(0, 1, len(clean_pos)))
        
        n_steps = min(len(clean_pos), len(hall_pos))
        
        # Create figure with two subplots
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6), dpi=self.config.dpi)
        
        # Compute common axis limits
        all_x = np.concatenate([clean_pos[:, 0], hall_pos[:, 0]])
        all_y = np.concatenate([clean_pos[:, 1], hall_pos[:, 1]])
        margin = 0.1
        x_range = all_x.max() - all_x.min()
        y_range = all_y.max() - all_y.min()
        
        xlim = (all_x.min() - margin * x_range, all_x.max() + margin * x_range)
        ylim = (all_y.min() - margin * y_range, all_y.max() + margin * y_range)
        
        for ax, data_name in [(ax1, "Clean"), (ax2, "Hallucinated")]:
            ax.set_xlim(xlim)
            ax.set_ylim(ylim)
            ax.set_xlabel("Dimension 1")
            ax.set_ylabel("Dimension 2")
            ax.set_title(data_name)
            ax.grid(True, alpha=0.3)
        
        # Initialize plot elements
        clean_trail, = ax1.plot([], [], 'b-', alpha=0.5, linewidth=2)
        clean_point, = ax1.plot([], [], 'bo', markersize=10)
        
        hall_trail, = ax2.plot([], [], 'r-', alpha=0.5, linewidth=2)
        hall_point, = ax2.plot([], [], 'ro', markersize=10)
        
        # Colorbar for time
        norm = Normalize(vmin=0, vmax=1)
        sm = plt.cm.ScalarMappable(cmap=self.config.cmap, norm=norm)
        fig.colorbar(sm, ax=[ax1, ax2], label='Time', shrink=0.8)
        
        time_text = fig.text(0.5, 0.02, '', ha='center', fontsize=12,
                           bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        fig.suptitle(title, fontsize=14)
        
        def update(frame):
            # Update clean
            trail_start = max(0, frame - self.config.trail_length)
            clean_trail.set_data(clean_pos[trail_start:frame+1, 0],
                               clean_pos[trail_start:frame+1, 1])
            clean_point.set_data([clean_pos[frame, 0]], [clean_pos[frame, 1]])
            
            # Update hallucinated
            hall_trail.set_data(hall_pos[trail_start:frame+1, 0],
                               hall_pos[trail_start:frame+1, 1])
            hall_point.set_data([hall_pos[frame, 0]], [hall_pos[frame, 1]])
            
            # Update time
            t = times[frame] if frame < len(times) else frame / n_steps
            time_text.set_text(f't = {t:.3f}')
            
            return [clean_trail, clean_point, hall_trail, hall_point, time_text]
        
        anim = animation.FuncAnimation(
            fig, update, frames=n_steps,
            interval=1000 / self.config.fps, blit=True
        )
        
        return anim
    
    def create_flow_field_animation(
        self,
        data: dict,
        title: str = "Flow Field Evolution",
        subsample: int = 5
    ) -> animation.FuncAnimation:
        """
        Create animation of flow field evolution.
        
        Args:
            data: Trajectory data with flows
            title: Animation title
            subsample: Subsample factor for arrow density
        
        Returns:
            Matplotlib animation object
        """
        positions = data['positions']
        flows = data.get('flows')
        times = data.get('times', np.linspace(0, 1, len(positions)))
        
        if flows is None:
            raise ValueError("Flow data required for flow field animation")
        
        n_steps = min(len(positions), len(flows))
        
        # Create figure
        fig, ax = plt.subplots(figsize=self.config.figsize, dpi=self.config.dpi)
        
        # Flatten and subsample for first frame to get axis limits
        all_pos = positions.reshape(-1, positions.shape[-1])
        margin = 0.1
        x_range = all_pos[:, 0].max() - all_pos[:, 0].min()
        y_range = all_pos[:, 1].max() - all_pos[:, 1].min()
        
        ax.set_xlim(all_pos[:, 0].min() - margin * x_range,
                   all_pos[:, 0].max() + margin * x_range)
        ax.set_ylim(all_pos[:, 1].min() - margin * y_range,
                   all_pos[:, 1].max() + margin * y_range)
        
        ax.set_xlabel("Dimension 1")
        ax.set_ylabel("Dimension 2")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        
        # Initialize quiver
        quiver = ax.quiver([], [], [], [], cmap=self.config.cmap,
                          alpha=0.7, scale=50)
        
        time_text = ax.text(0.02, 0.98, '', transform=ax.transAxes,
                          verticalalignment='top', fontsize=12,
                          bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        def update(frame):
            # Get current positions and flows
            pos = positions[frame].reshape(-1, 2)[::subsample]
            flow = flows[frame].reshape(-1, 2)[::subsample]
            
            # Compute magnitudes for coloring
            mags = np.linalg.norm(flow, axis=-1)
            
            # Normalize flows for display
            flow_norm = flow / (mags[:, np.newaxis] + 1e-8)
            
            # Update quiver
            ax.clear()
            ax.set_xlim(all_pos[:, 0].min() - margin * x_range,
                       all_pos[:, 0].max() + margin * x_range)
            ax.set_ylim(all_pos[:, 1].min() - margin * y_range,
                       all_pos[:, 1].max() + margin * y_range)
            ax.set_xlabel("Dimension 1")
            ax.set_ylabel("Dimension 2")
            ax.set_title(title)
            ax.grid(True, alpha=0.3)
            
            ax.quiver(pos[:, 0], pos[:, 1], flow_norm[:, 0], flow_norm[:, 1],
                     mags, cmap=self.config.cmap, alpha=0.7, scale=50)
            
            # Update time
            t = times[frame] if frame < len(times) else frame / n_steps
            ax.text(0.02, 0.98, f't = {t:.3f}', transform=ax.transAxes,
                   verticalalignment='top', fontsize=12,
                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
            
            return []
        
        anim = animation.FuncAnimation(
            fig, update, frames=n_steps,
            interval=1000 / self.config.fps, blit=False
        )
        
        return anim
    
    def save_animation(
        self,
        anim: animation.FuncAnimation,
        path: Union[str, Path],
        format: str = None
    ):
        """
        Save animation to file.
        
        Args:
            anim: Animation object
            path: Output path
            format: Format ('gif', 'mp4', 'webm') - inferred from path if not specified
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        format = format or self.config.save_format
        
        if format == 'gif':
            writer = animation.PillowWriter(fps=self.config.fps)
        elif format in ['mp4', 'webm']:
            try:
                writer = animation.FFMpegWriter(fps=self.config.fps)
            except:
                print("FFmpeg not available, falling back to GIF")
                format = 'gif'
                writer = animation.PillowWriter(fps=self.config.fps)
        else:
            writer = animation.PillowWriter(fps=self.config.fps)
        
        # Ensure correct extension
        if not path.suffix:
            path = path.with_suffix(f'.{format}')
        
        anim.save(str(path), writer=writer)
        plt.close(anim._fig)
    
    def create_trajectory_gif(
        self,
        data: dict,
        output_path: Union[str, Path],
        title: str = "Trajectory Evolution",
        dim: int = 2,
        **kwargs
    ):
        """
        Convenience method to create and save trajectory GIF.
        
        Args:
            data: Projected trajectory data
            output_path: Output file path
            title: Animation title
            dim: 2 or 3 dimensions
            **kwargs: Additional arguments for animation creation
        """
        if dim == 2:
            anim = self.create_trajectory_animation_2d(data, title, **kwargs)
        else:
            anim = self.create_trajectory_animation_3d(data, title, **kwargs)
        
        self.save_animation(anim, output_path, format='gif')
    
    def create_comparison_gif(
        self,
        clean_data: dict,
        hallucinated_data: dict,
        output_path: Union[str, Path],
        title: str = "Clean vs Hallucinated",
        **kwargs
    ):
        """
        Convenience method to create and save comparison GIF.
        
        Args:
            clean_data: Clean trajectory data
            hallucinated_data: Hallucinated trajectory data
            output_path: Output file path
            title: Animation title
            **kwargs: Additional arguments
        """
        anim = self.create_comparison_animation(
            clean_data, hallucinated_data, title, **kwargs
        )
        self.save_animation(anim, output_path, format='gif')
    
    def create_multi_position_gif(
        self,
        data: dict,
        output_path: Union[str, Path],
        n_positions: int = 10,
        title: str = "Multi-Position Trajectories"
    ):
        """
        Create GIF showing multiple positions evolving together.
        
        Args:
            data: Projected trajectory data
            output_path: Output file path
            n_positions: Number of positions to show
            title: Animation title
        """
        positions = data['positions']
        n_pos = positions.shape[2]
        
        # Select evenly spaced positions
        pos_indices = np.linspace(0, n_pos - 1, n_positions).astype(int).tolist()
        
        anim = self.create_trajectory_animation_2d(
            data, title, 
            sample_idx=0,
            position_indices=pos_indices
        )
        
        self.save_animation(anim, output_path, format='gif')


def export_frames(
    data: dict,
    output_dir: Union[str, Path],
    config: AnimationConfig = None
) -> list[Path]:
    """
    Export animation frames as individual images.
    
    Useful for custom video editing or higher quality output.
    
    Args:
        data: Trajectory data
        output_dir: Directory for output frames
        config: Animation configuration
    
    Returns:
        List of saved frame paths
    """
    from .visualization import Visualizer, VisualizationConfig
    
    config = config or AnimationConfig()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    positions = data['positions']
    n_steps = len(positions)
    
    viz_config = VisualizationConfig(
        figsize=config.figsize,
        dpi=config.dpi,
        cmap=config.cmap,
        point_size=config.point_size,
    )
    viz = Visualizer(viz_config)
    
    saved_paths = []
    for frame in range(n_steps):
        # Create frame data
        frame_data = {
            'positions': positions[frame:frame+1],
            'times': data.get('times', np.array([frame / n_steps]))[frame:frame+1] if data.get('times') is not None else np.array([frame / n_steps]),
            'conditioning_mask': data.get('conditioning_mask'),
        }
        
        fig, ax = viz.plot_scatter_2d(frame_data, f"t = {frame / n_steps:.3f}")
        
        frame_path = output_dir / f"frame_{frame:04d}.png"
        viz.save_figure(fig, frame_path)
        saved_paths.append(frame_path)
    
    return saved_paths
