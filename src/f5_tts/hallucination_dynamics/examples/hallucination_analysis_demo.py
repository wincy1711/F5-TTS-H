#!/usr/bin/env python3
"""
Hallucination Dynamics Analysis Demo

This script demonstrates the full pipeline for studying hallucination
phenomena in F5-TTS using the hallucination_dynamics framework.

Usage:
    python hallucination_analysis_demo.py --model_path /path/to/model.safetensors
    
Or for synthetic data demonstration (no model required):
    python hallucination_analysis_demo.py --synthetic
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

from f5_tts.hallucination_dynamics import (
    HallucinationIntervenor,
    HallucinationConfig,
    DynamicsProbe,
    ProbeConfig,
    TrajectoryAnalyzer,
    TrajectoryData,
    ProjectionEngine,
    ProjectionConfig,
    Visualizer,
    VisualizationConfig,
    TemporalVisualizer,
    AnimationConfig,
)
from f5_tts.hallucination_dynamics.intervention import (
    InterventionType,
    create_single_block_intervention,
    create_progressive_intervention,
    create_late_emergence_intervention,
    create_temporal_burst_intervention,
)
from f5_tts.hallucination_dynamics.projections import (
    ProjectionMethod,
    TrajectoryProjector,
    create_projection_grid,
)
from f5_tts.hallucination_dynamics.probes import (
    ProbeLocation,
    FlowVectorProbe,
    ComparativeProbe,
)
from f5_tts.hallucination_dynamics.visualization import ColorScheme


def generate_synthetic_trajectory_data(
    n_steps: int = 32,
    n_positions: int = 100,
    dim: int = 64,
    hallucination_onset: float = 0.3,
    hallucination_strength: float = 0.5,
) -> tuple[TrajectoryData, TrajectoryData]:
    """
    Generate synthetic trajectory data for demonstration.
    
    This creates two trajectories:
    - Clean: Standard flow from noise to target
    - Hallucinated: Deviates after onset time
    
    Args:
        n_steps: Number of ODE time steps
        n_positions: Sequence length
        dim: Feature dimension
        hallucination_onset: When hallucination begins (0-1)
        hallucination_strength: Magnitude of deviation
    
    Returns:
        Tuple of (clean_trajectory, hallucinated_trajectory)
    """
    print("Generating synthetic trajectory data...")
    
    # Generate clean trajectory (linear interpolation with slight noise)
    np.random.seed(42)
    
    # Start and end points
    x0 = np.random.randn(1, n_positions, dim)  # Noise
    x1 = np.random.randn(1, n_positions, dim) * 0.5  # Target (less variance)
    
    # Add structure to target (simulate mel spectrogram patterns)
    freq_pattern = np.sin(np.linspace(0, 4*np.pi, n_positions))[:, np.newaxis]
    x1 += freq_pattern * 0.3
    
    # Clean trajectory: smooth interpolation
    clean_states = []
    clean_flows = []
    
    for t in np.linspace(0, 1, n_steps + 1):
        # Smooth interpolation with small perturbations
        state = (1 - t) * x0 + t * x1 + np.random.randn(*x0.shape) * 0.02
        clean_states.append(state)
        
        if t < 1:
            # Flow is direction toward target
            flow = x1 - x0 + np.random.randn(*x0.shape) * 0.05
            clean_flows.append(flow)
    
    clean_states = np.stack(clean_states, axis=0)
    clean_flows = np.stack(clean_flows, axis=0)
    
    # Hallucinated trajectory: deviates after onset
    hall_states = clean_states.copy()
    hall_flows = clean_flows.copy()
    
    onset_idx = int(hallucination_onset * n_steps)
    
    # Generate hallucination direction (structured but different from target)
    hall_direction = np.random.randn(1, n_positions, dim)
    hall_direction = hall_direction / np.linalg.norm(hall_direction, axis=-1, keepdims=True)
    
    for i in range(onset_idx, n_steps + 1):
        # Progressive deviation
        deviation_strength = ((i - onset_idx) / (n_steps - onset_idx)) * hallucination_strength
        deviation = hall_direction * deviation_strength * np.std(clean_states)
        
        # Add structured oscillation (simulating hallucinated patterns)
        t = i / n_steps
        oscillation = np.sin(t * 8 * np.pi) * 0.2 * deviation
        
        hall_states[i] = clean_states[i] + deviation + oscillation
        
        if i < n_steps:
            # Flow also deviates
            hall_flows[i] = clean_flows[i] + hall_direction * deviation_strength * 0.5
    
    # Create conditioning mask (first 30% is conditioned)
    cond_mask = np.zeros((1, n_positions), dtype=bool)
    cond_mask[:, :int(0.3 * n_positions)] = True
    
    clean_trajectory = TrajectoryData(
        latent_states=torch.from_numpy(clean_states).float(),
        flow_vectors=torch.from_numpy(clean_flows).float(),
        time_steps=torch.linspace(0, 1, n_steps + 1),
        conditioning_mask=torch.from_numpy(cond_mask),
        metadata={'type': 'clean', 'n_steps': n_steps, 'dim': dim}
    )
    
    hall_trajectory = TrajectoryData(
        latent_states=torch.from_numpy(hall_states).float(),
        flow_vectors=torch.from_numpy(hall_flows).float(),
        time_steps=torch.linspace(0, 1, n_steps + 1),
        conditioning_mask=torch.from_numpy(cond_mask),
        metadata={
            'type': 'hallucinated', 
            'n_steps': n_steps, 
            'dim': dim,
            'hallucination_onset': hallucination_onset,
            'hallucination_strength': hallucination_strength,
        }
    )
    
    print(f"  Clean trajectory: {clean_states.shape}")
    print(f"  Hallucinated trajectory: {hall_states.shape}")
    
    return clean_trajectory, hall_trajectory


def run_trajectory_analysis(
    clean_traj: TrajectoryData,
    hall_traj: TrajectoryData,
    output_dir: Path,
):
    """Run comprehensive trajectory analysis."""
    print("\n" + "="*60)
    print("TRAJECTORY ANALYSIS")
    print("="*60)
    
    analyzer = TrajectoryAnalyzer()
    
    # Flow statistics
    print("\n1. Computing flow statistics...")
    clean_flow_stats = analyzer.compute_flow_statistics(clean_traj)
    hall_flow_stats = analyzer.compute_flow_statistics(hall_traj)
    
    print(f"   Clean - Mean flow magnitude: {clean_flow_stats.get('global_mean_magnitude', 0):.4f}")
    print(f"   Hall  - Mean flow magnitude: {hall_flow_stats.get('global_mean_magnitude', 0):.4f}")
    print(f"   Clean - Directional consistency: {clean_flow_stats.get('directional_consistency', 0):.4f}")
    print(f"   Hall  - Directional consistency: {hall_flow_stats.get('directional_consistency', 0):.4f}")
    
    # Trajectory divergence
    print("\n2. Computing trajectory divergence...")
    divergence = analyzer.compute_trajectory_divergence(hall_traj, clean_traj)
    
    print(f"   Total L2 divergence: {divergence.get('total_l2_divergence', 0):.4f}")
    print(f"   Max L2 divergence: {divergence.get('max_l2_divergence', 0):.4f}")
    print(f"   Divergence increase rate: {divergence.get('divergence_increase_rate', 0):.6f}")
    
    # Stability metrics
    print("\n3. Computing stability metrics...")
    clean_stability = analyzer.compute_stability_metrics(clean_traj)
    hall_stability = analyzer.compute_stability_metrics(hall_traj)
    
    print(f"   Clean - Stable fraction: {clean_stability.get('stable_fraction', 0):.4f}")
    print(f"   Hall  - Stable fraction: {hall_stability.get('stable_fraction', 0):.4f}")
    print(f"   Clean - Approx Lyapunov: {clean_stability.get('approximate_lyapunov', 0):.4f}")
    print(f"   Hall  - Approx Lyapunov: {hall_stability.get('approximate_lyapunov', 0):.4f}")
    
    # Phase transitions
    print("\n4. Detecting phase transitions...")
    transitions = analyzer.detect_phase_transitions(hall_traj)
    
    print(f"   Found {len(transitions)} phase transitions")
    for t in transitions[:3]:  # Show first 3
        print(f"     - t={t['time']:.3f}: {t['type']}")
    
    return {
        'clean_flow_stats': clean_flow_stats,
        'hall_flow_stats': hall_flow_stats,
        'divergence': divergence,
        'clean_stability': clean_stability,
        'hall_stability': hall_stability,
        'phase_transitions': transitions,
    }


def run_projections(
    clean_traj: TrajectoryData,
    hall_traj: TrajectoryData,
    output_dir: Path,
):
    """Run dimensionality reduction projections."""
    print("\n" + "="*60)
    print("DIMENSIONALITY REDUCTION")
    print("="*60)
    
    # Prepare data for projection
    clean_data = {
        'positions': clean_traj.latent_states.numpy(),
        'flows': clean_traj.flow_vectors.numpy() if clean_traj.flow_vectors is not None else None,
        'times': clean_traj.time_steps.numpy(),
        'conditioning_mask': clean_traj.conditioning_mask.numpy() if clean_traj.conditioning_mask is not None else None,
    }
    
    hall_data = {
        'positions': hall_traj.latent_states.numpy(),
        'flows': hall_traj.flow_vectors.numpy() if hall_traj.flow_vectors is not None else None,
        'times': hall_traj.time_steps.numpy(),
        'conditioning_mask': hall_traj.conditioning_mask.numpy() if hall_traj.conditioning_mask is not None else None,
    }
    
    # Create projector for comparison
    projector = TrajectoryProjector(ProjectionConfig(
        method=ProjectionMethod.UMAP,
        n_components=2,
        umap_n_neighbors=15,
        umap_min_dist=0.1,
    ))
    
    print("\n1. UMAP projection (2D)...")
    clean_proj, hall_proj = projector.project_comparison(clean_data, hall_data)
    
    print(f"   Clean projected shape: {clean_proj['positions'].shape}")
    print(f"   Hall projected shape: {hall_proj['positions'].shape}")
    
    # Also compute PCA for comparison
    print("\n2. PCA projection (2D)...")
    pca_projector = TrajectoryProjector(ProjectionConfig(
        method=ProjectionMethod.PCA,
        n_components=2,
    ))
    clean_pca, hall_pca = pca_projector.project_comparison(clean_data, hall_data)
    
    # Get explained variance
    if hasattr(pca_projector.engine, 'get_explained_variance'):
        var_ratio = pca_projector.engine.get_explained_variance()
        if var_ratio is not None:
            print(f"   PCA explained variance: {var_ratio[0]:.2%}, {var_ratio[1]:.2%}")
    
    # 3D projection for visualization
    print("\n3. UMAP projection (3D)...")
    projector_3d = TrajectoryProjector(ProjectionConfig(
        method=ProjectionMethod.UMAP,
        n_components=3,
    ))
    clean_proj_3d, hall_proj_3d = projector_3d.project_comparison(clean_data, hall_data)
    
    return {
        'umap_2d': {'clean': clean_proj, 'hall': hall_proj},
        'pca_2d': {'clean': clean_pca, 'hall': hall_pca},
        'umap_3d': {'clean': clean_proj_3d, 'hall': hall_proj_3d},
    }


def create_visualizations(
    projections: dict,
    analysis: dict,
    output_dir: Path,
):
    """Create all visualizations."""
    print("\n" + "="*60)
    print("GENERATING VISUALIZATIONS")
    print("="*60)
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Configure visualizer
    viz_config = VisualizationConfig(
        figsize=(10, 8),
        dpi=150,
        color_scheme=ColorScheme.TIME,
        cmap='viridis',
        alpha=0.7,
        point_size=20,
    )
    viz = Visualizer(viz_config)
    
    # 1. Scatter plots
    print("\n1. Creating scatter plots...")
    
    # Clean scatter
    fig, _ = viz.plot_scatter_2d(
        projections['umap_2d']['clean'],
        title="Clean Generation - UMAP Projection"
    )
    viz.save_figure(fig, output_dir / "scatter_clean_umap.png")
    
    # Hallucinated scatter
    fig, _ = viz.plot_scatter_2d(
        projections['umap_2d']['hall'],
        title="Hallucinated Generation - UMAP Projection"
    )
    viz.save_figure(fig, output_dir / "scatter_hall_umap.png")
    
    # Comparison
    fig = viz.plot_comparison(
        projections['umap_2d']['clean'],
        projections['umap_2d']['hall'],
        title="Clean vs Hallucinated Comparison"
    )
    viz.save_figure(fig, output_dir / "comparison.png")
    
    print(f"   Saved scatter plots to {output_dir}")
    
    # 2. Trajectory plots
    print("\n2. Creating trajectory plots...")
    
    fig, _ = viz.plot_trajectory_2d(
        projections['umap_2d']['clean'],
        title="Clean Trajectory",
        sample_idx=0,
        position_idx=50  # Middle position
    )
    viz.save_figure(fig, output_dir / "trajectory_clean.png")
    
    fig, _ = viz.plot_trajectory_2d(
        projections['umap_2d']['hall'],
        title="Hallucinated Trajectory",
        sample_idx=0,
        position_idx=50
    )
    viz.save_figure(fig, output_dir / "trajectory_hall.png")
    
    # 3. Flow field plots
    print("\n3. Creating flow field plots...")
    
    if projections['umap_2d']['clean'].get('flows') is not None:
        fig, _ = viz.plot_quiver_2d(
            projections['umap_2d']['clean'],
            title="Clean Flow Field",
            subsample=5
        )
        viz.save_figure(fig, output_dir / "flow_clean.png")
        
        fig, _ = viz.plot_quiver_2d(
            projections['umap_2d']['hall'],
            title="Hallucinated Flow Field",
            subsample=5
        )
        viz.save_figure(fig, output_dir / "flow_hall.png")
    
    # 4. 3D scatter
    print("\n4. Creating 3D plots...")
    
    fig, _ = viz.plot_scatter_3d(
        projections['umap_3d']['clean'],
        title="Clean Generation (3D)",
        elevation=30,
        azimuth=45
    )
    viz.save_figure(fig, output_dir / "scatter_3d_clean.png")
    
    fig, _ = viz.plot_scatter_3d(
        projections['umap_3d']['hall'],
        title="Hallucinated Generation (3D)",
        elevation=30,
        azimuth=45
    )
    viz.save_figure(fig, output_dir / "scatter_3d_hall.png")
    
    # 5. Divergence plot
    print("\n5. Creating analysis plots...")
    
    divergence_data = analysis['divergence'].get('per_step_divergence', [])
    if divergence_data:
        fig = viz.plot_divergence_over_time(
            divergence_data,
            title="Trajectory Divergence Over ODE Time"
        )
        viz.save_figure(fig, output_dir / "divergence.png")
    
    # Flow statistics
    fig = viz.plot_flow_statistics(
        analysis['hall_flow_stats'],
        title="Hallucinated Flow Statistics"
    )
    viz.save_figure(fig, output_dir / "flow_statistics.png")
    
    # 6. Dashboard
    print("\n6. Creating dashboard...")
    
    fig = viz.create_dashboard(
        projections['umap_2d']['hall'],
        stats=analysis['hall_flow_stats'],
        divergence=divergence_data,
        title="Hallucination Dynamics Dashboard"
    )
    viz.save_figure(fig, output_dir / "dashboard.png")
    
    print(f"\nAll visualizations saved to {output_dir}")


def create_animations(
    projections: dict,
    output_dir: Path,
):
    """Create temporal animations."""
    print("\n" + "="*60)
    print("GENERATING ANIMATIONS")
    print("="*60)
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Configure animator
    anim_config = AnimationConfig(
        fps=10,
        figsize=(10, 8),
        dpi=100,
        trail_length=8,
        point_size=30,
    )
    temporal_viz = TemporalVisualizer(anim_config)
    
    # 1. Trajectory animation
    print("\n1. Creating trajectory animation...")
    try:
        temporal_viz.create_trajectory_gif(
            projections['umap_2d']['hall'],
            output_dir / "trajectory_evolution.gif",
            title="Hallucinated Trajectory Evolution"
        )
        print(f"   Saved trajectory animation")
    except Exception as e:
        print(f"   Warning: Could not create trajectory animation: {e}")
    
    # 2. Comparison animation
    print("\n2. Creating comparison animation...")
    try:
        temporal_viz.create_comparison_gif(
            projections['umap_2d']['clean'],
            projections['umap_2d']['hall'],
            output_dir / "comparison_evolution.gif",
            title="Clean vs Hallucinated"
        )
        print(f"   Saved comparison animation")
    except Exception as e:
        print(f"   Warning: Could not create comparison animation: {e}")
    
    # 3. Multi-position animation
    print("\n3. Creating multi-position animation...")
    try:
        temporal_viz.create_multi_position_gif(
            projections['umap_2d']['hall'],
            output_dir / "multi_position.gif",
            n_positions=15,
            title="Multiple Position Trajectories"
        )
        print(f"   Saved multi-position animation")
    except Exception as e:
        print(f"   Warning: Could not create multi-position animation: {e}")
    
    print(f"\nAnimations saved to {output_dir}")


def main():
    parser = argparse.ArgumentParser(
        description="Hallucination Dynamics Analysis Demo"
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default=None,
        help="Path to F5-TTS model checkpoint"
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Use synthetic data (no model required)"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./hallucination_analysis_output",
        help="Output directory for results"
    )
    parser.add_argument(
        "--n_steps",
        type=int,
        default=32,
        help="Number of ODE steps for synthetic data"
    )
    parser.add_argument(
        "--hall_strength",
        type=float,
        default=0.5,
        help="Hallucination strength for synthetic data"
    )
    parser.add_argument(
        "--skip_animations",
        action="store_true",
        help="Skip animation generation (faster)"
    )
    
    args = parser.parse_args()
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("="*60)
    print("HALLUCINATION DYNAMICS ANALYSIS DEMO")
    print("="*60)
    print(f"Output directory: {output_dir}")
    
    # Generate or load trajectory data
    if args.synthetic or args.model_path is None:
        print("\nUsing synthetic data for demonstration")
        clean_traj, hall_traj = generate_synthetic_trajectory_data(
            n_steps=args.n_steps,
            n_positions=100,
            dim=64,
            hallucination_onset=0.3,
            hallucination_strength=args.hall_strength,
        )
    else:
        print(f"\nLoading model from {args.model_path}")
        # TODO: Add model loading and real generation
        raise NotImplementedError("Model-based generation not yet implemented in demo")
    
    # Run analysis
    analysis = run_trajectory_analysis(clean_traj, hall_traj, output_dir)
    
    # Run projections
    projections = run_projections(clean_traj, hall_traj, output_dir)
    
    # Create visualizations
    create_visualizations(projections, analysis, output_dir)
    
    # Create animations (unless skipped)
    if not args.skip_animations:
        create_animations(projections, output_dir)
    
    # Save trajectory data for later exploration
    print("\n" + "="*60)
    print("SAVING DATA")
    print("="*60)
    
    clean_traj.save(output_dir / "clean_trajectory.pt")
    hall_traj.save(output_dir / "hallucinated_trajectory.pt")
    
    # Save projections
    np.savez(
        output_dir / "projections.npz",
        clean_umap_2d=projections['umap_2d']['clean']['positions'],
        hall_umap_2d=projections['umap_2d']['hall']['positions'],
        clean_pca_2d=projections['pca_2d']['clean']['positions'],
        hall_pca_2d=projections['pca_2d']['hall']['positions'],
        times=clean_traj.time_steps.numpy(),
    )
    
    print(f"Saved trajectory data and projections to {output_dir}")
    
    print("\n" + "="*60)
    print("ANALYSIS COMPLETE")
    print("="*60)
    print(f"\nResults saved to: {output_dir}")
    print("\nKey findings:")
    print(f"  - Divergence starts accumulating after onset")
    print(f"  - Hallucinated trajectory shows {len(analysis['phase_transitions'])} phase transitions")
    print(f"  - Stability differs: clean={analysis['clean_stability'].get('stable_fraction', 0):.2%}, "
          f"hall={analysis['hall_stability'].get('stable_fraction', 0):.2%}")
    
    print("\nFor interactive exploration, run:")
    print(f"  python -c \"from f5_tts.hallucination_dynamics import create_interactive_app; "
          f"import numpy as np; data = np.load('{output_dir}/projections.npz'); "
          f"app = create_interactive_app(precomputed_data=dict(data)); app.launch()\"")


if __name__ == "__main__":
    main()
