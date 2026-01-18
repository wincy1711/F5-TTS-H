"""
Interactive Application Module

Provides Gradio-based interactive exploration of hallucination dynamics.
Features:
- Real-time parameter adjustment
- Interactive visualization
- Comparison between interventions
- Export capabilities

Design Philosophy:
    A researcher should explore hallucination, not just look at it.
    Interactivity enables hypothesis testing and discovery.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Callable, Any
import tempfile
import io
import base64

import numpy as np
import torch

# Import visualization components
from .visualization import Visualizer, VisualizationConfig, ColorScheme
from .projections import ProjectionEngine, ProjectionConfig, ProjectionMethod, TrajectoryProjector
from .trajectory_analysis import TrajectoryAnalyzer, TrajectoryData
from .intervention import (
    HallucinationIntervenor, 
    HallucinationConfig, 
    InterventionType,
    create_single_block_intervention,
    create_progressive_intervention,
)
from .temporal_viz import TemporalVisualizer, AnimationConfig


@dataclass
class AppConfig:
    """
    Configuration for the interactive application.
    
    Attributes:
        title: Application title
        theme: Gradio theme name
        share: Whether to create public link
        server_name: Server name for hosting
        server_port: Server port
        max_batch_size: Maximum batch size for generation
    """
    title: str = "Hallucination Dynamics Explorer"
    theme: str = "default"
    share: bool = False
    server_name: str = "0.0.0.0"
    server_port: int = 7860
    max_batch_size: int = 4


class InteractiveExplorer:
    """
    Interactive exploration interface for hallucination dynamics.
    
    This class provides a Gradio-based interface for:
    - Adjusting hallucination parameters in real-time
    - Visualizing latent dynamics with different projections
    - Comparing clean vs hallucinated generation
    - Exporting results for offline analysis
    
    Example:
        >>> explorer = InteractiveExplorer(model, vocoder)
        >>> explorer.launch()
    """
    
    def __init__(
        self,
        model: torch.nn.Module = None,
        vocoder: Callable = None,
        config: AppConfig = None,
        precomputed_data: dict = None,
    ):
        """
        Initialize the interactive explorer.
        
        Args:
            model: CFM model (optional if using precomputed data)
            vocoder: Vocoder for audio generation (optional)
            config: Application configuration
            precomputed_data: Pre-computed trajectory data for offline exploration
        """
        self.model = model
        self.vocoder = vocoder
        self.config = config or AppConfig()
        self.precomputed_data = precomputed_data
        
        # Initialize components
        self.visualizer = Visualizer()
        self.trajectory_analyzer = TrajectoryAnalyzer()
        self.projector = None  # Created on first use
        
        # Cache for computed results
        self._cache = {}
    
    def _project_data(
        self,
        data: np.ndarray,
        method: str = "umap",
        n_components: int = 2,
    ) -> np.ndarray:
        """Project high-dimensional data to low dimensions."""
        method_map = {
            "pca": ProjectionMethod.PCA,
            "umap": ProjectionMethod.UMAP,
            "tsne": ProjectionMethod.TSNE,
        }
        
        config = ProjectionConfig(
            method=method_map.get(method, ProjectionMethod.UMAP),
            n_components=n_components,
        )
        
        engine = ProjectionEngine(config)
        return engine.fit_transform(data)
    
    def _generate_with_intervention(
        self,
        cond: torch.Tensor,
        text: str,
        duration: int,
        intervention_type: str,
        enabled_blocks: str,
        strength: float,
    ) -> tuple[TrajectoryData, TrajectoryData]:
        """Generate with and without intervention."""
        if self.model is None:
            raise ValueError("Model required for generation")
        
        # Parse enabled blocks
        if enabled_blocks.strip().lower() == "all":
            blocks = None
        else:
            try:
                blocks = [int(b.strip()) for b in enabled_blocks.split(",")]
            except:
                blocks = None
        
        # Create intervention config
        int_type_map = {
            "conditioning_dropout": InterventionType.CONDITIONING_DROPOUT,
            "flow_drift": InterventionType.FLOW_DRIFT,
            "noise_injection": InterventionType.NOISE_INJECTION,
            "gate_manipulation": InterventionType.GATE_MANIPULATION,
            "activation_scaling": InterventionType.ACTIVATION_SCALING,
        }
        
        int_config = HallucinationConfig(
            enabled_blocks=blocks,
            intervention_type=int_type_map.get(intervention_type, InterventionType.NOISE_INJECTION),
            strength=strength,
        )
        
        intervenor = HallucinationIntervenor(self.model, int_config)
        
        # Generate comparison
        results = intervenor.compare_with_without_intervention(
            cond=cond,
            text=[text],
            duration=duration,
        )
        
        # Convert to TrajectoryData
        clean_trajectory = TrajectoryData(
            latent_states=results['clean_trajectory'],
            time_steps=torch.linspace(0, 1, len(results['clean_trajectory'])),
        )
        
        hall_trajectory = TrajectoryData(
            latent_states=results['hallucinated_trajectory'],
            time_steps=torch.linspace(0, 1, len(results['hallucinated_trajectory'])),
        )
        
        intervenor.remove_hooks()
        
        return clean_trajectory, hall_trajectory
    
    def _create_visualization(
        self,
        data: dict,
        viz_type: str,
        color_scheme: str,
        dimension: int,
    ):
        """Create visualization based on parameters."""
        color_map = {
            "time": ColorScheme.TIME,
            "condition": ColorScheme.CONDITION,
            "magnitude": ColorScheme.MAGNITUDE,
        }
        
        self.visualizer.config.color_scheme = color_map.get(color_scheme, ColorScheme.TIME)
        
        import matplotlib.pyplot as plt
        import matplotlib
        matplotlib.use('Agg')
        
        if viz_type == "scatter":
            if dimension == 2:
                fig, ax = self.visualizer.plot_scatter_2d(data)
            else:
                fig, ax = self.visualizer.plot_scatter_3d(data)
        elif viz_type == "trajectory":
            fig, ax = self.visualizer.plot_trajectory_2d(data)
        elif viz_type == "quiver":
            fig, ax = self.visualizer.plot_quiver_2d(data)
        else:
            fig, ax = self.visualizer.plot_scatter_2d(data)
        
        # Convert to image
        buf = io.BytesIO()
        fig.savefig(buf, format='png', dpi=150, bbox_inches='tight')
        buf.seek(0)
        plt.close(fig)
        
        return buf
    
    def create_gradio_interface(self):
        """Create the Gradio interface."""
        try:
            import gradio as gr
        except ImportError:
            raise ImportError("Gradio required for interactive app. Install with: pip install gradio")
        
        # Define interface components
        with gr.Blocks(title=self.config.title) as demo:
            gr.Markdown(f"# {self.config.title}")
            gr.Markdown("""
            Explore hallucination dynamics in flow-matching models.
            
            **Key Concepts:**
            - **Hallucination**: Internally generated structure deviating from conditioning
            - **Selective Injection**: Enable hallucination in specific DiT blocks
            - **Flow Trajectories**: Track latent state evolution across ODE time
            """)
            
            with gr.Tabs():
                # Tab 1: Precomputed Data Exploration
                with gr.Tab("Explore Precomputed"):
                    with gr.Row():
                        with gr.Column(scale=1):
                            gr.Markdown("### Projection Settings")
                            proj_method = gr.Dropdown(
                                choices=["umap", "pca", "tsne"],
                                value="umap",
                                label="Projection Method"
                            )
                            n_dims = gr.Radio(
                                choices=[2, 3],
                                value=2,
                                label="Dimensions"
                            )
                            
                            gr.Markdown("### Visualization Settings")
                            viz_type = gr.Dropdown(
                                choices=["scatter", "trajectory", "quiver"],
                                value="scatter",
                                label="Visualization Type"
                            )
                            color_scheme = gr.Dropdown(
                                choices=["time", "condition", "magnitude"],
                                value="time",
                                label="Color Scheme"
                            )
                            
                            explore_btn = gr.Button("Generate Visualization", variant="primary")
                        
                        with gr.Column(scale=2):
                            viz_output = gr.Image(label="Visualization")
                            stats_output = gr.JSON(label="Statistics")
                
                # Tab 2: Interactive Generation (requires model)
                with gr.Tab("Interactive Generation"):
                    gr.Markdown("### Intervention Settings")
                    
                    with gr.Row():
                        with gr.Column():
                            int_type = gr.Dropdown(
                                choices=[
                                    "noise_injection",
                                    "conditioning_dropout",
                                    "flow_drift",
                                    "gate_manipulation",
                                    "activation_scaling",
                                ],
                                value="noise_injection",
                                label="Intervention Type"
                            )
                            enabled_blocks = gr.Textbox(
                                value="all",
                                label="Enabled Blocks (comma-separated or 'all')"
                            )
                            strength = gr.Slider(
                                minimum=0.0,
                                maximum=1.0,
                                value=0.3,
                                step=0.05,
                                label="Intervention Strength"
                            )
                        
                        with gr.Column():
                            ode_time = gr.Slider(
                                minimum=0.0,
                                maximum=1.0,
                                value=0.5,
                                step=0.05,
                                label="ODE Time (for visualization)"
                            )
                            block_idx = gr.Slider(
                                minimum=0,
                                maximum=20,
                                value=0,
                                step=1,
                                label="Block Index (for per-block view)"
                            )
                    
                    gen_btn = gr.Button("Generate Comparison", variant="primary")
                    
                    with gr.Row():
                        clean_viz = gr.Image(label="Clean Generation")
                        hall_viz = gr.Image(label="Hallucinated Generation")
                    
                    comparison_viz = gr.Image(label="Overlay Comparison")
                
                # Tab 3: Analysis
                with gr.Tab("Analysis"):
                    gr.Markdown("### Trajectory Analysis")
                    
                    with gr.Row():
                        with gr.Column():
                            analysis_type = gr.Dropdown(
                                choices=[
                                    "flow_statistics",
                                    "divergence",
                                    "stability",
                                    "phase_transitions",
                                ],
                                value="flow_statistics",
                                label="Analysis Type"
                            )
                            analyze_btn = gr.Button("Run Analysis", variant="primary")
                        
                        with gr.Column():
                            analysis_output = gr.JSON(label="Analysis Results")
                            analysis_plot = gr.Image(label="Analysis Plot")
                
                # Tab 4: Export
                with gr.Tab("Export"):
                    gr.Markdown("### Export Data and Visualizations")
                    
                    with gr.Row():
                        export_format = gr.Dropdown(
                            choices=["npz", "pt", "json"],
                            value="npz",
                            label="Data Format"
                        )
                        export_btn = gr.Button("Export Data", variant="secondary")
                    
                    with gr.Row():
                        gif_btn = gr.Button("Generate Animation GIF", variant="secondary")
                        gif_output = gr.File(label="Download GIF")
                
                # Tab 5: Theory
                with gr.Tab("Theory & Background"):
                    gr.Markdown("""
                    ## Theoretical Background
                    
                    ### Hallucination as Emergent Dynamics
                    
                    In flow-matching models like F5-TTS, generation proceeds by integrating an ODE:
                    
                    ```
                    dx/dt = v(x, t, c)
                    ```
                    
                    where `v` is the learned velocity field conditioned on `c` (text + audio).
                    
                    **Hallucination** emerges when the model generates coherent structure 
                    not implied by the conditioning signal. This can occur due to:
                    
                    1. **Incomplete conditioning**: Parts of the output receive weak guidance
                    2. **Memorization**: The model reproduces training patterns
                    3. **Mode collapse**: Generation converges to attractors
                    4. **Instability**: Small perturbations amplify through layers
                    
                    ### Connections to Neuroscience
                    
                    Machine hallucinations share mechanistic parallels with human hallucinations:
                    
                    - **Charles Bonnet Syndrome**: Visual hallucinations from sensory deprivation
                    - **Parkinson's disease**: Hallucinations from prediction errors
                    - **Schizophrenia**: Auditory hallucinations from top-down dysregulation
                    
                    Both arise from predictive systems generating structure when
                    bottom-up signals are weak or absent.
                    
                    ### Intervention Types
                    
                    - **Conditioning Dropout**: Simulates sensory deprivation
                    - **Flow Drift**: Systematic deviation from learned dynamics
                    - **Noise Injection**: Introduces stochasticity
                    - **Gate Manipulation**: Alters information routing
                    
                    ### Key Metrics
                    
                    - **Trajectory Divergence**: How far hallucinated differs from clean
                    - **Flow Consistency**: Stability of generation direction
                    - **Phase Transitions**: Sudden changes in dynamics
                    """)
            
            # Connect callbacks
            def on_explore(proj_method, n_dims, viz_type, color_scheme):
                if self.precomputed_data is None:
                    # Generate synthetic data for demonstration
                    n_steps, n_pos, dim = 32, 100, 64
                    data = np.random.randn(n_steps, 1, n_pos, dim)
                    # Add temporal structure
                    for t in range(n_steps):
                        data[t] = data[0] + t / n_steps * np.random.randn(1, n_pos, dim) * 2
                else:
                    data = self.precomputed_data['positions']
                
                # Flatten for projection
                flat_data = data.reshape(-1, data.shape[-1])
                
                # Project
                projected = self._project_data(flat_data, proj_method, int(n_dims))
                
                # Reshape back
                proj_shape = list(data.shape[:-1]) + [int(n_dims)]
                projected = projected.reshape(proj_shape)
                
                # Create visualization data dict
                viz_data = {
                    'positions': projected,
                    'times': np.linspace(0, 1, data.shape[0]),
                }
                
                # Create plot
                buf = self._create_visualization(viz_data, viz_type, color_scheme, int(n_dims))
                
                # Compute stats
                stats = {
                    'n_steps': data.shape[0],
                    'n_positions': data.shape[2] if len(data.shape) > 2 else 1,
                    'original_dim': data.shape[-1],
                    'projected_dim': int(n_dims),
                    'projection_method': proj_method,
                }
                
                return buf, stats
            
            explore_btn.click(
                on_explore,
                inputs=[proj_method, n_dims, viz_type, color_scheme],
                outputs=[viz_output, stats_output]
            )
        
        return demo
    
    def launch(self, **kwargs):
        """
        Launch the interactive application.
        
        Args:
            **kwargs: Additional arguments passed to gradio.launch()
        """
        demo = self.create_gradio_interface()
        
        launch_kwargs = {
            'share': self.config.share,
            'server_name': self.config.server_name,
            'server_port': self.config.server_port,
        }
        launch_kwargs.update(kwargs)
        
        demo.launch(**launch_kwargs)
        
        return demo


def create_interactive_app(
    model: torch.nn.Module = None,
    vocoder: Callable = None,
    precomputed_data: dict = None,
    config: AppConfig = None,
) -> InteractiveExplorer:
    """
    Factory function to create an interactive exploration app.
    
    Args:
        model: CFM model (optional)
        vocoder: Vocoder for audio (optional)
        precomputed_data: Pre-computed trajectory data (optional)
        config: Application configuration
    
    Returns:
        InteractiveExplorer instance
    
    Example:
        >>> # With model for real-time generation
        >>> app = create_interactive_app(model=my_model)
        >>> app.launch()
        
        >>> # With precomputed data for offline exploration
        >>> data = np.load("trajectories.npz")
        >>> app = create_interactive_app(precomputed_data=data)
        >>> app.launch()
    """
    return InteractiveExplorer(
        model=model,
        vocoder=vocoder,
        precomputed_data=precomputed_data,
        config=config,
    )


class OfflineExplorer:
    """
    Offline exploration of saved trajectory data.
    
    For analyzing pre-computed trajectories without requiring
    the model to be loaded.
    """
    
    def __init__(self, data_path: str = None, data: dict = None):
        """
        Initialize offline explorer.
        
        Args:
            data_path: Path to saved trajectory data
            data: Pre-loaded data dictionary
        """
        if data_path:
            self.data = self._load_data(data_path)
        elif data:
            self.data = data
        else:
            raise ValueError("Either data_path or data must be provided")
        
        self.visualizer = Visualizer()
        self.projector = TrajectoryProjector(ProjectionConfig())
    
    def _load_data(self, path: str) -> dict:
        """Load trajectory data from file."""
        path = Path(path)
        
        if path.suffix == '.npz':
            data = dict(np.load(path, allow_pickle=True))
        elif path.suffix == '.pt':
            data = torch.load(path, weights_only=False)
            # Convert tensors to numpy
            for key in data:
                if isinstance(data[key], torch.Tensor):
                    data[key] = data[key].numpy()
        else:
            raise ValueError(f"Unsupported file format: {path.suffix}")
        
        return data
    
    def explore(
        self,
        projection_method: str = "umap",
        n_components: int = 2,
    ) -> dict:
        """
        Run exploration pipeline.
        
        Args:
            projection_method: Projection method to use
            n_components: Number of output dimensions
        
        Returns:
            Dictionary with projected data and analysis results
        """
        # Update projector config
        method_map = {
            "pca": ProjectionMethod.PCA,
            "umap": ProjectionMethod.UMAP,
            "tsne": ProjectionMethod.TSNE,
        }
        
        self.projector.config.method = method_map.get(projection_method, ProjectionMethod.UMAP)
        self.projector.config.n_components = n_components
        
        # Project data
        projected = self.projector.project_trajectory(self.data)
        
        # Analyze
        analyzer = TrajectoryAnalyzer()
        
        # Convert to TrajectoryData for analysis
        traj = TrajectoryData(
            latent_states=torch.from_numpy(self.data['positions']) if isinstance(self.data['positions'], np.ndarray) else self.data['positions'],
            time_steps=torch.from_numpy(self.data.get('times', np.linspace(0, 1, len(self.data['positions'])))),
        )
        
        flow_stats = analyzer.compute_flow_statistics(traj)
        divergence = analyzer.compute_trajectory_divergence(traj)
        stability = analyzer.compute_stability_metrics(traj)
        
        return {
            'projected': projected,
            'flow_statistics': flow_stats,
            'divergence': divergence,
            'stability': stability,
        }
    
    def save_visualizations(self, output_dir: str, **kwargs):
        """
        Generate and save all visualizations.
        
        Args:
            output_dir: Directory for output files
            **kwargs: Additional visualization parameters
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Run exploration
        results = self.explore(**kwargs)
        projected = results['projected']
        
        # Create visualizations
        fig, _ = self.visualizer.plot_scatter_2d(projected, "Latent Space Scatter")
        self.visualizer.save_figure(fig, output_dir / "scatter_2d.png")
        
        fig, _ = self.visualizer.plot_trajectory_2d(projected, "Sample Trajectory")
        self.visualizer.save_figure(fig, output_dir / "trajectory_2d.png")
        
        if projected.get('flows') is not None:
            fig, _ = self.visualizer.plot_quiver_2d(projected, "Flow Field")
            self.visualizer.save_figure(fig, output_dir / "quiver_2d.png")
        
        # Save analysis results
        import json
        with open(output_dir / "analysis.json", 'w') as f:
            # Convert numpy types for JSON
            def convert(obj):
                if isinstance(obj, np.ndarray):
                    return obj.tolist()
                if isinstance(obj, (np.float32, np.float64)):
                    return float(obj)
                if isinstance(obj, (np.int32, np.int64)):
                    return int(obj)
                return obj
            
            analysis = {
                'flow_statistics': results['flow_statistics'],
                'divergence': results['divergence'],
                'stability': results['stability'],
            }
            
            json.dump(analysis, f, default=convert, indent=2)
        
        print(f"Visualizations saved to {output_dir}")
