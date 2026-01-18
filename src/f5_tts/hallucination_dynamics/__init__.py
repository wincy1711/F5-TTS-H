"""
Hallucination Dynamics Visualization Framework for F5-TTS

This package provides tools for studying and visualizing hallucination phenomena
in conditional flow-matching models, specifically F5-TTS. The goal is mechanistic
understanding of how internal model dynamics deviate from conditioning signals.

Core Concepts:
- Hallucination: Internally generated structure that deviates from conditioning
  signals while remaining dynamically coherent
- Selective Injection: Enable hallucination in specific DiT blocks while keeping
  others clean, to study localization and propagation
- Flow Trajectories: Track latent state evolution across ODE time steps

Theoretical Background:
This work connects to:
- Mechanistic interpretability (Distill.pub, Anthropic)
- Predictive coding and Bayesian brain theories (Anil Seth)
- Human hallucination mechanisms in neurological conditions
  (Charles Bonnet Syndrome, Parkinson's, schizophrenia)
- Self-organized dynamical systems

Usage:
    from f5_tts.hallucination_dynamics import (
        HallucinationIntervenor,
        DynamicsProbe,
        TrajectoryAnalyzer,
        ProjectionEngine,
        Visualizer,
        TemporalVisualizer,
        create_interactive_app
    )
"""

__version__ = "0.1.0"

from .intervention import HallucinationIntervenor, HallucinationConfig
from .probes import DynamicsProbe, ProbeConfig
from .trajectory_analysis import TrajectoryAnalyzer, TrajectoryData
from .projections import ProjectionEngine, ProjectionConfig
from .visualization import Visualizer, VisualizationConfig
from .temporal_viz import TemporalVisualizer, AnimationConfig
from .interactive_app import create_interactive_app

__all__ = [
    # Core classes
    "HallucinationIntervenor",
    "HallucinationConfig",
    "DynamicsProbe", 
    "ProbeConfig",
    "TrajectoryAnalyzer",
    "TrajectoryData",
    "ProjectionEngine",
    "ProjectionConfig",
    "Visualizer",
    "VisualizationConfig",
    "TemporalVisualizer",
    "AnimationConfig",
    # Factory functions
    "create_interactive_app",
]
