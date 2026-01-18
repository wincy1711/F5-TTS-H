# Hallucination Dynamics Visualization Framework

A comprehensive toolkit for studying hallucination phenomena in conditional flow-matching (CFM) models, specifically F5-TTS. This framework enables mechanistic understanding of how internally-generated structure emerges and propagates during neural network inference.

## 🎯 Research Motivation

This work is **not** about voice cloning—it's about **mechanistic understanding**.

We aim to:
- Study hallucinations in deep neural networks as emergent internal dynamics
- Compare machine hallucinations with human hallucination mechanisms
- Move beyond black-box evaluation toward interpretable internal dynamics
- Understand **when, where, and why** hallucination emerges

## 🧠 Theoretical Background

### Hallucination as Predictive Processing Failure

In both biological and artificial neural systems, hallucination can be understood through the lens of **predictive processing**:

> "Hallucination is perception in the absence of adequate sensory input"
> — Anil Seth

Both human brains and flow-matching models are prediction machines:
- **Humans**: Generate predictions about sensory input; hallucinate when predictions dominate over sensory evidence
- **CFM Models**: Generate structure via learned velocity field; hallucinate when conditioning signal is weak

### Flow Matching Formulation

F5-TTS generates audio by integrating an ODE:

```
dx/dt = v(x, t, c)
```

Where:
- `x(t)` is the latent state at time `t`
- `v` is the learned velocity field
- `c` is the conditioning (text + audio prompt)

**Generation proceeds from noise (t=0) to data (t=1).**

### Definition of Machine Hallucination

In this framework, **hallucination** is defined as:

> Internally generated structure that **deviates from conditioning signals** while remaining **dynamically coherent**.

Key characteristics:
1. **Structured**: Not random noise, but organized patterns
2. **Deviant**: Different from what conditioning implies
3. **Coherent**: Follows consistent internal dynamics
4. **Emergent**: Arises from model processing, not input

### Connections to Human Hallucinations

| Human Condition | Mechanism | Machine Analog |
|----------------|-----------|----------------|
| Charles Bonnet Syndrome | Visual cortex generates patterns during sensory deprivation | Conditioning dropout |
| Parkinson's Hallucinations | Prediction errors in dopaminergic circuits | Flow drift |
| Schizophrenic Auditory Hallucinations | Top-down dysregulation of prediction | Gate manipulation |
| Dream States | Reduced sensory constraint on predictions | Noise injection |

## 🔬 Key Innovation: Selective Hallucination Injection

A central feature of this framework is **selective hallucination injection**:

Instead of applying interventions globally, we can enable hallucination in:
- A **single DiT block**
- **Every block**
- **Every pair of blocks**
- **Every N blocks**
- **Specific block ranges**

This allows studying:
- **Localization**: Where does hallucination originate?
- **Propagation**: How does it spread across depth?
- **Emergence vs Amplification**: Is structure created or amplified?
- **Early vs Late effects**: How does layer position matter?

## 📦 Package Structure

```
hallucination_dynamics/
├── __init__.py           # Package exports
├── intervention.py       # Selective hallucination injection
├── probes.py            # Activation/attention extraction
├── trajectory_analysis.py # ODE trajectory analysis
├── projections.py       # PCA, UMAP, t-SNE
├── visualization.py     # Static plots
├── temporal_viz.py      # Animations and GIFs
├── interactive_app.py   # Gradio exploration app
├── examples/
│   └── hallucination_analysis_demo.py
└── README.md
```

## 🚀 Quick Start

### Installation

```bash
# From the F5-TTS repository
pip install -e .

# Additional dependencies for visualization
pip install umap-learn plotly pillow
pip install gradio  # For interactive app
```

### Basic Usage

```python
from f5_tts.hallucination_dynamics import (
    HallucinationIntervenor,
    HallucinationConfig,
    TrajectoryAnalyzer,
    ProjectionEngine,
    Visualizer,
)
from f5_tts.hallucination_dynamics.intervention import InterventionType

# 1. Configure intervention
config = HallucinationConfig(
    enabled_blocks=[4, 5, 6],  # Only middle blocks
    intervention_type=InterventionType.NOISE_INJECTION,
    strength=0.3,
)

# 2. Create intervenor
intervenor = HallucinationIntervenor(model, config)

# 3. Generate with/without intervention
results = intervenor.compare_with_without_intervention(
    cond=audio_prompt,
    text=["Your text here"],
    duration=1000,
)

# 4. Analyze trajectories
analyzer = TrajectoryAnalyzer()
divergence = analyzer.compute_trajectory_divergence(
    results['hallucinated_trajectory'],
    results['clean_trajectory']
)

# 5. Project and visualize
projector = ProjectionEngine(ProjectionConfig(method="umap", n_components=2))
projected = projector.fit_transform(results['hallucinated_trajectory'].latent_states)

viz = Visualizer()
fig, ax = viz.plot_scatter_2d({'positions': projected})
```

### Run Demo

```bash
# With synthetic data (no model required)
python -m f5_tts.hallucination_dynamics.examples.hallucination_analysis_demo --synthetic

# With model
python -m f5_tts.hallucination_dynamics.examples.hallucination_analysis_demo \
    --model_path /path/to/model.safetensors
```

### Interactive Exploration

```python
from f5_tts.hallucination_dynamics import create_interactive_app

# With model for real-time generation
app = create_interactive_app(model=model, vocoder=vocoder)
app.launch()

# With precomputed data
import numpy as np
data = np.load("trajectories.npz")
app = create_interactive_app(precomputed_data=dict(data))
app.launch()
```

## 🔧 Intervention Types

### 1. Conditioning Dropout
```python
HallucinationConfig(
    intervention_type=InterventionType.CONDITIONING_DROPOUT,
    strength=0.7,
    text_dropout_prob=1.0,
    audio_dropout_prob=0.5,
)
```
Simulates sensory deprivation—the model must generate without full access to conditioning information.

### 2. Flow Drift
```python
HallucinationConfig(
    intervention_type=InterventionType.FLOW_DRIFT,
    strength=0.3,
    drift_direction=custom_direction,  # Optional
)
```
Adds systematic deviation to the predicted flow, causing the trajectory to veer away from the conditioned target.

### 3. Noise Injection
```python
HallucinationConfig(
    intervention_type=InterventionType.NOISE_INJECTION,
    strength=0.5,
    noise_std=0.1,
)
```
Injects structured (low-frequency) noise into activations, simulating perturbations that could trigger hallucination.

### 4. Gate Manipulation
```python
HallucinationConfig(
    intervention_type=InterventionType.GATE_MANIPULATION,
    strength=0.5,
    gate_scale=1.5,  # Amplify gates
)
```
Alters the attention and FFN gating mechanisms, studying how information routing affects hallucination.

### 5. Temporal Schedule
```python
def burst_schedule(t):
    """Hallucination only during t=0.3 to t=0.7"""
    if 0.3 <= t <= 0.7:
        return 1.0
    return 0.0

HallucinationConfig(
    intervention_type=InterventionType.NOISE_INJECTION,
    strength=0.5,
    temporal_schedule=burst_schedule,
)
```
Control intervention strength as a function of ODE time.

## 📊 Visualization Capabilities

### Static Visualizations
- **Scatter plots**: 2D/3D latent space projections
- **Quiver plots**: Flow vector fields showing direction and magnitude
- **Trajectory plots**: Single position evolution over ODE time
- **Comparison plots**: Side-by-side clean vs hallucinated
- **Per-block activations**: Distribution analysis
- **Divergence plots**: How trajectories separate over time
- **Dashboard**: Comprehensive multi-panel view

### Temporal Visualizations
- **Trajectory GIFs**: Watch latent states evolve
- **Comparison animations**: Side-by-side temporal evolution
- **3D rotation**: Rotating view of 3D projections
- **Flow field animation**: Evolving vector field

### Interactive Features
- **Gradio app**: Real-time parameter adjustment
- **Projection switching**: Compare PCA/UMAP/t-SNE
- **Block selection**: Focus on specific layers
- **Export**: Save data and visualizations

## 📈 Analysis Metrics

### Flow Statistics
- Mean/std flow magnitude over time
- Directional consistency (cosine similarity)
- Magnitude range and distribution

### Trajectory Divergence
- L2 distance between clean and hallucinated
- Cosine divergence
- Divergence rate (how fast it increases)

### Stability Metrics
- Local expansion rates
- Approximate Lyapunov exponent
- Stable fraction (steps with contraction)

### Phase Transitions
- Acceleration spikes
- Direction reversals
- Sudden dynamical changes

## 🎓 Research Applications

### 1. Mechanistic Interpretability
Use this framework to understand:
- Which layers are responsible for hallucination?
- How do attention patterns differ during hallucination?
- What representational changes precede hallucination?

### 2. Model Debugging
Identify conditions that lead to:
- Repetitive generation (looping)
- Off-topic content
- Acoustic artifacts

### 3. Theoretical Neuroscience
Test hypotheses about:
- Predictive processing models
- Hierarchical inference
- The role of top-down vs bottom-up information

### 4. Safety Research
Understand failure modes:
- When does the model deviate from intent?
- How can we detect emerging hallucination?
- What interventions prevent hallucination?

## 📚 Related Work

### Machine Learning
- [Mechanistic Interpretability](https://distill.pub/2020/circuits/) - Distill
- [Anthropic's Interpretability Research](https://www.anthropic.com/research)
- [Flow Matching Paper](https://arxiv.org/abs/2210.02747)

### Neuroscience
- [The Predictive Mind](https://global.oup.com/academic/product/the-predictive-mind-9780199686735) - Jakob Hohwy
- [Being You](https://www.anilseth.com/being-you/) - Anil Seth
- [The Hallucinating Brain](https://www.nature.com/articles/s41583-019-0234-1)

### Human Hallucinations
- Charles Bonnet Syndrome
- Parkinson's Disease visual hallucinations
- Schizophrenic auditory hallucinations
- Psychedelic-induced hallucinations

## 🤝 Contributing

Contributions are welcome! Areas of interest:
- Additional intervention types
- New visualization methods
- Better projection algorithms
- Integration with other models
- Theoretical analysis tools

## 📝 Citation

If you use this framework in your research, please cite:

```bibtex
@software{f5tts_hallucination_dynamics,
  title={Hallucination Dynamics Visualization Framework for F5-TTS},
  author={F5-TTS Contributors},
  year={2024},
  url={https://github.com/SWivid/F5-TTS}
}
```

## 📄 License

This project is part of F5-TTS and is released under the same license.

---

**Remember**: Hallucination is a window into the model's internal dynamics, not a bug to be hidden. By understanding hallucination, we understand generation.
