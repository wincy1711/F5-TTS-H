# Hallucination Dynamics Visualization

This document describes the hallucination dynamics tooling for F5-TTS. The goal is mechanistic analysis of
hallucination-like dynamics in conditional flow matching, not voice cloning.

## What the tooling captures

The visualizer focuses on internal dynamics:

- ODE trajectories of the latent state across time
- Flow vectors (dx/dt) for quiver plots
- 2D and 3D projections using UMAP (primary), PCA, and t-SNE (secondary)
- Conditioning masks (conditioned vs generated regions)
- Optional block-level traces for depth-localized analysis
- Exportable embeddings for offline analysis

Artifacts are stored in the output directory as:

- `trace.npz` (latents, flows, masks, optional block traces)
- `embeddings.npz` (2D/3D projections for each method)
- `metadata.json` (configuration and run metadata)
- Interactive Plotly HTMLs (optional)
- GIFs (optional)

## Quick start

```bash
f5-tts_hallucination-viz --write_html --write_gif
```

Typical flags for selective hallucination injection:

```bash
f5-tts_hallucination-viz \
  --hallucination_mode latent_noise \
  --hallucination_strength 0.15 \
  --hallucination_blocks 4,8,12 \
  --hallucination_apply_to generated \
  --trace_steps 0,4,8,16,32 \
  --block_trace_steps 16 \
  --write_html
```

To sweep block combinations:

```bash
f5-tts_hallucination-viz --block_sweep pairs --block_sweep_limit 24
```

## Selective hallucination injection

The injection is applied at specific transformer blocks during inference. It is opt-in and does not alter
training or default inference outputs.

Supported injection modes:

- `latent_noise`: adds Gaussian noise to selected blocks
- `latent_resample`: partially resamples the latent state with noise
- `latent_drift`: injects a persistent drift direction per block

The `apply_to` flag determines the spatial mask:

- `generated` modifies only unconditioned regions
- `conditioned` modifies only conditioned regions (gating mismatch)
- `all` modifies the full latent field

Use `cond_drop_prob` to induce partial conditioning dropout that creates structured deviation
in the generated region while preserving dynamic coherence.

## Interpreting the visualizations

Focus on three axes:

1. **Time**: how latent trajectories evolve across ODE time
2. **Depth**: how perturbations injected at specific blocks propagate
3. **Conditioning**: where the model deviates from conditioned content

Key comparisons:

- Hallucination OFF vs ON
- Early block vs late block injection
- Generated vs conditioned region in the same run

Look for structured, coherent deviations rather than random scatter. Those are the signatures of
internally generated structure.

## Training vs inference dynamics

Flow matching training optimizes a vector field that maps noise to data. Inference integrates this field
as an ODE. Even when training loss is low, inference can still diverge from conditioning because:

- The learned field may be locally accurate but globally unstable.
- ODE integration amplifies small deviations over time.
- Attention mixes conditioning signals, so mismatches in one pathway can leak across the latent field.

This is analogous to predictive processing in neuroscience: the system can become overly driven by its
internal model when external constraints are weakened or misrouted. That is the regime where hallucination
emerges as a coherent but misaligned structure.

## Architectural changes and rationale

The implementation adds two opt-in components:

- `f5_tts.model.hallucination.HallucinationConfig` to describe where and how to inject hallucination
- `f5_tts.model.trace.TraceConfig` and `TraceCollector` to capture trajectory and block-level traces

These are passed only when explicitly enabled via `CFM.sample`. Default inference and training are unchanged.
The transformer backbones accept optional `hallucination` and `trace` parameters to enable selective injection
and tracing without affecting the standard forward path.

## Notes

- Use `token_count` or `token_stride` to control trace size and memory use.
- UMAP provides stable global structure for small perturbations. t-SNE is included for local structure checks.
- Use `projection_seed` and `token_sample` for consistent sampling across runs.
