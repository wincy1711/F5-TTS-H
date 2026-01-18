from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict
from datetime import datetime
from importlib.resources import files
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torchaudio
import tomli
from cached_path import cached_path
from hydra.utils import get_class
from omegaconf import OmegaConf

from f5_tts.infer.utils_infer import (
    chunk_text,
    device,
    hop_length,
    load_model,
    preprocess_ref_audio_text,
    target_rms,
    target_sample_rate,
)
from f5_tts.model.hallucination import HallucinationConfig
from f5_tts.model.trace import TraceConfig
from f5_tts.model.utils import convert_char_to_pinyin


def parse_int_list(value: str | None) -> list[int] | None:
    if value is None:
        return None
    value = value.strip()
    if not value or value.lower() == "none":
        return None
    if value.lower() == "all":
        return None
    return [int(item) for item in value.split(",") if item.strip()]


def parse_str_list(value: str | None) -> list[str]:
    if value is None:
        return []
    value = value.strip()
    if not value:
        return []
    return [item.strip() for item in value.split(",") if item.strip()]


def resolve_blocks_from_sweep(depth: int, sweep: str) -> list[list[int]]:
    if sweep == "all":
        return [list(range(depth))]
    if sweep == "single":
        return [[idx] for idx in range(depth)]
    if sweep == "pairs":
        return [[i, j] for i in range(depth) for j in range(i + 1, depth)]
    if sweep == "triples":
        return [[i, j, k] for i in range(depth) for j in range(i + 1, depth) for k in range(j + 1, depth)]
    return []


def limit_sweep(block_sets: list[list[int]], limit: int | None) -> list[list[int]]:
    if limit is None:
        return block_sets
    return block_sets[:limit]


def compute_duration(ref_audio: torch.Tensor, ref_text: str, gen_text: str, speed: float, fix_duration: float | None):
    ref_audio_len = ref_audio.shape[-1] // hop_length
    if fix_duration is not None:
        return int(fix_duration * target_sample_rate / hop_length)
    ref_text_len = max(1, len(ref_text.encode("utf-8")))
    gen_text_len = max(1, len(gen_text.encode("utf-8")))
    return ref_audio_len + int(ref_audio_len / ref_text_len * gen_text_len / speed)


def prepare_audio(ref_audio: str, device_name: str):
    audio, sr = torchaudio.load(ref_audio)
    if audio.shape[0] > 1:
        audio = torch.mean(audio, dim=0, keepdim=True)
    if sr != target_sample_rate:
        resampler = torchaudio.transforms.Resample(sr, target_sample_rate)
        audio = resampler(audio)
    audio = audio.to(device_name)
    rms = torch.sqrt(torch.mean(torch.square(audio)))
    if rms < target_rms:
        audio = audio * target_rms / rms
    return audio, target_sample_rate


def build_projector(method: str, n_components: int, seed: int | None, umap_neighbors: int, umap_min_dist: float):
    if method == "pca":
        from sklearn.decomposition import PCA

        return PCA(n_components=n_components, random_state=seed)
    if method == "tsne":
        from sklearn.manifold import TSNE

        return TSNE(
            n_components=n_components,
            random_state=seed,
            init="pca",
            learning_rate="auto",
            perplexity=30,
        )
    if method == "umap":
        import umap

        return umap.UMAP(
            n_components=n_components,
            random_state=seed,
            n_neighbors=umap_neighbors,
            min_dist=umap_min_dist,
        )
    raise ValueError(f"Unsupported projection method: {method}")


def project_embeddings(
    latents: np.ndarray,
    flow: np.ndarray | None,
    methods: Iterable[str],
    dims: Iterable[int],
    seed: int | None,
    flow_scale: float,
    umap_neighbors: int,
    umap_min_dist: float,
):
    embeddings: dict[str, dict[int, dict[str, np.ndarray]]] = {}
    steps, tokens, latent_dim = latents.shape
    positions = latents.reshape(steps * tokens, latent_dim)
    flow_endpoints = None
    if flow is not None:
        flow_endpoints = latents[:-1] + flow * flow_scale
        flow_positions = flow_endpoints.reshape((steps - 1) * tokens, latent_dim)
    for method in methods:
        embeddings[method] = {}
        for dim in dims:
            projector = build_projector(method, dim, seed, umap_neighbors, umap_min_dist)
            if method == "tsne" and flow_endpoints is not None:
                combined = np.concatenate([positions, flow_positions], axis=0)
                embedded = projector.fit_transform(combined)
                embedded_positions = embedded[: positions.shape[0]]
                embedded_flows = embedded[positions.shape[0] :]
                positions_embed = embedded_positions.reshape(steps, tokens, dim)
                flow_embed = embedded_flows.reshape(steps - 1, tokens, dim)
            else:
                positions_embed = projector.fit_transform(positions).reshape(steps, tokens, dim)
                flow_embed = None
                if flow_endpoints is not None:
                    if hasattr(projector, "transform"):
                        flow_embed = projector.transform(flow_positions).reshape(steps - 1, tokens, dim)
                    else:
                        flow_embed = None
            embeddings[method][dim] = {"positions": positions_embed, "flow_end": flow_embed}
    return embeddings


def get_color_masks(cond_mask: np.ndarray, hallucination_mask: np.ndarray | None, color_mode: str):
    if color_mode == "hallucination" and hallucination_mask is not None:
        return {"hallucinated": hallucination_mask, "clean": ~hallucination_mask}
    return {"conditioned": cond_mask, "generated": ~cond_mask}


def build_line_segments(start: np.ndarray, end: np.ndarray):
    xs = np.column_stack([start[:, 0], end[:, 0], np.full(start.shape[0], np.nan)]).ravel()
    ys = np.column_stack([start[:, 1], end[:, 1], np.full(start.shape[0], np.nan)]).ravel()
    return xs, ys


def build_line_segments_3d(start: np.ndarray, end: np.ndarray):
    xs = np.column_stack([start[:, 0], end[:, 0], np.full(start.shape[0], np.nan)]).ravel()
    ys = np.column_stack([start[:, 1], end[:, 1], np.full(start.shape[0], np.nan)]).ravel()
    zs = np.column_stack([start[:, 2], end[:, 2], np.full(start.shape[0], np.nan)]).ravel()
    return xs, ys, zs


def write_plotly_2d(
    path: Path,
    positions: np.ndarray,
    flow_end: np.ndarray | None,
    times: np.ndarray,
    cond_mask: np.ndarray,
    hallucination_mask: np.ndarray | None,
    color_mode: str,
):
    import plotly.graph_objects as go

    steps = positions.shape[0]
    masks = get_color_masks(cond_mask, hallucination_mask, color_mode)
    traces = []
    for label, mask in masks.items():
        points = positions[0][mask]
        traces.append(
            go.Scatter(
                x=points[:, 0],
                y=points[:, 1],
                mode="markers",
                name=label,
                marker=dict(size=4),
            )
        )
    if flow_end is not None:
        xs, ys = build_line_segments(positions[0], flow_end[0])
        traces.append(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines",
                name="flow",
                line=dict(width=1, color="rgba(0,0,0,0.35)"),
            )
        )

    frames = []
    for step in range(steps):
        frame_traces = []
        for label, mask in masks.items():
            points = positions[step][mask]
            frame_traces.append(go.Scatter(x=points[:, 0], y=points[:, 1], mode="markers", marker=dict(size=4)))
        if flow_end is not None and step < flow_end.shape[0]:
            xs, ys = build_line_segments(positions[step], flow_end[step])
            frame_traces.append(go.Scatter(x=xs, y=ys, mode="lines", line=dict(width=1, color="rgba(0,0,0,0.35)")))
        frames.append(go.Frame(data=frame_traces, name=str(step), layout=go.Layout(title_text=f"time={times[step]:.3f}")))

    fig = go.Figure(
        data=traces,
        frames=frames,
        layout=go.Layout(
            title=f"time={times[0]:.3f}",
            updatemenus=[
                {
                    "type": "buttons",
                    "buttons": [
                        {
                            "label": "Play",
                            "method": "animate",
                            "args": [None, {"frame": {"duration": 200, "redraw": True}, "fromcurrent": True}],
                        }
                    ],
                }
            ],
            sliders=[
                {
                    "steps": [
                        {"method": "animate", "args": [[str(i)], {"frame": {"duration": 0, "redraw": True}}], "label": str(i)}
                        for i in range(steps)
                    ]
                }
            ],
        ),
    )
    fig.write_html(path, include_plotlyjs="cdn")


def write_plotly_3d(
    path: Path,
    positions: np.ndarray,
    flow_end: np.ndarray | None,
    times: np.ndarray,
    cond_mask: np.ndarray,
    hallucination_mask: np.ndarray | None,
    color_mode: str,
):
    import plotly.graph_objects as go

    steps = positions.shape[0]
    masks = get_color_masks(cond_mask, hallucination_mask, color_mode)
    traces = []
    for label, mask in masks.items():
        points = positions[0][mask]
        traces.append(
            go.Scatter3d(
                x=points[:, 0],
                y=points[:, 1],
                z=points[:, 2],
                mode="markers",
                name=label,
                marker=dict(size=3),
            )
        )
    if flow_end is not None:
        xs, ys, zs = build_line_segments_3d(positions[0], flow_end[0])
        traces.append(
            go.Scatter3d(
                x=xs,
                y=ys,
                z=zs,
                mode="lines",
                name="flow",
                line=dict(width=2, color="rgba(0,0,0,0.35)"),
            )
        )

    frames = []
    for step in range(steps):
        frame_traces = []
        for label, mask in masks.items():
            points = positions[step][mask]
            frame_traces.append(
                go.Scatter3d(x=points[:, 0], y=points[:, 1], z=points[:, 2], mode="markers", marker=dict(size=3))
            )
        if flow_end is not None and step < flow_end.shape[0]:
            xs, ys, zs = build_line_segments_3d(positions[step], flow_end[step])
            frame_traces.append(
                go.Scatter3d(x=xs, y=ys, z=zs, mode="lines", line=dict(width=2, color="rgba(0,0,0,0.35)"))
            )
        frames.append(go.Frame(data=frame_traces, name=str(step), layout=go.Layout(title_text=f"time={times[step]:.3f}")))

    fig = go.Figure(
        data=traces,
        frames=frames,
        layout=go.Layout(
            title=f"time={times[0]:.3f}",
            updatemenus=[
                {
                    "type": "buttons",
                    "buttons": [
                        {
                            "label": "Play",
                            "method": "animate",
                            "args": [None, {"frame": {"duration": 200, "redraw": True}, "fromcurrent": True}],
                        }
                    ],
                }
            ],
            sliders=[
                {
                    "steps": [
                        {"method": "animate", "args": [[str(i)], {"frame": {"duration": 0, "redraw": True}}], "label": str(i)}
                        for i in range(steps)
                    ]
                }
            ],
        ),
    )
    fig.write_html(path, include_plotlyjs="cdn")


def write_gif(
    path: Path,
    positions: np.ndarray,
    flow_end: np.ndarray | None,
    cond_mask: np.ndarray,
    hallucination_mask: np.ndarray | None,
    color_mode: str,
    rotate: bool,
    elevation: int,
):
    import imageio.v2 as imageio
    import matplotlib.pyplot as plt

    frames = []
    masks = get_color_masks(cond_mask, hallucination_mask, color_mode)
    steps = positions.shape[0]
    for step in range(steps):
        fig = plt.figure(figsize=(6, 5))
        if positions.shape[-1] == 2:
            ax = fig.add_subplot(111)
            for label, mask in masks.items():
                points = positions[step][mask]
                ax.scatter(points[:, 0], points[:, 1], s=8, label=label)
            if flow_end is not None and step < flow_end.shape[0]:
                starts = positions[step]
                ends = flow_end[step]
                ax.quiver(
                    starts[:, 0],
                    starts[:, 1],
                    ends[:, 0] - starts[:, 0],
                    ends[:, 1] - starts[:, 1],
                    angles="xy",
                    scale_units="xy",
                    scale=1.0,
                    width=0.002,
                    color="black",
                    alpha=0.4,
                )
            ax.legend(loc="upper right")
        else:
            ax = fig.add_subplot(111, projection="3d")
            for label, mask in masks.items():
                points = positions[step][mask]
                ax.scatter(points[:, 0], points[:, 1], points[:, 2], s=8, label=label)
            if rotate:
                azim = (step * 360 / max(1, steps - 1)) % 360
                ax.view_init(elev=elevation, azim=azim)
            ax.legend(loc="upper right")
        ax.set_title(f"step {step}")
        fig.canvas.draw()
        image = np.frombuffer(fig.canvas.tostring_rgb(), dtype="uint8")
        image = image.reshape(fig.canvas.get_width_height()[::-1] + (3,))
        frames.append(image)
        plt.close(fig)
    imageio.mimsave(path, frames, fps=6)


def save_metadata(path: Path, metadata: dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, sort_keys=True)


def run_trace(
    output_dir: Path,
    model,
    ref_audio_path: str,
    ref_text: str,
    gen_text: str,
    nfe_step: int,
    cfg_strength: float,
    sway_sampling_coef: float,
    speed: float,
    fix_duration: float | None,
    seed: int | None,
    trace_config: TraceConfig,
    hallucination_config: HallucinationConfig | None,
    projection_methods: list[str],
    projection_dims: list[int],
    projection_seed: int | None,
    flow_scale: float,
    umap_neighbors: int,
    umap_min_dist: float,
    color_mode: str,
    write_html: bool,
    write_gif_flag: bool,
    rotate_gif: bool,
    rotate_elev: int,
):
    output_dir.mkdir(parents=True, exist_ok=True)
    audio, _ = prepare_audio(ref_audio_path, device)
    duration = compute_duration(audio, ref_text, gen_text, speed, fix_duration)
    text_list = [ref_text + gen_text]
    final_text_list = convert_char_to_pinyin(text_list)

    with torch.inference_mode():
        _, _, trace = model.sample(
            cond=audio,
            text=final_text_list,
            duration=duration,
            steps=nfe_step,
            cfg_strength=cfg_strength,
            sway_sampling_coef=sway_sampling_coef,
            seed=seed,
            trace_config=trace_config,
            hallucination_config=hallucination_config,
            return_trace=True,
        )

    if trace is None:
        raise RuntimeError("Trace capture failed.")

    trace_path = output_dir / "trace.npz"
    np.savez_compressed(trace_path, **trace)

    hallucination_mask = None
    if hallucination_config is not None and "cond_mask" in trace:
        if hallucination_config.apply_to == "generated":
            hallucination_mask = ~trace["cond_mask"].astype(bool)
        elif hallucination_config.apply_to == "conditioned":
            hallucination_mask = trace["cond_mask"].astype(bool)
        else:
            hallucination_mask = np.ones_like(trace["cond_mask"], dtype=bool)

    latents = trace.get("latent")
    flow = trace.get("flow")
    embeddings = project_embeddings(
        latents,
        flow,
        projection_methods,
        projection_dims,
        projection_seed,
        flow_scale,
        umap_neighbors,
        umap_min_dist,
    )

    emb_path = output_dir / "embeddings.npz"
    emb_payload = {}
    for method, dim_map in embeddings.items():
        for dim, data in dim_map.items():
            emb_payload[f"{method}_{dim}d_positions"] = data["positions"]
            if data["flow_end"] is not None:
                emb_payload[f"{method}_{dim}d_flow_end"] = data["flow_end"]
    np.savez_compressed(emb_path, **emb_payload)

    metadata = {
        "trace_path": str(trace_path),
        "embeddings_path": str(emb_path),
        "trace_config": asdict(trace_config),
        "hallucination_config": hallucination_config.public_dict() if hallucination_config is not None else None,
        "projection_methods": projection_methods,
        "projection_dims": projection_dims,
        "projection_seed": projection_seed,
        "flow_scale": flow_scale,
        "color_mode": color_mode,
    }
    save_metadata(output_dir / "metadata.json", metadata)

    times = trace["timesteps"]
    cond_mask = trace["cond_mask"].astype(bool)
    for method, dim_map in embeddings.items():
        for dim, data in dim_map.items():
            positions = data["positions"]
            flow_end = data["flow_end"]
            if write_html:
                if dim == 2:
                    write_plotly_2d(
                        output_dir / f"{method}_{dim}d.html",
                        positions,
                        flow_end,
                        times,
                        cond_mask,
                        hallucination_mask,
                        color_mode,
                    )
                elif dim == 3:
                    write_plotly_3d(
                        output_dir / f"{method}_{dim}d.html",
                        positions,
                        flow_end,
                        times,
                        cond_mask,
                        hallucination_mask,
                        color_mode,
                    )
            if write_gif_flag:
                gif_path = output_dir / f"{method}_{dim}d.gif"
                write_gif(
                    gif_path,
                    positions,
                    flow_end,
                    cond_mask,
                    hallucination_mask,
                    color_mode,
                    rotate_gif,
                    rotate_elev,
                )


def build_parser():
    parser = argparse.ArgumentParser(description="Hallucination dynamics visualization for F5-TTS.")
    parser.add_argument(
        "-c",
        "--config",
        type=str,
        default=os.path.join(files("f5_tts").joinpath("infer/examples/basic"), "basic.toml"),
        help="Config file path, default infer/examples/basic/basic.toml",
    )
    parser.add_argument("--model", type=str, help="Model name: F5TTS_v1_Base | F5TTS_Base | E2TTS_Base | etc.")
    parser.add_argument("--model_cfg", type=str, help="Path to model config yaml.")
    parser.add_argument("--ckpt_file", type=str, help="Path to checkpoint file.")
    parser.add_argument("--vocab_file", type=str, help="Path to vocab file.")
    parser.add_argument("--ref_audio", type=str, help="Reference audio file.")
    parser.add_argument("--ref_text", type=str, help="Reference text transcript.")
    parser.add_argument("--gen_text", type=str, help="Text to generate.")
    parser.add_argument("--gen_file", type=str, help="File with text to generate.")
    parser.add_argument("--output_dir", type=str, help="Output directory.")
    parser.add_argument("--output_prefix", type=str, help="Output prefix for run folder.")
    parser.add_argument("--chunk_index", type=int, default=0, help="Chunk index to analyze.")
    parser.add_argument("--max_chars", type=int, help="Override max chars for chunking.")

    parser.add_argument("--nfe_step", type=int, help="Number of ODE steps.")
    parser.add_argument("--cfg_strength", type=float, help="CFG strength.")
    parser.add_argument("--sway_sampling_coef", type=float, help="Sway sampling coefficient.")
    parser.add_argument("--speed", type=float, help="Generation speed.")
    parser.add_argument("--fix_duration", type=float, help="Fixed duration in seconds.")
    parser.add_argument("--device", type=str, help="Device to run on.")
    parser.add_argument("--seed", type=int, help="Sampling seed.")

    parser.add_argument("--hallucination_mode", type=str, default="latent_noise", help="Hallucination mode.")
    parser.add_argument("--hallucination_strength", type=float, default=0.0, help="Hallucination strength.")
    parser.add_argument("--hallucination_blocks", type=str, help="Comma-separated block indices.")
    parser.add_argument("--hallucination_apply_to", type=str, default="generated", help="generated|conditioned|all")
    parser.add_argument("--hallucination_apply_at", type=str, default="post", help="pre|post|both")
    parser.add_argument("--cond_drop_prob", type=float, default=0.0, help="Conditioning dropout prob.")
    parser.add_argument("--cond_drop_seed", type=int, help="Conditioning dropout seed.")
    parser.add_argument("--drift_seed", type=int, help="Drift seed.")

    parser.add_argument("--block_sweep", type=str, default="none", choices=["none", "single", "pairs", "triples", "all"])
    parser.add_argument("--block_sweep_limit", type=int, help="Limit sweep combinations.")

    parser.add_argument("--trace_steps", type=str, help="Comma-separated ODE step indices to trace.")
    parser.add_argument("--trace_blocks", type=str, help="Comma-separated block indices to trace.")
    parser.add_argument("--block_trace_steps", type=str, help="ODE steps to capture block traces.")
    parser.add_argument("--token_count", type=int, default=256, help="Number of tokens to trace.")
    parser.add_argument("--token_stride", type=int, help="Stride for token sampling.")
    parser.add_argument("--token_sample", type=str, default="uniform", choices=["uniform", "random"])
    parser.add_argument("--token_seed", type=int, help="Seed for random token sampling.")
    parser.add_argument("--trace_pre", action="store_true", help="Record pre-block traces.")

    parser.add_argument("--projection_methods", type=str, default="umap,pca,tsne", help="umap,pca,tsne")
    parser.add_argument("--projection_dims", type=str, default="2,3", help="Projection dims, e.g. 2,3")
    parser.add_argument("--projection_seed", type=int, help="Projection random seed.")
    parser.add_argument("--flow_scale", type=float, default=1.0, help="Scale for flow arrows.")
    parser.add_argument("--umap_neighbors", type=int, default=30, help="UMAP n_neighbors.")
    parser.add_argument("--umap_min_dist", type=float, default=0.1, help="UMAP min_dist.")
    parser.add_argument("--color_mode", type=str, default="cond", choices=["cond", "hallucination"])
    parser.add_argument("--write_html", action="store_true", help="Write Plotly HTML outputs.")
    parser.add_argument("--write_gif", action="store_true", help="Write GIF outputs.")
    parser.add_argument("--rotate_gif", action="store_true", help="Rotate 3D gif camera.")
    parser.add_argument("--rotate_elev", type=int, default=20, help="Elevation for 3D rotation.")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    config = tomli.load(open(args.config, "rb"))

    model_name = args.model or config.get("model", "F5TTS_v1_Base")
    ckpt_file = args.ckpt_file or config.get("ckpt_file", "")
    vocab_file = args.vocab_file or config.get("vocab_file", "")

    ref_audio = args.ref_audio or config.get("ref_audio", "infer/examples/basic/basic_ref_en.wav")
    ref_text = (
        args.ref_text if args.ref_text is not None else config.get("ref_text", "Some call me nature, others call me mother nature.")
    )
    gen_text = args.gen_text or config.get("gen_text", "Here we generate something just for test.")
    gen_file = args.gen_file or config.get("gen_file", "")

    output_dir = args.output_dir or config.get("output_dir", "hallucination_viz")
    output_prefix = args.output_prefix or config.get(
        "output_prefix", f"hallucination_{datetime.now().strftime(r'%Y%m%d_%H%M%S')}"
    )

    nfe_step = args.nfe_step or config.get("nfe_step", 32)
    cfg_strength = args.cfg_strength or config.get("cfg_strength", 2.0)
    sway_sampling_coef = args.sway_sampling_coef or config.get("sway_sampling_coef", -1.0)
    speed = args.speed or config.get("speed", 1.0)
    fix_duration = args.fix_duration or config.get("fix_duration", None)
    device_name = args.device or config.get("device", device)

    if "infer/examples/" in ref_audio:
        ref_audio = str(files("f5_tts").joinpath(f"{ref_audio}"))
    if "infer/examples/" in gen_file:
        gen_file = str(files("f5_tts").joinpath(f"{gen_file}"))

    if gen_file:
        with open(gen_file, "r", encoding="utf-8") as f:
            gen_text = f.read()

    ref_audio, ref_text = preprocess_ref_audio_text(ref_audio, ref_text)

    audio, sr = torchaudio.load(ref_audio)
    max_chars = args.max_chars
    if max_chars is None:
        max_chars = int(len(ref_text.encode("utf-8")) / (audio.shape[-1] / sr) * (22 - audio.shape[-1] / sr) * speed)
        max_chars = max(max_chars, 1)
    batches = chunk_text(gen_text, max_chars=max_chars)
    if not batches:
        raise ValueError("No generation text available after chunking.")
    if args.chunk_index >= len(batches):
        raise ValueError(f"chunk_index {args.chunk_index} out of range (found {len(batches)} chunks).")
    gen_text = batches[args.chunk_index]

    model_cfg = OmegaConf.load(
        args.model_cfg or config.get("model_cfg", str(files("f5_tts").joinpath(f"configs/{model_name}.yaml")))
    )
    model_cls = get_class(f"f5_tts.model.{model_cfg.model.backbone}")
    model_arc = model_cfg.model.arch
    if not ckpt_file:
        repo_name, ckpt_step, ckpt_type = "F5-TTS", 1250000, "safetensors"
        if model_name == "F5TTS_Base":
            ckpt_step = 1200000
        if model_name == "E2TTS_Base":
            repo_name = "E2-TTS"
            ckpt_step = 1200000
        ckpt_file = str(cached_path(f"hf://SWivid/{repo_name}/{model_name}/model_{ckpt_step}.{ckpt_type}"))
    model = load_model(model_cls, model_arc, ckpt_file, vocab_file=vocab_file, device=device_name)

    block_indices = parse_int_list(args.hallucination_blocks)
    hallucination_config = None
    if args.hallucination_strength > 0 or args.cond_drop_prob > 0:
        hallucination_config = HallucinationConfig(
            mode=args.hallucination_mode,
            strength=args.hallucination_strength,
            block_indices=block_indices,
            apply_to=args.hallucination_apply_to,
            apply_at=args.hallucination_apply_at,
            cond_drop_prob=args.cond_drop_prob,
            cond_drop_seed=args.cond_drop_seed,
            drift_seed=args.drift_seed,
        )

    trace_config = TraceConfig(
        token_count=args.token_count,
        token_stride=args.token_stride,
        token_sample=args.token_sample,
        token_seed=args.token_seed,
        record_steps=parse_int_list(args.trace_steps),
        record_blocks=parse_int_list(args.trace_blocks),
        block_trace_steps=parse_int_list(args.block_trace_steps),
        record_pre=args.trace_pre,
        record_post=True,
    )

    projection_methods = parse_str_list(args.projection_methods)
    projection_dims = parse_int_list(args.projection_dims) or [2]

    run_dir = Path(output_dir) / output_prefix
    sweep = args.block_sweep
    if sweep != "none":
        depth = model.transformer.depth
        block_sets = limit_sweep(resolve_blocks_from_sweep(depth, sweep), args.block_sweep_limit)
        for block_set in block_sets:
            sweep_dir = run_dir / f"blocks_{'-'.join(str(i) for i in block_set)}"
            hallucination_config = HallucinationConfig(
                mode=args.hallucination_mode,
                strength=args.hallucination_strength,
                block_indices=block_set,
                apply_to=args.hallucination_apply_to,
                apply_at=args.hallucination_apply_at,
                cond_drop_prob=args.cond_drop_prob,
                cond_drop_seed=args.cond_drop_seed,
                drift_seed=args.drift_seed,
            )
            run_trace(
                output_dir=sweep_dir,
                model=model,
                ref_audio_path=ref_audio,
                ref_text=ref_text,
                gen_text=gen_text,
                nfe_step=nfe_step,
                cfg_strength=cfg_strength,
                sway_sampling_coef=sway_sampling_coef,
                speed=speed,
                fix_duration=fix_duration,
                seed=args.seed,
                trace_config=trace_config,
                hallucination_config=hallucination_config,
                projection_methods=projection_methods,
                projection_dims=projection_dims,
                projection_seed=args.projection_seed,
                flow_scale=args.flow_scale,
                umap_neighbors=args.umap_neighbors,
                umap_min_dist=args.umap_min_dist,
                color_mode=args.color_mode,
                write_html=args.write_html,
                write_gif_flag=args.write_gif,
                rotate_gif=args.rotate_gif,
                rotate_elev=args.rotate_elev,
            )
    else:
        run_trace(
            output_dir=run_dir,
            model=model,
            ref_audio_path=ref_audio,
            ref_text=ref_text,
            gen_text=gen_text,
            nfe_step=nfe_step,
            cfg_strength=cfg_strength,
            sway_sampling_coef=sway_sampling_coef,
            speed=speed,
            fix_duration=fix_duration,
            seed=args.seed,
            trace_config=trace_config,
            hallucination_config=hallucination_config,
            projection_methods=projection_methods,
            projection_dims=projection_dims,
            projection_seed=args.projection_seed,
            flow_scale=args.flow_scale,
            umap_neighbors=args.umap_neighbors,
            umap_min_dist=args.umap_min_dist,
            color_mode=args.color_mode,
            write_html=args.write_html,
            write_gif_flag=args.write_gif,
            rotate_gif=args.rotate_gif,
            rotate_elev=args.rotate_elev,
        )


if __name__ == "__main__":
    main()
