"""
Projection Engine Module

Provides dimensionality reduction tools for visualizing high-dimensional
latent dynamics. Supported methods:
- PCA: Linear projection, fast, preserves global structure
- UMAP: Non-linear, preserves local and some global structure
- t-SNE: Non-linear, focuses on local structure

Theoretical Motivation:
    High-dimensional latent spaces are difficult to interpret directly.
    Projection enables visualization of:
    - Cluster structure (are hallucinated samples separable?)
    - Trajectory paths (how does generation evolve?)
    - Phase space portraits (attractor dynamics)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Union

import numpy as np
import torch


class ProjectionMethod(Enum):
    """Available projection methods."""
    PCA = "pca"
    UMAP = "umap"
    TSNE = "tsne"


@dataclass
class ProjectionConfig:
    """
    Configuration for projection.
    
    Attributes:
        method: Projection method to use
        n_components: Number of output dimensions (2 or 3)
        random_state: Random seed for reproducibility
        
        # UMAP-specific
        umap_n_neighbors: Number of neighbors for UMAP
        umap_min_dist: Minimum distance parameter for UMAP
        umap_metric: Distance metric for UMAP
        
        # t-SNE specific
        tsne_perplexity: Perplexity parameter for t-SNE
        tsne_learning_rate: Learning rate for t-SNE
        tsne_n_iter: Number of iterations for t-SNE
        
        # General
        normalize_input: Whether to normalize input before projection
        fit_subset_size: If set, fit on a random subset of this size
    """
    method: ProjectionMethod = ProjectionMethod.UMAP
    n_components: int = 2
    random_state: int = 42
    
    # UMAP parameters
    umap_n_neighbors: int = 15
    umap_min_dist: float = 0.1
    umap_metric: str = "euclidean"
    
    # t-SNE parameters
    tsne_perplexity: float = 30.0
    tsne_learning_rate: Union[float, str] = "auto"
    tsne_n_iter: int = 1000
    
    # General
    normalize_input: bool = True
    fit_subset_size: Optional[int] = None


class ProjectionEngine:
    """
    Engine for projecting high-dimensional latents to low dimensions.
    
    This class manages dimensionality reduction for visualization of
    hallucination dynamics. It supports fitting on one dataset and
    transforming others, enabling consistent projections across
    clean vs hallucinated comparisons.
    
    Theory:
        For mechanistic interpretability, we need to visualize how
        latent representations evolve. Key considerations:
        
        PCA: Good for capturing dominant variance directions.
             Useful for identifying principal modes of hallucination.
        
        UMAP: Preserves both local and global structure.
              Good for identifying clusters and transitions.
              Primary recommendation for this research.
        
        t-SNE: Emphasizes local structure.
               Good for cluster separation but distorts distances.
    
    Example:
        >>> config = ProjectionConfig(method=ProjectionMethod.UMAP, n_components=2)
        >>> engine = ProjectionEngine(config)
        >>> projected = engine.fit_transform(latent_data)
        >>> projected_test = engine.transform(test_data)
    """
    
    def __init__(self, config: ProjectionConfig):
        """
        Initialize projection engine.
        
        Args:
            config: Projection configuration
        """
        self.config = config
        self._reducer = None
        self._fitted = False
        self._fit_mean = None
        self._fit_std = None
    
    def _create_reducer(self):
        """Create the dimensionality reduction object."""
        if self.config.method == ProjectionMethod.PCA:
            from sklearn.decomposition import PCA
            self._reducer = PCA(
                n_components=self.config.n_components,
                random_state=self.config.random_state
            )
        
        elif self.config.method == ProjectionMethod.UMAP:
            try:
                import umap
                self._reducer = umap.UMAP(
                    n_components=self.config.n_components,
                    n_neighbors=self.config.umap_n_neighbors,
                    min_dist=self.config.umap_min_dist,
                    metric=self.config.umap_metric,
                    random_state=self.config.random_state,
                )
            except ImportError:
                raise ImportError(
                    "UMAP not installed. Install with: pip install umap-learn"
                )
        
        elif self.config.method == ProjectionMethod.TSNE:
            from sklearn.manifold import TSNE
            self._reducer = TSNE(
                n_components=self.config.n_components,
                perplexity=self.config.tsne_perplexity,
                learning_rate=self.config.tsne_learning_rate,
                n_iter=self.config.tsne_n_iter,
                random_state=self.config.random_state,
            )
    
    def _preprocess(
        self, 
        data: Union[np.ndarray, torch.Tensor],
        fit: bool = False
    ) -> np.ndarray:
        """Preprocess data before projection."""
        # Convert to numpy
        if isinstance(data, torch.Tensor):
            data = data.detach().cpu().numpy()
        
        # Ensure 2D
        original_shape = data.shape
        if data.ndim > 2:
            data = data.reshape(-1, data.shape[-1])
        
        # Normalize
        if self.config.normalize_input:
            if fit:
                self._fit_mean = data.mean(axis=0)
                self._fit_std = data.std(axis=0) + 1e-8
            
            if self._fit_mean is not None:
                data = (data - self._fit_mean) / self._fit_std
        
        return data, original_shape
    
    def fit(
        self, 
        data: Union[np.ndarray, torch.Tensor]
    ) -> 'ProjectionEngine':
        """
        Fit the projection to data.
        
        Args:
            data: High-dimensional data [n_samples, n_features] or
                  [batch, seq, features]
        
        Returns:
            self for chaining
        """
        data, _ = self._preprocess(data, fit=True)
        
        # Subsample if requested
        if self.config.fit_subset_size and len(data) > self.config.fit_subset_size:
            rng = np.random.RandomState(self.config.random_state)
            indices = rng.choice(len(data), self.config.fit_subset_size, replace=False)
            fit_data = data[indices]
        else:
            fit_data = data
        
        # Create and fit reducer
        self._create_reducer()
        
        if self.config.method == ProjectionMethod.TSNE:
            # t-SNE doesn't have separate fit, so we store the data
            self._fit_data = fit_data
        else:
            self._reducer.fit(fit_data)
        
        self._fitted = True
        return self
    
    def transform(
        self, 
        data: Union[np.ndarray, torch.Tensor],
        return_original_shape: bool = False
    ) -> Union[np.ndarray, tuple[np.ndarray, tuple]]:
        """
        Transform data using fitted projection.
        
        Args:
            data: High-dimensional data
            return_original_shape: Whether to return the original shape
        
        Returns:
            Projected data, optionally with original shape info
        """
        if not self._fitted:
            raise RuntimeError("ProjectionEngine must be fitted before transform")
        
        data, original_shape = self._preprocess(data, fit=False)
        
        if self.config.method == ProjectionMethod.TSNE:
            # t-SNE requires fitting on combined data
            combined = np.vstack([self._fit_data, data])
            projected = self._reducer.fit_transform(combined)
            projected = projected[len(self._fit_data):]
        else:
            projected = self._reducer.transform(data)
        
        if return_original_shape:
            return projected, original_shape
        return projected
    
    def fit_transform(
        self, 
        data: Union[np.ndarray, torch.Tensor],
        return_original_shape: bool = False
    ) -> Union[np.ndarray, tuple[np.ndarray, tuple]]:
        """
        Fit and transform in one step.
        
        Args:
            data: High-dimensional data
            return_original_shape: Whether to return original shape
        
        Returns:
            Projected data
        """
        data, original_shape = self._preprocess(data, fit=True)
        
        # Subsample for fitting if needed
        if self.config.fit_subset_size and len(data) > self.config.fit_subset_size:
            rng = np.random.RandomState(self.config.random_state)
            indices = rng.choice(len(data), self.config.fit_subset_size, replace=False)
            fit_data = data[indices]
        else:
            fit_data = data
        
        self._create_reducer()
        
        if self.config.method == ProjectionMethod.TSNE:
            projected = self._reducer.fit_transform(data)
            self._fit_data = fit_data
        else:
            self._reducer.fit(fit_data)
            projected = self._reducer.transform(data)
        
        self._fitted = True
        
        if return_original_shape:
            return projected, original_shape
        return projected
    
    def get_explained_variance(self) -> Optional[np.ndarray]:
        """Get explained variance ratio (PCA only)."""
        if self.config.method == ProjectionMethod.PCA and self._fitted:
            return self._reducer.explained_variance_ratio_
        return None
    
    def get_components(self) -> Optional[np.ndarray]:
        """Get principal components (PCA only)."""
        if self.config.method == ProjectionMethod.PCA and self._fitted:
            return self._reducer.components_
        return None


class TrajectoryProjector:
    """
    Specialized projector for trajectory data.
    
    Handles the structure of trajectory data (time x position x features)
    and provides utilities for projecting while preserving temporal structure.
    """
    
    def __init__(self, config: ProjectionConfig):
        """
        Initialize trajectory projector.
        
        Args:
            config: Projection configuration
        """
        self.config = config
        self.engine = ProjectionEngine(config)
    
    def project_trajectory(
        self, 
        trajectory_data: dict,
        fit: bool = True
    ) -> dict:
        """
        Project trajectory data.
        
        Args:
            trajectory_data: Dictionary with 'positions' key containing
                            [steps, batch, pos, dim] array
            fit: Whether to fit the projection (or use existing)
        
        Returns:
            Dictionary with projected positions
        """
        positions = trajectory_data['positions']
        
        # Original shape: [steps, batch, pos, dim]
        steps, batch, pos, dim = positions.shape
        
        # Flatten for projection
        flat = positions.reshape(-1, dim)
        
        # Project
        if fit:
            projected = self.engine.fit_transform(flat)
        else:
            projected = self.engine.transform(flat)
        
        # Reshape back
        proj_dim = projected.shape[-1]
        projected = projected.reshape(steps, batch, pos, proj_dim)
        
        result = {
            'positions': projected,
            'times': trajectory_data.get('times'),
            'conditioning_mask': trajectory_data.get('conditioning_mask'),
            'metadata': trajectory_data.get('metadata', {}),
        }
        
        # Project flows if present
        if 'flows' in trajectory_data and trajectory_data['flows'] is not None:
            flows = trajectory_data['flows']
            flow_steps = flows.shape[0]
            flat_flows = flows.reshape(-1, dim)
            
            # For flows, we use the same projection but just the linear part
            # This is an approximation for non-linear methods
            if self.config.method == ProjectionMethod.PCA:
                projected_flows = self.engine.transform(flat_flows)
            else:
                # For UMAP/t-SNE, project flow endpoints and compute difference
                # This is a rough approximation
                projected_flows = self.engine.transform(flat_flows)
            
            result['flows'] = projected_flows.reshape(flow_steps, batch, pos, proj_dim)
        
        return result
    
    def project_comparison(
        self, 
        clean_trajectory: dict,
        hallucinated_trajectory: dict
    ) -> tuple[dict, dict]:
        """
        Project both trajectories using a common projection.
        
        Args:
            clean_trajectory: Clean trajectory data
            hallucinated_trajectory: Hallucinated trajectory data
        
        Returns:
            Tuple of (projected_clean, projected_hallucinated)
        """
        # Combine data for fitting
        clean_pos = clean_trajectory['positions']
        hall_pos = hallucinated_trajectory['positions']
        
        combined = np.concatenate([
            clean_pos.reshape(-1, clean_pos.shape[-1]),
            hall_pos.reshape(-1, hall_pos.shape[-1])
        ], axis=0)
        
        # Fit on combined data
        self.engine.fit(combined)
        
        # Project separately
        projected_clean = self.project_trajectory(clean_trajectory, fit=False)
        projected_hall = self.project_trajectory(hallucinated_trajectory, fit=False)
        
        return projected_clean, projected_hall


class IncrementalProjector:
    """
    Projector that can incrementally update with new data.
    
    Useful for streaming visualization or interactive exploration
    where new samples are added over time.
    """
    
    def __init__(self, config: ProjectionConfig):
        """
        Initialize incremental projector.
        
        Args:
            config: Projection configuration (must be PCA for incremental)
        """
        if config.method != ProjectionMethod.PCA:
            raise ValueError("Incremental projection only supports PCA")
        
        self.config = config
        self._buffer = []
        self._max_buffer_size = 10000
        self._reducer = None
        self._fitted = False
    
    def add_samples(self, data: Union[np.ndarray, torch.Tensor]):
        """Add new samples to the buffer."""
        if isinstance(data, torch.Tensor):
            data = data.detach().cpu().numpy()
        
        if data.ndim > 2:
            data = data.reshape(-1, data.shape[-1])
        
        self._buffer.append(data)
        
        # Consolidate buffer if too large
        total_samples = sum(len(d) for d in self._buffer)
        if total_samples > self._max_buffer_size:
            self._consolidate_buffer()
    
    def _consolidate_buffer(self):
        """Consolidate buffer and refit."""
        combined = np.vstack(self._buffer)
        
        # Subsample to max size
        if len(combined) > self._max_buffer_size:
            rng = np.random.RandomState(self.config.random_state)
            indices = rng.choice(len(combined), self._max_buffer_size, replace=False)
            combined = combined[indices]
        
        self._buffer = [combined]
        
        # Refit
        from sklearn.decomposition import PCA
        self._reducer = PCA(
            n_components=self.config.n_components,
            random_state=self.config.random_state
        )
        self._reducer.fit(combined)
        self._fitted = True
    
    def transform(self, data: Union[np.ndarray, torch.Tensor]) -> np.ndarray:
        """Transform data using current projection."""
        if not self._fitted:
            # Force initial fit
            self.add_samples(data)
            self._consolidate_buffer()
        
        if isinstance(data, torch.Tensor):
            data = data.detach().cpu().numpy()
        
        if data.ndim > 2:
            original_shape = data.shape
            data = data.reshape(-1, data.shape[-1])
            projected = self._reducer.transform(data)
            return projected.reshape(original_shape[:-1] + (self.config.n_components,))
        
        return self._reducer.transform(data)


def create_projection_grid(
    data: Union[np.ndarray, torch.Tensor],
    methods: list[ProjectionMethod] = None,
    n_components: int = 2,
    **kwargs
) -> dict[str, np.ndarray]:
    """
    Create projections using multiple methods for comparison.
    
    Args:
        data: High-dimensional data
        methods: List of methods to use (default: all)
        n_components: Output dimensions
        **kwargs: Additional config parameters
    
    Returns:
        Dictionary mapping method name to projected data
    """
    if methods is None:
        methods = [ProjectionMethod.PCA, ProjectionMethod.UMAP, ProjectionMethod.TSNE]
    
    results = {}
    
    for method in methods:
        try:
            config = ProjectionConfig(
                method=method,
                n_components=n_components,
                **kwargs
            )
            engine = ProjectionEngine(config)
            projected = engine.fit_transform(data)
            results[method.value] = projected
        except Exception as e:
            print(f"Warning: {method.value} projection failed: {e}")
    
    return results
