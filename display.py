# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Display utilities for computational lithography visualization.

This module provides reusable functions to display:
- Binary mask images (circuit patterns)
- Optical kernels (Hopkins diffraction model)
- Aerial images (FFT convolution results)

All display functions accept data as arguments - no hardcoded paths.
"""

import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from pathlib import Path


# =============================================================================
# Image Loading Utilities
# =============================================================================

def load_mask_image(path: str | Path) -> np.ndarray:
    """
    Load a mask image from a PNG file.

    Args:
        path: Path to the PNG file (grayscale or RGB).

    Returns:
        2D numpy array with values in [0, 1].
    """
    img = plt.imread(str(path))
    # Handle RGB images by converting to grayscale
    if img.ndim == 3:
        img = img.mean(axis=-1)
    # Normalize to [0, 1] if needed
    if img.max() > 1.0:
        img = img / 255.0
    return img.astype(np.float32)


def load_kernels(path: str | Path, device: str = "cpu") -> torch.Tensor:
    """
    Load optical kernels from a PyTorch file.

    Args:
        path: Path to the .pt file containing kernels.
        device: Device to load tensors to.

    Returns:
        Complex tensor of shape (num_kernels, height, width).
    """
    kernels = torch.load(str(path), map_location=device, weights_only=False)
    # OpenILT format is (H, W, num_kernels), transpose to (num_kernels, H, W)
    # Detect by checking if last dimension is smallest (likely num_kernels)
    if kernels.ndim == 3 and kernels.shape[2] < kernels.shape[0]:
        # Shape is (H, W, K), convert to (K, H, W)
        kernels = kernels.permute(2, 0, 1)
    return kernels


def load_aerial_image(path: str | Path) -> np.ndarray:
    """
    Load an aerial image from a PNG or NPY file.

    Args:
        path: Path to the image file.

    Returns:
        2D numpy array (grayscale intensity).
    """
    path = Path(path)
    if path.suffix == ".npy":
        return np.load(str(path)).astype(np.float32)
    else:
        img = plt.imread(str(path))
        if img.ndim == 3:
            img = img.mean(axis=-1)
        return img.astype(np.float32)


# =============================================================================
# Display Functions
# =============================================================================

def display_mask(
    image: np.ndarray,
    ax: plt.Axes | None = None,
    title: str = "Mask",
    cmap: str = "binary_r",
    show_colorbar: bool = False,
) -> plt.Axes:
    """
    Display a binary mask image.

    Args:
        image: 2D array representing the mask.
        ax: Matplotlib axes to plot on. If None, creates new figure.
        title: Title for the plot.
        cmap: Colormap to use.
        show_colorbar: Whether to show a colorbar.

    Returns:
        The axes object.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 6))

    im = ax.imshow(image, cmap=cmap, interpolation="nearest")
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.axis("off")

    if show_colorbar:
        plt.colorbar(im, ax=ax, fraction=0.03, pad=0.01)

    return ax


def display_kernels(
    kernels: torch.Tensor | np.ndarray,
    axes: np.ndarray | None = None,
    num_to_show: int = 6,
    show_magnitude: bool = True,
    cmap: str = "viridis",
    title_prefix: str = "Kernel",
) -> np.ndarray:
    """
    Display a grid of optical kernels.

    Args:
        kernels: Complex tensor of shape (num_kernels, H, W).
        axes: Array of matplotlib axes. If None, creates new figure.
        num_to_show: Number of kernels to display.
        show_magnitude: If True, show magnitude; else show real part.
        cmap: Colormap to use.
        title_prefix: Prefix for subplot titles.

    Returns:
        Array of axes objects.
    """
    if isinstance(kernels, torch.Tensor):
        kernels = kernels.cpu().numpy()

    num_to_show = min(num_to_show, kernels.shape[0])

    # Calculate grid dimensions
    ncols = min(num_to_show, 6)
    nrows = (num_to_show + ncols - 1) // ncols

    if axes is None:
        fig, axes = plt.subplots(nrows, ncols, figsize=(2.5 * ncols, 2.5 * nrows))
        if num_to_show == 1:
            axes = np.array([[axes]])
        elif nrows == 1:
            axes = axes.reshape(1, -1)

    axes_flat = axes.flatten()

    for i in range(num_to_show):
        kernel = kernels[i]
        if show_magnitude:
            data = np.abs(kernel)
            label = f"{title_prefix} {i} (mag)"
        else:
            data = kernel.real
            label = f"{title_prefix} {i} (real)"

        axes_flat[i].imshow(data, cmap=cmap, interpolation="nearest")
        axes_flat[i].set_title(label, fontsize=9)
        axes_flat[i].axis("off")

    # Hide unused axes
    for i in range(num_to_show, len(axes_flat)):
        axes_flat[i].axis("off")

    return axes


def display_aerial(
    image: np.ndarray,
    ax: plt.Axes | None = None,
    title: str = "Aerial Image",
    cmap: str = "inferno",
    show_colorbar: bool = True,
    vmin: float | None = None,
    vmax: float | None = None,
    cutline_y: int | None = None,
    cutline_color: str = "cyan",
    cutline_xlim: tuple[int, int] | None = None,
) -> plt.Axes:
    """
    Display an aerial image (grayscale intensity from optical simulation).

    Args:
        image: 2D array representing aerial intensity.
        ax: Matplotlib axes to plot on. If None, creates new figure.
        title: Title for the plot.
        cmap: Colormap to use (inferno/hot work well for intensity).
        show_colorbar: Whether to show a colorbar.
        vmin: Minimum value for color scaling.
        vmax: Maximum value for color scaling.
        cutline_y: If provided, draw a horizontal cutline at this y position.
        cutline_color: Color for the cutline.
        cutline_xlim: If provided, limit cutline to this (xmin, xmax) range.

    Returns:
        The axes object.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 6))

    im = ax.imshow(image, cmap=cmap, interpolation="nearest", vmin=vmin, vmax=vmax)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.axis("off")

    if cutline_y is not None:
        if cutline_xlim is not None:
            ax.hlines(y=cutline_y, xmin=cutline_xlim[0], xmax=cutline_xlim[1],
                     color=cutline_color, linestyle="--", linewidth=1.5, alpha=0.8)
        else:
            ax.axhline(y=cutline_y, color=cutline_color, linestyle="--", linewidth=1.5, alpha=0.8)

    if show_colorbar:
        plt.colorbar(im, ax=ax, fraction=0.03, pad=0.01)

    return ax


def display_cutline(
    image: np.ndarray,
    y_position: int,
    ax: plt.Axes | None = None,
    title: str = "Intensity Profile",
    color: str = "cyan",
    xlabel: str = "X Position (pixels)",
    ylabel: str = "Intensity",
    threshold: float | None = None,
    overlay_image: np.ndarray | None = None,
    overlay_color: str = "#76b900",  # NVIDIA green
    overlay_label: str = "cuTile",
    primary_label: str = "CuPy",
) -> plt.Axes:
    """
    Display a 1D intensity profile (cutline) through an image.

    Args:
        image: 2D array to extract profile from.
        y_position: Row index for horizontal cutline.
        ax: Matplotlib axes to plot on. If None, creates new figure.
        title: Title for the plot.
        color: Line/fill color for primary image.
        xlabel: X-axis label.
        ylabel: Y-axis label.
        threshold: If provided, draw a horizontal threshold line.
        overlay_image: If provided, draw a line overlay from this image.
        overlay_color: Color for the overlay line.
        overlay_label: Legend label for overlay.
        primary_label: Legend label for primary fill.

    Returns:
        The axes object.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 3))

    profile = image[y_position, :]
    x = np.arange(len(profile))

    # Primary: filled area
    ax.fill_between(x, 0, profile, alpha=0.3, color=color, label=primary_label)
    ax.plot(x, profile, color=color, linewidth=1.0, alpha=0.7)

    # Overlay: line only (if provided)
    if overlay_image is not None:
        overlay_profile = overlay_image[y_position, :]
        ax.plot(x, overlay_profile, color=overlay_color, linewidth=2.0,
                linestyle="-", label=overlay_label)

    if threshold is not None:
        ax.axhline(y=threshold, color="red", linestyle="--", linewidth=1,
                   label=f"Threshold = {threshold:.3f}")

    # Show legend if we have overlay or threshold
    if overlay_image is not None or threshold is not None:
        ax.legend(loc="upper right", fontsize=9)

    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlim(0, len(profile) - 1)

    # Set y limit based on max of both profiles
    max_val = profile.max()
    if overlay_image is not None:
        max_val = max(max_val, overlay_image[y_position, :].max())
    ax.set_ylim(0, max(max_val * 1.1, 0.01))
    ax.grid(True, alpha=0.3)

    return ax


def display_lithography_result(
    mask: np.ndarray,
    kernels: torch.Tensor | np.ndarray,
    aerial: np.ndarray | None = None,
    num_kernels_to_show: int = 6,
    figsize: tuple[int, int] | None = None,
    suptitle: str = "Computational Lithography: FFT Convolution",
    cutline_y: int | None = None,
    threshold: float | None = None,
) -> plt.Figure:
    """
    Create a complete visualization of the lithography simulation.

    Layout:
    - Left: Mask image
    - Middle: Grid of optical kernels
    - Right: Aerial image (if provided)
    - Bottom (if cutline_y provided): Intensity profile along cutline

    Args:
        mask: 2D binary mask array.
        kernels: Complex kernel tensor (num_kernels, H, W).
        aerial: 2D aerial image array (optional).
        num_kernels_to_show: Number of kernels to display.
        figsize: Figure size. Auto-calculated if None.
        suptitle: Super title for the figure.
        cutline_y: If provided, add cutline visualization at this y position.
        threshold: If provided with cutline, draw threshold line on profile.

    Returns:
        The figure object.
    """
    has_aerial = aerial is not None
    has_cutline = cutline_y is not None and has_aerial
    ncols = 3 if has_aerial else 2
    nrows = 2 if has_cutline else 1

    if figsize is None:
        if has_cutline:
            figsize = (6 * ncols, 8)
        else:
            figsize = (6 * ncols, 6)

    fig = plt.figure(figsize=figsize)

    # Create grid spec for flexible layout
    if has_cutline:
        # 2 rows: top for main images, bottom for cutline plot
        gs = fig.add_gridspec(2, ncols, width_ratios=[1, 1.2, 1],
                              height_ratios=[3, 1], hspace=0.4, wspace=0.3)
    elif has_aerial:
        gs = fig.add_gridspec(1, 3, width_ratios=[1, 1.2, 1], wspace=0.3)
    else:
        gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.2], wspace=0.3)

    # Mask (left column)
    ax_mask = fig.add_subplot(gs[0, 0])
    display_mask(mask, ax=ax_mask, title="Input Mask")

    # Kernels (middle column)
    ax_kernels = fig.add_subplot(gs[0, 1])
    if isinstance(kernels, torch.Tensor):
        kernels_np = kernels.cpu().numpy()
    else:
        kernels_np = kernels

    # Show first few kernels as a composite
    n_show = min(num_kernels_to_show, kernels_np.shape[0])
    kernel_grid_cols = 6
    kernel_grid_rows = (n_show + kernel_grid_cols - 1) // kernel_grid_cols

    # Create composite kernel image
    kh, kw = kernels_np.shape[1], kernels_np.shape[2]
    padding = 2
    composite_h = kernel_grid_rows * (kh + padding) - padding
    composite_w = kernel_grid_cols * (kw + padding) - padding
    composite = np.zeros((composite_h, composite_w))

    for i in range(n_show):
        row = i // kernel_grid_cols
        col = i % kernel_grid_cols
        y = row * (kh + padding)
        x = col * (kw + padding)
        mag = np.abs(kernels_np[i])
        mag = mag / mag.max()  # Normalize each kernel
        composite[y:y+kh, x:x+kw] = mag

    ax_kernels.imshow(composite, cmap="viridis", interpolation="nearest")
    ax_kernels.set_title(f"Optical Kernels (showing {n_show} of {kernels_np.shape[0]})",
                         fontsize=12, fontweight="bold")
    ax_kernels.axis("off")

    # Aerial image (right column, if provided)
    if has_aerial:
        ax_aerial = fig.add_subplot(gs[0, 2])
        display_aerial(aerial, ax=ax_aerial, title="Aerial Image",
                      cutline_y=cutline_y if has_cutline else None)

    # Cutline profile (bottom row, spanning all columns)
    if has_cutline:
        ax_cutline = fig.add_subplot(gs[1, :])
        display_cutline(aerial, y_position=cutline_y, ax=ax_cutline,
                       title=f"Intensity Profile at Y = {cutline_y}",
                       threshold=threshold)

    fig.suptitle(suptitle, fontsize=14, fontweight="bold", y=1.02)

    return fig


def display_lithography_comparison(
    mask: np.ndarray,
    kernels: torch.Tensor | np.ndarray,
    aerial_cupy: np.ndarray,
    aerial_cutile: np.ndarray,
    num_kernels_to_show: int = 6,
    figsize: tuple[int, int] | None = None,
    suptitle: str = "Optical Imaging: CuPy vs cuTile FFT",
    cutline_y: int | None = None,
    threshold: float | None = None,
    cutline_xlim: tuple[int, int] | None = None,
    debug_frames: bool = False,
) -> plt.Figure:
    """
    Create a comparison visualization showing CuPy and cuTile results side by side.

    Layout:
    - Left: Mask image
    - Middle: Grid of optical kernels
    - Right: Stacked aerial images (CuPy top, cuTile bottom)
    - Bottom: Intensity profile with CuPy fill and cuTile line overlay

    Args:
        mask: 2D binary mask array.
        kernels: Complex kernel tensor (num_kernels, H, W).
        aerial_cupy: 2D aerial image from CuPy FFT.
        aerial_cutile: 2D aerial image from cuTile FFT.
        num_kernels_to_show: Number of kernels to display.
        figsize: Figure size. Auto-calculated if None.
        suptitle: Super title for the figure.
        cutline_y: Y position for cutline visualization.
        threshold: Print threshold for cutline.
        cutline_xlim: Optional (xmin, xmax) to limit intensity profile x-range.
        debug_frames: If True, draw red frames around each subplot for debugging.

    Returns:
        The figure object.
    """
    has_cutline = cutline_y is not None

    if figsize is None:
        figsize = (13, 7) if has_cutline else (13, 5.5)

    fig = plt.figure(figsize=figsize)

    # Use manual subplot positioning for tighter control
    # Grid spec: 3 columns, 2 or 3 rows
    if has_cutline:
        gs = fig.add_gridspec(3, 3, width_ratios=[1, 2.2, 0.8],
                              height_ratios=[1, 1, 0.55],
                              left=0.03, right=0.99, top=0.89, bottom=0.08,
                              hspace=0.12, wspace=0.05)
    else:
        gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 1],
                              height_ratios=[1, 1],
                              left=0.03, right=0.99, top=0.92, bottom=0.08,
                              hspace=0.12, wspace=0.05)

    def add_debug_frame(ax):
        """Add a thin red frame around an axes for debugging."""
        if debug_frames:
            # Use a Rectangle patch that won't be affected by axis("off")
            from matplotlib.patches import Rectangle
            # Get axes position in figure coordinates
            bbox = ax.get_position()
            rect = plt.Rectangle((bbox.x0, bbox.y0), bbox.width, bbox.height,
                                  transform=fig.transFigure,
                                  fill=False, edgecolor='red', linewidth=2,
                                  clip_on=False)
            fig.add_artist(rect)

    # Mask (left column, spans rows 0-1)
    ax_mask = fig.add_subplot(gs[0:2, 0])
    display_mask(mask, ax=ax_mask, title="Input Mask")
    add_debug_frame(ax_mask)

    # Kernels (middle column, spans rows 0-1)
    ax_kernels = fig.add_subplot(gs[0:2, 1])
    if isinstance(kernels, torch.Tensor):
        kernels_np = kernels.cpu().numpy()
    else:
        kernels_np = kernels

    # Create composite kernel image
    n_show = min(num_kernels_to_show, kernels_np.shape[0])
    kernel_grid_cols = 6
    kernel_grid_rows = (n_show + kernel_grid_cols - 1) // kernel_grid_cols
    kh, kw = kernels_np.shape[1], kernels_np.shape[2]
    padding = 2
    composite_h = kernel_grid_rows * (kh + padding) - padding
    composite_w = kernel_grid_cols * (kw + padding) - padding
    composite = np.zeros((composite_h, composite_w))

    for i in range(n_show):
        row = i // kernel_grid_cols
        col = i % kernel_grid_cols
        y = row * (kh + padding)
        x = col * (kw + padding)
        mag = np.abs(kernels_np[i])
        mag = mag / mag.max()
        composite[y:y+kh, x:x+kw] = mag

    ax_kernels.imshow(composite, cmap="viridis", interpolation="nearest")
    ax_kernels.set_title(f"Optical Kernels (showing {n_show} of {kernels_np.shape[0]})",
                         fontsize=12, fontweight="bold")
    ax_kernels.axis("off")
    add_debug_frame(ax_kernels)

    # Determine common color scale for both aerial images
    vmin = min(aerial_cupy.min(), aerial_cutile.min())
    vmax = max(aerial_cupy.max(), aerial_cutile.max())

    # CuPy aerial image (right column, row 0)
    ax_aerial_cupy = fig.add_subplot(gs[0, 2])
    display_aerial(aerial_cupy, ax=ax_aerial_cupy, title="Aerial Image (CuPy)",
                   cutline_y=cutline_y, cutline_color="cyan",
                   cutline_xlim=cutline_xlim,
                   vmin=vmin, vmax=vmax)
    add_debug_frame(ax_aerial_cupy)

    # cuTile aerial image (right column, row 1)
    ax_aerial_cutile = fig.add_subplot(gs[1, 2])
    display_aerial(aerial_cutile, ax=ax_aerial_cutile, title="Aerial Image (cuTile)",
                   cutline_y=cutline_y, cutline_color="#76b900",
                   cutline_xlim=cutline_xlim,
                   vmin=vmin, vmax=vmax)
    add_debug_frame(ax_aerial_cutile)

    # Cutline comparison (bottom row, if enabled)
    if has_cutline:
        ax_cutline = fig.add_subplot(gs[2, :])
        display_cutline(aerial_cupy, y_position=cutline_y, ax=ax_cutline,
                       title="Intensity Profile",
                       color="cyan",
                       threshold=threshold,
                       overlay_image=aerial_cutile,
                       overlay_color="#76b900",
                       overlay_label="cuTile",
                       primary_label="CuPy")
        # Apply x-axis limits if specified
        if cutline_xlim is not None:
            ax_cutline.set_xlim(cutline_xlim)
        add_debug_frame(ax_cutline)

    fig.suptitle(suptitle, fontsize=14, fontweight="bold")

    return fig


# =============================================================================
# Main - Demo with OpenILT data
# =============================================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Display lithography data")
    parser.add_argument("--save", type=str, default=None,
                        help="Save figure to file instead of displaying")
    args = parser.parse_args()

    # Paths to OpenILT data (hardcoded only in __main__)
    script_dir = Path(__file__).parent
    data_dir = script_dir / "openilt_data"

    mask_path = data_dir / "tmp" / "CurvILT_target1.png"
    kernel_path = data_dir / "kernel" / "kernels" / "focus.pt"

    # Load data
    print(f"Loading mask from: {mask_path}")
    mask = load_mask_image(mask_path)
    print(f"  Mask shape: {mask.shape}, range: [{mask.min():.2f}, {mask.max():.2f}]")

    print(f"Loading kernels from: {kernel_path}")
    kernels = load_kernels(kernel_path)
    print(f"  Kernels shape: {kernels.shape}, dtype: {kernels.dtype}")

    # Display (no aerial image - just mask and kernels)
    fig = display_lithography_result(
        mask=mask,
        kernels=kernels,
        aerial=None,  # No aerial image computed
        num_kernels_to_show=6,
        suptitle="Computational Lithography: Mask & Optical Kernels",
    )

    plt.tight_layout()

    if args.save:
        plt.savefig(args.save, dpi=150, bbox_inches="tight")
        print(f"Saved figure to: {args.save}")
    else:
        plt.show()
