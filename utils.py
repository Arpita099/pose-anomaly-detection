"""
Shared utility functions for the Pose Anomaly Detection Pipeline.
"""

import os
import numpy as np
import torch
from pathlib import Path


def normalize_poses(poses, video_width, video_height):
    """
    Normalize pose coordinates from pixels to [0, 1].

    Args:
        poses: np.ndarray of shape (num_frames, num_keypoints, 3)
        video_width: original video width in pixels
        video_height: original video height in pixels

    Returns:
        Normalized poses (x and y in [0,1], visibility unchanged)
    """
    norm = poses.copy()
    norm[:, :, 0] /= video_width    # x
    norm[:, :, 1] /= video_height   # y
    # visibility (index 2) stays as-is
    return norm


def denormalize_poses(poses, video_width, video_height):
    """
    Convert normalized [0,1] coordinates back to pixel space.

    Args:
        poses: np.ndarray of shape (..., num_keypoints, 3)
        video_width: original video width
        video_height: original video height

    Returns:
        Poses in pixel coordinates
    """
    px = poses.copy()
    px[..., 0] *= video_width
    px[..., 1] *= video_height
    return px


def set_seed(seed=42):
    """Set random seed for reproducibility."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_dirs(*dirs):
    """Create directories if they don't exist."""
    for d in dirs:
        os.makedirs(d, exist_ok=True)


def find_videos(directory, extensions=None):
    """
    Find all video files in a directory.

    Args:
        directory: path to search
        extensions: list of file extensions (default: common video formats)

    Returns:
        List of video file paths
    """
    if extensions is None:
        extensions = [".mp4", ".avi", ".mov", ".mkv", ".wmv", ".flv"]

    videos = []
    for ext in extensions:
        videos.extend(Path(directory).glob(f"*{ext}"))
        videos.extend(Path(directory).glob(f"*{ext.upper()}"))
    return sorted(videos)


def find_poses(directory):
    """Find all .npy pose files in a directory."""
    return sorted(Path(directory).glob("*.npy"))
