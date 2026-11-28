"""장면 시각화."""
import numpy as np
from matplotlib.patches import Rectangle
from .config import R
from .geometry import inflate


def plot_scene(ax, scene, paths=None, labels=None, colors=None, show_nominal=True, title=None):
    ax.add_patch(Rectangle((0, 0), 1, 1, fill=False, edgecolor='black'))
    ax.add_patch(Rectangle((R, R), 1 - 2 * R, 1 - 2 * R, fill=False, edgecolor='gray', linestyle='--'))
    x1, y1, x2, y2 = scene.obstacle_after
    ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, color='gray'))
    x1, y1, x2, y2 = inflate(scene.obstacle_after)
    ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor='black', linestyle='--'))
    ax.plot(*scene.hand_xy, marker='o', color='blue', linestyle='none')
    ax.plot(*scene.goal_xy, marker='*', color='green', linestyle='none')
    if show_nominal:
        path = np.asarray(scene.nominal_path)
        ax.plot(path[:, 0], path[:, 1], color='gray', linestyle='--')
    for i, path in enumerate(paths if paths is not None else []):
        path = np.asarray(path, dtype=np.float64)
        ax.plot(path[:, 0], path[:, 1], marker='.', label=labels[i] if labels is not None else None, color=colors[i] if colors is not None else None)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect('equal')
    if title is not None:
        ax.set_title(title)
    if labels is not None and len(labels):
        ax.legend()
