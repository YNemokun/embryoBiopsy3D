"""Visualization helpers for embryo demos."""

from .scene import (
    EmbryoScene,
    ErrorMode,
    build_demo_embryo,
    build_demo_scene,
    build_embryo_scene,
    scene_leaf_rows,
    scene_progenitor_rows,
    scene_summary_rows,
    serialize_scene,
)

__all__ = [
    "EmbryoScene",
    "ErrorMode",
    "build_demo_embryo",
    "build_demo_scene",
    "build_embryo_scene",
    "scene_leaf_rows",
    "scene_progenitor_rows",
    "scene_summary_rows",
    "serialize_scene",
]

try:
    from .plotly_views import build_clade_colors

    __all__ += ["build_clade_colors"]
except ImportError:
    pass
