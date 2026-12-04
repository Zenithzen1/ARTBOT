"""Data structures shared by image processing and G-code generation."""

from dataclasses import dataclass, field
from typing import List

import numpy as np


@dataclass
class VectorPath:
    """One pen-down stroke: (N, 2) points in source pixels or machine mm.

    metadata carries per-stroke facts such as "strength" (ranking weight) and,
    for photo strokes, "polarity" (which detector channel found it).
    """

    points: np.ndarray
    layer: str
    source: str = "image"
    priority: int = 0
    closed: bool = False
    metadata: dict = field(default_factory=dict)

    def copy(self, points=None):
        return VectorPath(
            self.points.copy() if points is None else points,
            self.layer,
            self.source,
            self.priority,
            self.closed,
            dict(self.metadata),
        )


@dataclass
class PipelineResult:
    """Machine-mm paths in drawing order plus the diagnostics of one conversion."""

    paths: List[VectorPath]
    diagnostics: dict = field(default_factory=dict)

    @property
    def mode(self):
        return self.diagnostics.get("mode")
