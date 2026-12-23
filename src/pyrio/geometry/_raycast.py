"""The game's collision test: a segment cast against triangles.

The live ball and the fielders' wall actions both ask what a straight line
hits first (``checkCollision``), so the cast lives here, under both.
"""

from __future__ import annotations

import math
from functools import cache
from typing import TYPE_CHECKING, TypeAlias

from ._mesh import MeshTriangle, mesh_triangles

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from .._codes import Stadium

Vec: TypeAlias = tuple[float, float, float]
RayHit: TypeAlias = tuple[float, Vec, Vec, int]
"""A ray-cast hit: (fraction along the ray, point, unit normal, collision tag)."""


def sub(a: Sequence[float], b: Sequence[float]) -> Vec:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def dot(a: Sequence[float], b: Sequence[float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a: Sequence[float], b: Sequence[float]) -> Vec:
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def to_mesh(p: Sequence[float], lift: float = 0.0) -> Vec:
    """Field space to mesh space (Y down), optionally lowered by the ball's radius."""
    return (p[0], -(p[1] - lift), p[2])


class TriangleSet:
    """Triangles in mesh space on a coarse XZ grid, with the game's segment test.

    ``checkTriangleCollisions`` is one-sided: a triangle only stops a segment
    coming at its front, the side ``(v1 - v0) x (v2 - v0)`` points to.
    """

    CELL = 10.0

    def __init__(self, triangles: Iterable[MeshTriangle]) -> None:
        self.triangles: list[tuple[Vec, Vec, Vec, Vec, int]] = []
        self.grid: dict[tuple[int, int], list[int]] = {}
        for v0, v1, v2, tag in triangles:
            n = cross(sub(v1, v0), sub(v2, v0))
            if dot(n, n) < 1e-18:
                continue
            index = len(self.triangles)
            self.triangles.append((v0, v1, v2, n, tag))
            x0, x1 = min(v0[0], v1[0], v2[0]), max(v0[0], v1[0], v2[0])
            z0, z1 = min(v0[2], v1[2], v2[2]), max(v0[2], v1[2], v2[2])
            for ix in range(math.floor(x0 / self.CELL), math.floor(x1 / self.CELL) + 1):
                for iz in range(math.floor(z0 / self.CELL), math.floor(z1 / self.CELL) + 1):
                    self.grid.setdefault((ix, iz), []).append(index)

    def ray_cast(self, src: Vec, dst: Vec, best: float = 1.0) -> RayHit | None:
        """The nearest front-facing hit along ``src -> dst`` (mesh space), or None."""
        d = sub(dst, src)
        x0, x1 = min(src[0], dst[0]), max(src[0], dst[0])
        z0, z1 = min(src[2], dst[2]), max(src[2], dst[2])
        seen: set[int] = set()
        found: RayHit | None = None
        for ix in range(math.floor(x0 / self.CELL), math.floor(x1 / self.CELL) + 1):
            for iz in range(math.floor(z0 / self.CELL), math.floor(z1 / self.CELL) + 1):
                for index in self.grid.get((ix, iz), ()):
                    if index in seen:
                        continue
                    seen.add(index)
                    v0, v1, v2, n, tag = self.triangles[index]
                    denominator = dot(n, d)
                    if denominator >= 0.0:
                        continue  # a back face, or parallel
                    t = dot(n, sub(v0, src)) / denominator
                    if t < 0.0 or t >= best:
                        continue
                    p = (src[0] + d[0] * t, src[1] + d[1] * t, src[2] + d[2] * t)
                    # inside: the three edge functions all agree with the normal
                    eps = -1e-7 * dot(n, n)
                    if (
                        dot(cross(sub(v1, v0), sub(p, v0)), n) < eps
                        or dot(cross(sub(v2, v1), sub(p, v1)), n) < eps
                        or dot(cross(sub(v0, v2), sub(p, v2)), n) < eps
                    ):
                        continue
                    best = t
                    length = math.sqrt(dot(n, n))
                    found = (t, p, (n[0] / length, n[1] / length, n[2] / length), tag)
        return found


@cache
def park_triangles(stadium: Stadium) -> TriangleSet:
    """The stadium's own collision mesh, indexed once and shared (read-only)."""
    return TriangleSet(mesh_triangles(stadium))
