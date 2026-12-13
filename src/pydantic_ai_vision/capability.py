"""The `Vision` capability: computer-vision tools for Pydantic AI agents."""

from __future__ import annotations

import asyncio
import hashlib
import io
from collections import Counter
from dataclasses import dataclass
from functools import cached_property
from typing import Any

from PIL import Image, ImageDraw, ImageFont, UnidentifiedImageError
from pydantic_ai import ModelRetry, RunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.exceptions import UserError
from pydantic_ai.toolsets import AgentToolset, FunctionToolset

from ._types import CountResult, CrowdReport, Detection, DetectionResult, Zone
from .detectors import Detector, YOLODetector

INSTRUCTIONS = """\
You can look at images with these vision tools. Pass image paths relative to the workspace.
- `detect_objects`: list every object with its label, confidence and bounding box.
- `count_objects`: count one kind of object, such as "person" or "car".
- `crowd_density`: split the image into a grid, count people per zone and flag crowded zones.
- `annotate_image`: save a copy of the image with boxes drawn around detected objects.
Base your answers on the tool results; do not guess what an image contains.\
"""


@dataclass
class Vision(AbstractCapability[Any]):
    """Give an agent tools to detect, count and analyse objects in images.

    Images are read through the run's workspace (for example
    `LocalWorkspace('.')`), so the capability works the same locally and in a sandbox.

    Args:
        detector: The object detector to use. Defaults to `YOLODetector()`
            (needs the `yolo` extra). Any object with a
            `detect(image) -> list[Detection]` method works.
        min_confidence: Detections below this confidence are ignored.
        grid: `(rows, cols)` used by `crowd_density` when the model doesn't pass its own.
        max_people_per_zone: Zones with more people than this are reported as crowded.
        allow_annotations: Whether to offer the `annotate_image` tool, which writes files.
    """

    detector: Detector | None = None
    min_confidence: float = 0.25
    grid: tuple[int, int] = (3, 3)
    max_people_per_zone: int = 10
    allow_annotations: bool = True
    id: str | None = 'vision'

    @classmethod
    def from_spec(cls, *args: Any, model: str | None = None, **kwargs: Any) -> Vision:
        """Build from an agent spec. `model: yolo11s.pt` selects the YOLO weights."""
        if model is not None:
            kwargs['detector'] = YOLODetector(model)
        return cls(*args, **kwargs)

    @cached_property
    def _detector(self) -> Detector:
        return self.detector if self.detector is not None else YOLODetector()

    def get_instructions(self) -> str:
        return INSTRUCTIONS

    def get_toolset(self) -> AgentToolset[Any] | None:
        toolset: FunctionToolset[Any] = FunctionToolset()
        toolset.add_function(self.detect_objects, takes_ctx=True)
        toolset.add_function(self.count_objects, takes_ctx=True)
        toolset.add_function(self.crowd_density, takes_ctx=True)
        if self.allow_annotations:
            toolset.add_function(self.annotate_image, takes_ctx=True)
        return toolset

    # ------------------------------------------------------------------ tools

    async def detect_objects(
        self,
        ctx: RunContext[Any],
        image: str,
        labels: list[str] | None = None,
        min_confidence: float | None = None,
    ) -> DetectionResult:
        """Find objects in an image.

        Args:
            image: Path to the image in the workspace.
            labels: Only return these labels, for example ["person", "car"]. Omit for all.
            min_confidence: Ignore detections below this confidence (0 to 1).
        """
        img = await self._read_image(ctx, image)
        detections = await self._detect(img, labels=labels, min_confidence=min_confidence)
        return DetectionResult(
            image=image,
            width=img.width,
            height=img.height,
            counts=dict(Counter(d.label for d in detections)),
            detections=detections,
        )

    async def count_objects(self, ctx: RunContext[Any], image: str, label: str = 'person') -> CountResult:
        """Count how many objects of one kind are in an image.

        Args:
            image: Path to the image in the workspace.
            label: What to count, for example "person", "car" or "dog".
        """
        img = await self._read_image(ctx, image)
        found = await self._detect(img, labels=[label])
        average = round(sum(d.confidence for d in found) / len(found), 3) if found else None
        return CountResult(image=image, label=label, count=len(found), average_confidence=average)

    async def crowd_density(
        self,
        ctx: RunContext[Any],
        image: str,
        rows: int | None = None,
        cols: int | None = None,
        max_people_per_zone: int | None = None,
    ) -> CrowdReport:
        """Count people in each zone of a grid laid over the image and flag crowded zones.

        Args:
            image: Path to the image in the workspace.
            rows: Number of grid rows (1-10). Defaults to the capability setting.
            cols: Number of grid columns (1-10). Defaults to the capability setting.
            max_people_per_zone: A zone with more people than this is crowded.
        """
        rows = rows or self.grid[0]
        cols = cols or self.grid[1]
        if not (1 <= rows <= 10 and 1 <= cols <= 10):
            raise ModelRetry('`rows` and `cols` must each be between 1 and 10.')
        limit = max_people_per_zone if max_people_per_zone is not None else self.max_people_per_zone

        img = await self._read_image(ctx, image)
        people = await self._detect(img, labels=['person'])

        grid = [[0] * cols for _ in range(rows)]
        cell_w, cell_h = img.width / cols, img.height / rows
        for person in people:
            cx, cy = person.box.center
            col = min(max(int(cx // cell_w), 0), cols - 1)
            row = min(max(int(cy // cell_h), 0), rows - 1)
            grid[row][col] += 1

        zones = [
            Zone(row=r, col=c, people=grid[r][c], crowded=grid[r][c] > limit) for r in range(rows) for c in range(cols)
        ]
        densest = max(zones, key=lambda z: z.people) if people else None
        return CrowdReport(
            image=image,
            total_people=len(people),
            rows=rows,
            cols=cols,
            max_people_per_zone=limit,
            zones=zones,
            crowded_zones=[z for z in zones if z.crowded],
            densest_zone=densest,
        )

    async def annotate_image(
        self,
        ctx: RunContext[Any],
        image: str,
        output_path: str,
        labels: list[str] | None = None,
    ) -> str:
        """Draw boxes around detected objects and save the result as a PNG in the workspace.

        Args:
            image: Path to the image in the workspace.
            output_path: Where to save the annotated PNG, for example "out/annotated.png".
            labels: Only draw these labels. Omit to draw everything.
        """
        img = await self._read_image(ctx, image)
        detections = await self._detect(img, labels=labels)
        canvas = img.copy()
        draw = ImageDraw.Draw(canvas)
        # Scale lines and text with the image so labels stay readable on large photos.
        line = max(2, round(min(img.size) / 250))
        font = ImageFont.load_default(size=max(12, round(min(img.size) / 45)))
        for d in detections:
            color = _color_for(d.label)
            b = d.box
            draw.rectangle((b.x1, b.y1, b.x2, b.y2), outline=color, width=line)
            text = f'{d.label} {d.confidence:.2f}'
            left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
            tw, th = right - left, bottom - top
            ty = b.y1 - th - 2 * line if b.y1 - th - 2 * line >= 0 else b.y1
            draw.rectangle((b.x1, ty, b.x1 + tw + 2 * line, ty + th + 2 * line), fill=color)
            draw.text((b.x1 + line, ty + line - top), text, fill=(0, 0, 0), font=font)
        buffer = io.BytesIO()
        canvas.save(buffer, format='PNG')
        await ctx.workspace.write_bytes(output_path, buffer.getvalue())
        return f'Saved {len(detections)} annotated detections to {output_path}'

    # --------------------------------------------------------------- helpers

    async def _read_image(self, ctx: RunContext[Any], path: str) -> Image.Image:
        if not ctx.workspace.attached:
            raise UserError("`Vision` reads images from the workspace. Attach one, such as `LocalWorkspace('.')`.")
        try:
            data = await ctx.workspace.read_bytes(path)
        except FileNotFoundError:
            raise ModelRetry(f'No image found at {path!r}. Check the path and try again.') from None
        try:
            img = Image.open(io.BytesIO(data))
            img.load()
        except (UnidentifiedImageError, OSError):
            raise ModelRetry(f'{path!r} is not an image this tool can read.') from None
        return img.convert('RGB')

    async def _detect(
        self,
        img: Image.Image,
        *,
        labels: list[str] | None = None,
        min_confidence: float | None = None,
    ) -> list[Detection]:
        threshold = self.min_confidence if min_confidence is None else min_confidence
        wanted = {label.lower() for label in labels} if labels else None
        # Detection is CPU/GPU-bound, so keep it off the event loop.
        found = await asyncio.to_thread(self._detector.detect, img)
        return [d for d in found if d.confidence >= threshold and (wanted is None or d.label.lower() in wanted)]


def _color_for(label: str) -> tuple[int, int, int]:
    """A stable, bright color per label."""
    digest = hashlib.md5(label.encode()).digest()
    return (80 + digest[0] % 176, 80 + digest[1] % 176, 80 + digest[2] % 176)
