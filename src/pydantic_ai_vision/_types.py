"""Result types returned by the vision tools.

These are plain Pydantic models, so the agent's model receives them as
structured JSON and your own code can use them with full type hints.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class BoundingBox(BaseModel):
    """A box in pixel coordinates, top-left (x1, y1) to bottom-right (x2, y2)."""

    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)

    @property
    def area(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)


class Detection(BaseModel):
    """One detected object."""

    label: str = Field(description='Class name, for example "person" or "car".')
    confidence: float = Field(ge=0, le=1, description='Detector confidence between 0 and 1.')
    box: BoundingBox


class DetectionResult(BaseModel):
    """All objects found in an image."""

    image: str = Field(description='The image that was analysed.')
    width: int
    height: int
    counts: dict[str, int] = Field(description='Number of detections per label.')
    detections: list[Detection]


class CountResult(BaseModel):
    """How many objects of one label are in an image."""

    image: str
    label: str
    count: int
    average_confidence: float | None = None


class Zone(BaseModel):
    """One cell of the grid an image is split into for crowd analysis."""

    row: int
    col: int
    people: int
    crowded: bool


class CrowdReport(BaseModel):
    """People per zone, and which zones are over the limit."""

    image: str
    total_people: int
    rows: int
    cols: int
    max_people_per_zone: int
    zones: list[Zone]
    crowded_zones: list[Zone] = Field(description='Zones with more people than `max_people_per_zone`.')
    densest_zone: Zone | None = None
