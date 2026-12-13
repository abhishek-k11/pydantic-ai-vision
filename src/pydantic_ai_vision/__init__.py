"""Computer-vision tools for Pydantic AI agents: detect, count and analyse crowds in images."""

from ._types import BoundingBox, CountResult, CrowdReport, Detection, DetectionResult, Zone
from .capability import Vision
from .detectors import Detector, YOLODetector

__all__ = [
    'BoundingBox',
    'CountResult',
    'CrowdReport',
    'Detection',
    'DetectionResult',
    'Detector',
    'Vision',
    'YOLODetector',
    'Zone',
]

__version__ = '0.1.0'
