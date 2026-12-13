"""Object detectors the `Vision` capability can use.

Any object with a `detect(image) -> list[Detection]` method works, so you can
plug in your own model (a hosted API, ONNX, a different YOLO version) without
changing the capability.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from ._types import BoundingBox, Detection

if TYPE_CHECKING:
    from PIL import Image


@runtime_checkable
class Detector(Protocol):
    """Anything that can find objects in an image."""

    def detect(self, image: Image.Image) -> list[Detection]:
        """Return every object found in `image`."""
        ...


class YOLODetector:
    """Detector backed by an [Ultralytics YOLO](https://docs.ultralytics.com) model.

    Needs the `yolo` extra: `pip install "pydantic-ai-vision[yolo]"`.

    The model is loaded lazily on the first detection, so creating the
    capability is cheap and importing this package never pulls in PyTorch.

    Args:
        model: Weights name or path. `yolo11n.pt` is small and fast; Ultralytics
            downloads it automatically the first time.
        device: Optional device such as `"cpu"`, `"cuda:0"` or `"mps"`.
        image_size: Inference size in pixels.
    """

    def __init__(self, model: str = 'yolo11n.pt', *, device: str | None = None, image_size: int = 640) -> None:
        self.model_name = model
        self.device = device
        self.image_size = image_size
        self._model: Any = None

    def _load(self) -> Any:
        if self._model is None:
            try:
                from ultralytics import YOLO
            except ImportError as e:  # pragma: no cover - depends on optional extra
                raise ImportError(
                    'YOLODetector needs Ultralytics. Install it with: pip install "pydantic-ai-vision[yolo]"'
                ) from e
            self._model = YOLO(self.model_name)
        return self._model

    def detect(self, image: Image.Image) -> list[Detection]:  # pragma: no cover - needs model weights
        model = self._load()
        kwargs: dict[str, Any] = {'imgsz': self.image_size, 'verbose': False}
        if self.device:
            kwargs['device'] = self.device
        results = model.predict(image, **kwargs)
        detections: list[Detection] = []
        for result in results:
            names = result.names
            for xyxy, conf, cls in zip(
                result.boxes.xyxy.tolist(), result.boxes.conf.tolist(), result.boxes.cls.tolist(), strict=True
            ):
                x1, y1, x2, y2 = xyxy
                detections.append(
                    Detection(
                        label=str(names[int(cls)]),
                        confidence=float(conf),
                        box=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2),
                    )
                )
        return detections

    def __repr__(self) -> str:
        return f'YOLODetector(model={self.model_name!r})'
