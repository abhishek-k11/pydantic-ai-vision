"""Tests run a real Pydantic AI agent with a scripted model and a fake detector,
so they are fast and need no model weights or API keys."""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from PIL import Image
from pydantic_ai import Agent
from pydantic_ai.capabilities import LocalWorkspace
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

from pydantic_ai_vision import BoundingBox, Detection, Vision, YOLODetector


@dataclass
class Retried:
    """A tool call the model was asked to retry, with the message it got."""

    message: str


class FakeDetector:
    """Returns the same detections for every image."""

    def __init__(self, detections: list[Detection]) -> None:
        self.detections = detections
        self.calls = 0

    def detect(self, image: Image.Image) -> list[Detection]:
        self.calls += 1
        return list(self.detections)


def box(x1: float, y1: float, x2: float, y2: float) -> BoundingBox:
    return BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2)


# A 300x300 image: three people in the top-left zone, one in the bottom-right, one car.
SCENE = [
    Detection(label='person', confidence=0.91, box=box(10, 10, 40, 80)),
    Detection(label='person', confidence=0.88, box=box(50, 20, 80, 90)),
    Detection(label='person', confidence=0.80, box=box(20, 15, 45, 85)),
    Detection(label='person', confidence=0.75, box=box(250, 240, 280, 295)),
    Detection(label='car', confidence=0.66, box=box(120, 120, 200, 180)),
    Detection(label='person', confidence=0.10, box=box(150, 150, 160, 170)),  # below threshold
]


def scripted_model(*calls: tuple[str, dict[str, Any]]) -> tuple[FunctionModel, list[Any]]:
    """A model that makes the given tool calls in order, then replies 'done'.

    Returns the model and a list that collects each tool's return value (or retry message).
    """
    results: list[Any] = []
    pending = list(calls)

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        last = messages[-1]
        if isinstance(last, ModelRequest):
            for part in last.parts:
                if isinstance(part, ToolReturnPart):
                    retried = getattr(part, 'outcome', None) == 'retried'
                    results.append(Retried(str(part.content)) if retried else part.content)
        if pending:
            name, args = pending.pop(0)
            return ModelResponse(parts=[ToolCallPart(tool_name=name, args=args)])
        return ModelResponse(parts=[TextPart('done')])

    return FunctionModel(respond), results


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    Image.new('RGB', (300, 300), 'gray').save(tmp_path / 'street.jpg')
    (tmp_path / 'notes.txt').write_text('not an image')
    return tmp_path


def make_agent(model: FunctionModel, workspace: Path, **vision_kwargs: Any) -> tuple[Agent, FakeDetector]:
    detector = FakeDetector(SCENE)
    agent = Agent(model, capabilities=[LocalWorkspace(workspace), Vision(detector=detector, **vision_kwargs)])
    return agent, detector


def test_tools_are_registered(workspace: Path) -> None:
    seen: list[str] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.extend(t.name for t in info.function_tools)
        return ModelResponse(parts=[TextPart('ok')])

    agent, _ = make_agent(FunctionModel(respond), workspace)
    agent.run_sync('hi')
    assert {'detect_objects', 'count_objects', 'crowd_density', 'annotate_image'} <= set(seen)


def test_annotation_tool_can_be_disabled(workspace: Path) -> None:
    seen: list[str] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.extend(t.name for t in info.function_tools)
        return ModelResponse(parts=[TextPart('ok')])

    agent, _ = make_agent(FunctionModel(respond), workspace, allow_annotations=False)
    agent.run_sync('hi')
    assert 'annotate_image' not in seen


def test_detect_objects(workspace: Path) -> None:
    model, results = scripted_model(('detect_objects', {'image': 'street.jpg'}))
    agent, detector = make_agent(model, workspace)
    assert agent.run_sync('what is in street.jpg?').output == 'done'

    result = results[0]
    assert result.width == 300 and result.height == 300
    assert result.counts == {'person': 4, 'car': 1}  # the 0.10 person is filtered out
    assert detector.calls == 1


def test_detect_objects_filters_labels_and_confidence(workspace: Path) -> None:
    model, results = scripted_model(
        ('detect_objects', {'image': 'street.jpg', 'labels': ['CAR']}),
        ('detect_objects', {'image': 'street.jpg', 'min_confidence': 0.85}),
    )
    agent, _ = make_agent(model, workspace)
    agent.run_sync('go')
    assert results[0].counts == {'car': 1}
    assert results[1].counts == {'person': 2}


def test_count_objects(workspace: Path) -> None:
    model, results = scripted_model(('count_objects', {'image': 'street.jpg', 'label': 'person'}))
    agent, _ = make_agent(model, workspace)
    agent.run_sync('how many people?')
    assert results[0].count == 4
    assert results[0].average_confidence == pytest.approx((0.91 + 0.88 + 0.80 + 0.75) / 4, abs=1e-3)


def test_crowd_density_flags_crowded_zone(workspace: Path) -> None:
    model, results = scripted_model(('crowd_density', {'image': 'street.jpg', 'max_people_per_zone': 2}))
    agent, _ = make_agent(model, workspace)
    agent.run_sync('is it crowded?')

    report = results[0]
    assert report.total_people == 4
    assert (report.rows, report.cols) == (3, 3)
    assert [(z.row, z.col, z.people) for z in report.crowded_zones] == [(0, 0, 3)]
    assert report.densest_zone.people == 3
    assert sum(z.people for z in report.zones) == 4


def test_crowd_density_rejects_bad_grid(workspace: Path) -> None:
    model, results = scripted_model(('crowd_density', {'image': 'street.jpg', 'rows': 50}))
    agent, _ = make_agent(model, workspace)
    agent.run_sync('go')
    assert isinstance(results[0], Retried)
    assert 'between 1 and 10' in results[0].message


def test_annotate_image_writes_png(workspace: Path) -> None:
    model, results = scripted_model(('annotate_image', {'image': 'street.jpg', 'output_path': 'annotated.png'}))
    agent, _ = make_agent(model, workspace)
    agent.run_sync('draw boxes')

    assert 'Saved 5 annotated detections' in results[0]
    saved = Image.open(io.BytesIO((workspace / 'annotated.png').read_bytes()))
    assert saved.format == 'PNG' and saved.size == (300, 300)


def test_missing_image_asks_model_to_retry(workspace: Path) -> None:
    model, results = scripted_model(
        ('count_objects', {'image': 'missing.jpg'}),
        ('count_objects', {'image': 'street.jpg'}),
    )
    agent, _ = make_agent(model, workspace)
    agent.run_sync('go')
    assert isinstance(results[0], Retried)
    assert 'No image found' in results[0].message
    assert results[1].count == 4


def test_non_image_file_asks_model_to_retry(workspace: Path) -> None:
    model, results = scripted_model(('count_objects', {'image': 'notes.txt'}))
    agent, _ = make_agent(model, workspace)
    agent.run_sync('go')
    assert isinstance(results[0], Retried)
    assert 'not an image' in results[0].message


def test_requires_a_workspace() -> None:
    model, _ = scripted_model(('count_objects', {'image': 'street.jpg'}))
    agent = Agent(model, capabilities=[Vision(detector=FakeDetector(SCENE))])
    with pytest.raises(UserError, match='workspace'):
        agent.run_sync('go')


def test_from_spec_builds_yolo_detector() -> None:
    vision = Vision.from_spec(model='yolo11s.pt', max_people_per_zone=5)
    assert isinstance(vision.detector, YOLODetector)
    assert vision.detector.model_name == 'yolo11s.pt'
    assert vision.max_people_per_zone == 5


def test_default_detector_is_yolo_and_lazy() -> None:
    vision = Vision()
    detector = vision._detector
    assert isinstance(detector, YOLODetector)
    assert detector._model is None  # nothing loaded until the first detection


def test_agent_spec_builds_vision(tmp_path: Path) -> None:
    spec = {
        'model': 'test',
        'capabilities': [
            {'LocalWorkspace': {'working_dir': str(tmp_path)}},
            {'Vision': {'model': 'yolo11s.pt', 'max_people_per_zone': 8}},
        ],
    }
    agent = Agent.from_spec(spec, custom_capability_types=[Vision])
    vision = next(c for c in agent.root_capability.capabilities if isinstance(c, Vision))
    assert isinstance(vision.detector, YOLODetector)
    assert vision.detector.model_name == 'yolo11s.pt'
    assert vision.max_people_per_zone == 8
