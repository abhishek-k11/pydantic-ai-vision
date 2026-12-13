<h1 align="center">pydantic-ai-vision 👁️</h1>

<p align="center">
  <b>Give your <a href="https://ai.pydantic.dev">Pydantic AI</a> agents eyes.</b><br/>
  Detect objects, count people and analyse crowd density in images, powered by YOLO.
</p>

<p align="center">
  <a href="https://github.com/abhishek-k11/pydantic-ai-vision/actions/workflows/ci.yml"><img src="https://github.com/abhishek-k11/pydantic-ai-vision/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <img src="https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white" alt="Python 3.11+" />
  <img src="https://img.shields.io/badge/pydantic--ai-capability-E92063" alt="Pydantic AI capability" />
  <img src="https://img.shields.io/badge/license-MIT-green" alt="MIT license" />
</p>

---

`pydantic-ai-vision` is a [capability](https://ai.pydantic.dev/capabilities/overview/) for Pydantic AI. Add it to an agent and the agent can answer questions like these about real images:

> **You:** How many people are at the entrance in `cam/gate.jpg`, and is any area overcrowded?
>
> **Agent:** I count **23 people**. The top-left zone near the gate has 9 people, over your limit of 6, so that area is crowded. I saved a marked-up image to `out/gate.png`.

The agent doesn't guess. It calls real detection tools and answers from their structured results.

## ✨ Features

| Tool | What the agent can do |
|:--|:--|
| `detect_objects` | List every object with its label, confidence and bounding box |
| `count_objects` | Count one kind of object, such as `person`, `car` or `dog` |
| `crowd_density` | Split the image into a grid, count people per zone and flag crowded zones |
| `annotate_image` | Save a copy of the image with labelled boxes drawn on it |

- **Typed results.** Every tool returns a Pydantic model (`DetectionResult`, `CountResult`, `CrowdReport`), so the model gets clean JSON and your code gets type hints.
- **Bring your own detector.** YOLO is the default, but any object with a `detect(image)` method works: ONNX, a hosted API or your own model.
- **Workspace-safe.** Images are read and written through the agent's [workspace](https://ai.pydantic.dev/workspace/), so it works the same locally and in a sandbox.
- **Fast and non-blocking.** Detection runs off the event loop, and the YOLO model loads only on first use.

## 🚀 Quick start

```bash
pip install "pydantic-ai-vision[yolo]"
```

```python
from pydantic_ai import Agent
from pydantic_ai.capabilities import LocalWorkspace
from pydantic_ai_vision import Vision

agent = Agent(
    'openai:gpt-5-mini',  # any model that supports tool calling
    capabilities=[
        LocalWorkspace('images'),  # where the agent may read and write images
        Vision(max_people_per_zone=6),  # YOLO11n by default
    ],
)

result = agent.run_sync('How many people are in gate.jpg? Is any area overcrowded?')
print(result.output)
```

The first run downloads the small `yolo11n.pt` weights automatically.

> **Licensing note:** this package is MIT. The optional `yolo` extra installs [Ultralytics](https://github.com/ultralytics/ultralytics), which is AGPL-3.0; check its terms before using it in closed-source products, or plug in your own detector.

## ⚙️ Configuration

```python
from pydantic_ai_vision import Vision, YOLODetector

Vision(
    detector=YOLODetector('yolo11s.pt', device='cuda:0'),  # bigger model, on GPU
    min_confidence=0.4,  # ignore weak detections
    grid=(4, 4),  # default grid for crowd_density
    max_people_per_zone=8,  # when a zone counts as crowded
    allow_annotations=False,  # don't let the agent write files
)
```

### In an agent spec (YAML)

YAML specs need PyYAML: `pip install "pydantic-ai-slim[spec]"`.

```yaml
model: openai:gpt-5-mini
capabilities:
  - LocalWorkspace: {working_dir: images}
  - Vision: {model: yolo11s.pt, max_people_per_zone: 8}
```

```python
from pydantic_ai import Agent
from pydantic_ai_vision import Vision

agent = Agent.from_file('agent.yaml', custom_capability_types=[Vision])
```

### Your own detector

```python
from PIL import Image
from pydantic_ai_vision import BoundingBox, Detection, Vision


class MyDetector:
    def detect(self, image: Image.Image) -> list[Detection]:
        ...  # call your model here
        return [Detection(label='person', confidence=0.9, box=BoundingBox(x1=10, y1=20, x2=60, y2=180))]


Vision(detector=MyDetector())
```

## 📊 Example result

`crowd_density` returns a `CrowdReport` like this:

```json
{
  "image": "gate.jpg",
  "total_people": 23,
  "rows": 3,
  "cols": 3,
  "max_people_per_zone": 6,
  "crowded_zones": [{"row": 0, "col": 0, "people": 9, "crowded": true}],
  "densest_zone": {"row": 0, "col": 0, "people": 9, "crowded": true}
}
```

## 🧪 Development

A runnable example is in [`examples/crowd_monitor.py`](examples/crowd_monitor.py).

```bash
git clone https://github.com/abhishek-k11/pydantic-ai-vision
cd pydantic-ai-vision
pip install -e . pytest pytest-asyncio ruff
pytest
ruff check . && ruff format --check .
```

The tests run a real Pydantic AI agent with a scripted model and a fake detector, so they need no API keys or model weights.

## 🗺️ Roadmap

- [ ] Video and webcam streams with tracking
- [ ] Polygon zones (doors, queues, platforms)
- [ ] Segmentation and pose tools
- [ ] Publish to PyPI

Ideas and pull requests are welcome. Open an [issue](https://github.com/abhishek-k11/pydantic-ai-vision/issues) to start.

## 📄 License

MIT © [Abhishek Kumar](https://github.com/abhishek-k11)
