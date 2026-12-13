"""Ask an agent about the people in an image.

Usage:
    pip install "pydantic-ai-vision[yolo]"
    export OPENAI_API_KEY=...        # or use any other model Pydantic AI supports
    python examples/crowd_monitor.py path/to/folder image.jpg
"""

from __future__ import annotations

import sys

from pydantic_ai import Agent
from pydantic_ai.capabilities import LocalWorkspace

from pydantic_ai_vision import Vision


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    folder, image = sys.argv[1], sys.argv[2]

    agent = Agent(
        'openai:gpt-5-mini',
        instructions='You monitor public spaces for safety. Be brief and concrete.',
        capabilities=[LocalWorkspace(folder), Vision(max_people_per_zone=6)],
    )
    result = agent.run_sync(
        f'How many people are in {image}? Is any area overcrowded? '
        f'Save an annotated copy as annotated_{image.rsplit(".", 1)[0]}.png.'
    )
    print(result.output)


if __name__ == '__main__':
    main()
