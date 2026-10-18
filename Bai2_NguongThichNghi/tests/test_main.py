"""AI-assisted regression checks for the demo's image-size boundary."""

import numpy as np
import pytest

from main import run_demo


@pytest.mark.parametrize("shape", [(1, 1), (1, 7), (9, 1)])
def test_demo_handles_single_row_or_column(monkeypatch, capsys, shape):
    # Isolate image loading; all integral/statistics/demo code runs unchanged.
    image = np.full(shape, 123, dtype=np.uint8)
    monkeypatch.setattr("main.cv2.imread", lambda *args: image)
    run_demo("thin.png", radius=1)
    assert "Demo completed successfully!" in capsys.readouterr().out
