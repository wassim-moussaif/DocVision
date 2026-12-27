from pathlib import Path

import cv2
import numpy as np
import pytest

from src.layout_figures import extract_figures, match_figure_captions
from src.schemas import BBox, FigureArtifact, LayoutRegion


def region(key, coords, label="figure"):
    x1, y1, x2, y2 = coords
    return LayoutRegion(
        region_id=key, page_number=2, label=label, confidence=0.9,
        bbox=BBox(x1=x1, y1=y1, x2=x2, y2=y2),
    )


def test_crops_preserve_pixels_and_metadata(tmp_path):
    image = np.arange(6 * 8 * 3, dtype=np.uint8).reshape(6, 8, 3)
    first = region("a", (1.7, 2.2, 4.1, 4.8))
    caption = region("b", (0, 0, 2, 1), "figure_caption")
    last = region("c", (6, 3, 10, 8))
    output = tmp_path / "figures"
    figures = extract_figures(image, [first, caption, last], output, "report")
    assert len(figures) == len(list(output.glob("*.png"))) == 2
    expected = [image[2:5, 1:5], image[3:6, 6:8]]
    for artifact, source, pixels in zip(figures, [first, last], expected):
        assert isinstance(artifact, FigureArtifact)
        assert artifact.figure_id == f"fig_{source.region_id}"
        assert artifact.page_number == source.page_number
        assert artifact.confidence == source.confidence
        assert artifact.bbox == source.bbox
        assert artifact.metadata["source_region_id"] == source.region_id
        assert artifact.metadata["height"] == pixels.shape[0]
        assert artifact.metadata["width"] == pixels.shape[1]
        assert Path(artifact.crop_path) == output / f"report_{source.region_id}.png"
        np.testing.assert_array_equal(cv2.imread(artifact.crop_path), pixels)


def test_no_figures(tmp_path):
    image = np.zeros((6, 8, 3), dtype=np.uint8)
    table = region("a", (0, 0, 2, 2), "table")
    assert extract_figures(image, [table], tmp_path, "report") == []
    assert extract_figures(image, [], tmp_path, "report") == []
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("image", [None, np.array([])])
def test_empty_image(image, tmp_path):
    with pytest.raises(ValueError, match="Input image"):
        extract_figures(image, [], tmp_path, "report")


@pytest.mark.parametrize("coords", [(1.5, 1, 1.5, 3), (10, 1, 12, 3)])
def test_invalid_crop(coords, tmp_path):
    image = np.zeros((6, 8, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="Invalid crop"):
        extract_figures(image, [region("a", coords)], tmp_path, "report")


def test_write_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(cv2, "imwrite", lambda path, crop: False)
    image = np.zeros((6, 8, 3), dtype=np.uint8)
    with pytest.raises(OSError, match="Failed to save figure"):
        extract_figures(image, [region("a", (0, 0, 2, 2))], tmp_path, "report")


def test_rematching_clears_stale_caption(tmp_path):
    image = np.zeros((100, 50, 3), dtype=np.uint8)
    figures = extract_figures(image, [region("a", (0, 0, 10, 5))], tmp_path, "page")
    caption = region("c", (0, 7, 10, 9), "figure_caption")
    match_figure_captions(figures, [caption], 100)
    assert figures[0].metadata["caption_region_id"] == "c"

    match_figure_captions(figures, [], 100)
    assert "caption_region_id" not in figures[0].metadata
    assert figures[0].metadata["source_region_id"] == "a"


def test_side_by_side_captions(tmp_path):
    image = np.zeros((100, 50, 3), dtype=np.uint8)
    regions = [
        region("left", (0, 0, 10, 5)),
        region("right", (20, 0, 30, 5)),
        region("right_caption", (20, 7, 30, 9), "figure_caption"),
        region("left_caption", (0, 7, 10, 9), "figure_caption"),
    ]
    figures = extract_figures(image, regions, tmp_path, "page")
    match_figure_captions(figures, regions, 100)
    assert [f.metadata["caption_region_id"] for f in figures] == [
        "left_caption", "right_caption"
    ]
