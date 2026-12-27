import math

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from doclayout_yolo import YOLOv10
from doclayout_yolo.engine.results import Results

from src.schemas import BBox, FigureArtifact, LayoutRegion, PageData

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "doclayout_yolo_docstructbench_imgsz1024.pt"


@lru_cache(maxsize=1)
def load_model() -> YOLOv10:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model weights not found: {MODEL_PATH}"
        )
    model = YOLOv10(MODEL_PATH)
    return model


def detect_layout(
    model: YOLOv10,
    page: PageData,
    confidence: float = 0.25
) -> Results:
    image_path = Path(page.image_path)
    if not image_path.is_file():
        raise FileNotFoundError(f"Page image not found: {image_path}")

    results = model.predict(
        source=str(image_path),
        conf=confidence,
        imgsz=1024,
        device="cpu",
        verbose=False,
    )
    return results[0]


def convert_to_layout_regions(
    result: Results,
    page_number: int
) -> list[LayoutRegion]:
    regions: list[LayoutRegion] = []
    if not result.boxes or len(result.boxes) == 0:
        return []

    for i, box in enumerate(result.boxes, start=1):
        class_id = int(box.cls.item())
        confidence = box.conf.item()
        coordinates = box.xyxy[0].tolist()
        label = result.names[class_id]
        x1, y1, x2, y2 = coordinates
        bbox = BBox(
            x1=x1,
            y1=y1,
            x2=x2,
            y2=y2
        )
        region_id = f"p{page_number}_r{i}"
        region = LayoutRegion(
            region_id=region_id,
            page_number=page_number,
            label=label,
            bbox=bbox,
            confidence=confidence
        )
        regions.append(region)
    return regions


def extract_figures(
    image: np.ndarray,
    regions: list[LayoutRegion],
    output_dir: Path,
    image_name: str,
) -> list[FigureArtifact]:
    """Crop detected figures, save them as PNG files, and return their metadata."""
    if image is None or image.size == 0:
        raise ValueError("Input image is empty or None.")

    figures: list[FigureArtifact] = []
    figure_regions = [region for region in regions if region.label == "figure"]

    if not figure_regions:
        return []

    output_dir.mkdir(parents=True, exist_ok=True)
    height, width = image.shape[:2]
    for region in figure_regions:
        bbox = region.bbox
        if bbox.x2 <= bbox.x1 or bbox.y2 <= bbox.y1:
            raise ValueError(f"Invalid crop: {region.region_id}")
        # Round outward because NumPy excludes the right and bottom endpoints.
        x1 = max(0, math.floor(bbox.x1))
        y1 = max(0, math.floor(bbox.y1))
        x2 = min(width, math.ceil(bbox.x2))
        y2 = min(height, math.ceil(bbox.y2))
        if x2 <= x1 or y2 <= y1:
            raise ValueError(f"Invalid crop: {region.region_id}")

        cropped_image = image[y1:y2, x1:x2]
        crop_path = output_dir / f"{image_name}_{region.region_id}.png"
        if not cv2.imwrite(str(crop_path), cropped_image):
            raise OSError(f"Failed to save figure: {crop_path}")

        figure = FigureArtifact(
            figure_id=f"fig_{region.region_id}",
            page_number=region.page_number,
            label=region.label,
            bbox=region.bbox,
            confidence=region.confidence,
            crop_path=str(crop_path),
            caption=None,
            metadata={
                "source_region_id": region.region_id,
                "width": cropped_image.shape[1],
                "height": cropped_image.shape[0],
                "model": "DocLayout-YOLO",
            },
        )
        figures.append(figure)

    return figures


def match_figure_captions(
    figures: list[FigureArtifact],
    regions: list[LayoutRegion],
    page_height: int,
) -> None:
    """Match figures with nearby caption regions."""

    captions = [
        r for r in regions
        if r.label == "figure_caption"
    ]

    used_captions = set()

    for figure in figures:
        # A previous match may no longer exist on this pass.
        figure.metadata.pop("caption_region_id", None)
        best_caption = None
        best_distance = float("inf")

        for caption in captions:

            if caption.region_id in used_captions:
                continue

            if caption.page_number != figure.page_number:
                continue

            f = figure.bbox
            c = caption.bbox

            # Vertical distance below or above the figure
            if c.y1 >= f.y2:
                gap = c.y1 - f.y2
            elif c.y2 <= f.y1:
                gap = f.y1 - c.y2
            else:
                continue

            # Reject distant captions
            if gap > page_height * 0.05:
                continue

            # Calculate horizontal overlap
            overlap = max(0, min(f.x2, c.x2) - max(f.x1, c.x1))

            min_width = min(f.x2 - f.x1, c.x2 - c.x1)

            if min_width <= 0 or overlap / min_width < 0.5:
                continue

            # Keep the closest valid caption
            if gap < best_distance:
                best_distance = gap
                best_caption = caption

        if best_caption is not None:
            figure.metadata["caption_region_id"] = best_caption.region_id
            used_captions.add(best_caption.region_id)
