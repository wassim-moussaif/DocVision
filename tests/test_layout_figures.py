import json
from pathlib import Path

import cv2

from src.layout_figures import (
    load_model,
    detect_layout,
    convert_to_layout_regions,
    extract_figures,
    match_figure_captions,
)
from src.schemas import LayoutRegion
from tests.helpers import (
    render_test_page,
    PDF_DIR,
    ANNOTATED_DIR,
    JSON_DIR,
    FIGURES_DIR,
)


if __name__ == "__main__":

    # Render the first report page as input for the layout detector.
    pdf_path = PDF_DIR / "report_fr_01.pdf"

    page = render_test_page(pdf_path)

    # Run YOLO and convert its detections to the shared LayoutRegion schema.
    model = load_model()

    result = detect_layout(model, page)

    regions = convert_to_layout_regions(result, page.page_number)

    # Expect one region per detection, including zero for an empty page.
    detection_count = (
        len(result.boxes) if result.boxes is not None else 0
    )

    assert len(regions) == detection_count, (
        "Mismatch between detections and regions"
    )

    # Check page ownership and require positive-area boxes inside the rendered image.
    for region in regions:
        assert region.page_number == page.page_number, (
            "Incorrect page number")

        bbox = region.bbox

        assert 0 <= bbox.x1 < bbox.x2 <= page.width, \
            f"Invalid X coordinates: {region.region_id}"

        assert 0 <= bbox.y1 < bbox.y2 <= page.height, \
            f"Invalid Y coordinates: {region.region_id}"

    # Region IDs must be unique within this page.
    region_ids = [region.region_id for region in regions]

    assert len(region_ids) == len(set(region_ids)), (
        "Duplicate region IDs detected"
    )
    print("All validation checks passed!")
    print("Total regions:", len(regions))

    # Draw detections on a copy so the original page stays available for cropping.
    annotated_image = result.plot(
        boxes=True,
        labels=True,
        conf=True,
        line_width=2
    )

    ANNOTATED_DIR.mkdir(parents=True, exist_ok=True)

    image_name = Path(page.image_path).stem

    output_path = ANNOTATED_DIR / f"{image_name}_layout.png"

    success = cv2.imwrite(
        str(output_path),
        annotated_image
    )
    if not success:
        raise IOError(f"Failed to save annotated image to {output_path}")

    # Crop only figures from the original page, without the overlay.
    figures = extract_figures(
        image=result.orig_img,
        regions=regions,
        output_dir=FIGURES_DIR,
        image_name=image_name,
    )

    assert len(figures) == sum(region.label == "figure" for region in regions)
    match_figure_captions(figures, regions, page.height)
    matches = [
        figure.metadata["caption_region_id"]
        for figure in figures
        if "caption_region_id" in figure.metadata
    ]
    caption_ids = {r.region_id for r in regions if r.label == "figure_caption"}
    assert set(matches) <= caption_ids
    assert len(matches) == len(set(matches))
    print("Total extracted figures:", len(figures))
    print("Matched captions:", matches)

    JSON_DIR.mkdir(parents=True, exist_ok=True)

    # Serialize nested bounding boxes with the page dimensions used for their coordinates.
    regions_data = [
        region.model_dump(mode="json")
        for region in regions
    ]

    layout_data = {
        "page_number": page.page_number,
        "width": page.width,
        "height": page.height,
        "total_regions": len(regions),
        "regions": regions_data,
    }

    json_path = JSON_DIR / f"{image_name}_layout.json"
    with json_path.open("w", encoding="utf-8") as file:
        json.dump(
            layout_data,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("JSON saved:", json_path)
    # Read the saved JSON back and verify that every region survives the round trip.
    with json_path.open("r", encoding="utf-8") as file:
        loaded_data = json.load(file)

    restored_regions = [
        LayoutRegion.model_validate(region)
        for region in loaded_data["regions"]
    ]

    assert restored_regions == regions, (
        "Data changed during JSON serialization"
    )

    print("JSON round-trip validation passed!")
