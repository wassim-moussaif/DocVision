from pathlib import Path

import pymupdf

from src.schemas import PageData

BASE_DIR = Path(__file__).resolve().parent.parent

PDF_DIR = BASE_DIR / "data" / "test_set" / "synthetic" / "pdfs"

OUTPUT_DIR = BASE_DIR / "data" / "outputs" / "test_pages"

ANNOTATED_DIR = BASE_DIR / "data" / "outputs" / "annotated"

FIGURES_DIR = BASE_DIR / "data" / "outputs" / "figures"

JSON_DIR = BASE_DIR / "data" / "outputs" / "layout_json"


def render_test_page(
    pdf_path: Path,
    page_number: int = 1,
    dpi: int = 150
) -> PageData:
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    if dpi <= 0:
        raise ValueError("DPI must be positive.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with pymupdf.open(pdf_path) as doc:

        if not 1 <= page_number <= doc.page_count:
            raise ValueError(
                f"Page number must be between 1 and {doc.page_count}"
            )

        page = doc.load_page(page_number - 1)

        pix = page.get_pixmap(dpi=dpi, alpha=False)

        image_path = OUTPUT_DIR / f"{pdf_path.stem}_page_{page_number}_{dpi}dpi.png"

        pix.save(str(image_path))

        is_digital = bool(page.get_text("text").strip())
    return PageData(
        page_number=page_number,
        image_path=str(image_path),
        width=pix.width,
        height=pix.height,
        is_digital=is_digital
    )


if __name__ == "__main__":
    pdf_path = PDF_DIR / "report_fr_01.pdf"
    page_data = render_test_page(pdf_path)
    print(page_data.model_dump_json(indent=4))
