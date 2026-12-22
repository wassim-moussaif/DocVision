cat << 'EOF' > README.md
# DocVision — MVP 1

Modular Computer Vision document extraction engine (FR & EN).
Categories: `invoice`, `receipt`, `form`, `report` / `article`, plus `unknown`.

## Pipeline
1. Ingestion & Preprocessing (PyMuPDF + OpenCV)
2. Hybrid Text Extraction (Tier 1: PyMuPDF, Tier 2: PaddleOCR)
3. Classification & Splitting (Option 3)
4. Layout, Figures & Tables (DocLayout-YOLO + table model on crops)
5. Field Extraction & Validation (LayoutLMv3 / regex + Pydantic)
6. Results UI & Export (Streamlit -> JSON / CSV / cropped images)

## Team Workflow
- Keep `main` working.
- Work in feature branches (`track-a/...`, `track-b/...`, `shared/...`).
- Pull `main` before starting new work and merge via Pull Request.
- Do not commit raw PDFs, datasets, or model weights.

## Setup
*(To be completed in Task 3 after verifying library compatibility.)*
EOF