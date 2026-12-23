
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
Use Python 3.10, 3.11, or 3.12. Python 3.13+ is not recommended for this
starter stack because it may not have compatible Paddle or PyTorch wheels.

On Windows:

```powershell
py -3.12 -m venv D:\DocVision-venv
D:\DocVision-venv\Scripts\python.exe -m pip install --upgrade pip
D:\DocVision-venv\Scripts\python.exe -m pip install -r requirements.txt
```

The project does not need to be on the D: drive. The virtual environment in
the example is on D: to avoid low disk space on C:. Keep at least 10-15 GB
free during installation because PyTorch and Paddle are large packages.
