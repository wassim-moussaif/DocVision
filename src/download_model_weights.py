from pathlib import Path

from huggingface_hub import hf_hub_download

project_root = Path(__file__).resolve().parent.parent

model_path = hf_hub_download(
    repo_id="juliozhao/DocLayout-YOLO-DocStructBench",
    filename="doclayout_yolo_docstructbench_imgsz1024.pt",
    local_dir=project_root / "models"
)

print(model_path)