# PaddleOCR-VL-1.6 MLX

Accelerated local document parsing on Apple Silicon Macs using [PaddlePaddle/PaddleOCR-VL-1.6](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.6) and the [mlx-vlm](https://github.com/Blaizzy/mlx-vlm) framework.

---

## Minimal Setup

### 1. Clone the Repository
```bash
git clone https://github.com/Abishai95141/paddle-ocr-v1.6-mlx.git
cd paddle-ocr-v1.6-mlx
```

### 2. Set Up Virtual Environment & Install Dependencies
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

---

## Quick Start Flow

### Step 1: Download & Convert to MLX Format
To download and convert the model weights to MLX format (preserving the full 0.9B parameter performance in `bfloat16`), run:
```bash
python convert_paddleocr.py
```
*This downloads the raw weights locally and outputs the MLX model package into `./PaddleOCR-VL-1.6-mlx`.*

### Step 2: Run Inference / OCR
To run OCR on any document or image:
```bash
python run_inference.py --image <path_to_image> --task ocr
```

#### Supported Task Prompts:
* `--task ocr`: General OCR (`OCR:`)
* `--task table`: Parse structured tables (`Table Recognition:`)
* `--task formula`: Extract mathematical formulas (`Formula Recognition:`)
* `--task chart`: Interpret charts/plots (`Chart Recognition:`)
* `--task custom --custom-prompt "Your prompt"`: Send custom prompt instructions
