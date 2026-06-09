import os
import sys
import subprocess
from huggingface_hub import snapshot_download

def main():
    raw_dir = "./PaddleOCR-VL-1.6-raw"
    mlx_dir = "./PaddleOCR-VL-1.6-mlx"
    
    # Check if raw weights exist; if not, download them
    if not os.path.exists(raw_dir) or not os.listdir(raw_dir):
        print(f"Downloading raw PaddleOCR-VL-1.6 model files to '{raw_dir}'...")
        try:
            snapshot_download(
                repo_id="PaddlePaddle/PaddleOCR-VL-1.6",
                local_dir=raw_dir,
                local_dir_use_symlinks=False
            )
            print("Download completed successfully!")
        except Exception as e:
            print(f"Error downloading model: {e}", file=sys.stderr)
            sys.exit(1)
            
    print("Starting conversion to MLX format...")
    
    # Run conversion tool from mlx-vlm
    cmd = [
        sys.executable, "-m", "mlx_vlm.convert",
        "--hf-path", raw_dir,
        "--mlx-path", mlx_dir
    ]
    
    print(f"Executing: {' '.join(cmd)}")
    
    try:
        subprocess.run(cmd, check=True)
        print("\nConversion completed successfully!")
        print(f"MLX model saved at: {os.path.abspath(mlx_dir)}")
    except subprocess.CalledProcessError as e:
        print(f"Conversion failed with exit code: {e.returncode}", file=sys.stderr)
        sys.exit(e.returncode)

if __name__ == "__main__":
    main()
