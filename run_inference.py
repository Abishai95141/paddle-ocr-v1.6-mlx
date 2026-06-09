import argparse
import time
import os
from mlx_vlm import load, generate
from mlx_vlm.utils import load_image, load_config
from mlx_vlm.prompt_utils import apply_chat_template

def main():
    parser = argparse.ArgumentParser(description="Run inference using MLX PaddleOCR-VL-1.6")
    parser.add_argument(
        "--image", 
        type=str, 
        required=True, 
        help="Path to the input image file (local path)"
    )
    parser.add_argument(
        "--task", 
        type=str, 
        default="ocr", 
        choices=["ocr", "table", "formula", "chart", "custom"],
        help="The document parsing task to perform"
    )
    parser.add_argument(
        "--custom-prompt", 
        type=str, 
        default=None, 
        help="Custom prompt to send to the model (used if task is 'custom')"
    )
    parser.add_argument(
        "--model", 
        type=str, 
        default="./PaddleOCR-VL-1.6-mlx", 
        help="Path to the MLX-converted model folder"
    )
    parser.add_argument(
        "--max-tokens", 
        type=int, 
        default=2048, 
        help="Maximum tokens to generate"
    )
    parser.add_argument(
        "--temperature", 
        type=float, 
        default=0.0, 
        help="Sampling temperature (0.0 is recommended for deterministic parsing)"
    )
    
    args = parser.parse_args()
    
    # Map friendly task names to official PaddleOCR-VL prompts
    task_prompts = {
        "ocr": "OCR:",
        "table": "Table Recognition:",
        "formula": "Formula Recognition:",
        "chart": "Chart Recognition:"
    }
    
    if args.task == "custom":
        if not args.custom_prompt:
            print("Error: --custom-prompt must be specified when using --task custom")
            return
        prompt = args.custom_prompt
    else:
        prompt = task_prompts[args.task]
        
    if not os.path.exists(args.image):
        print(f"Error: Image file '{args.image}' not found.")
        return
        
    if not os.path.exists(args.model):
        print(f"Error: Model directory '{args.model}' not found. Please run convert_paddleocr.py first.")
        return

    print(f"Loading MLX model from '{args.model}'...")
    load_start = time.time()
    model, processor = load(args.model)
    load_duration = time.time() - load_start
    print(f"Model loaded successfully in {load_duration:.2f} seconds.")

    print(f"Loading image from '{args.image}'...")
    # mlx-vlm expects image to be loaded via load_image
    image = load_image(args.image)

    # Load configuration to get proper chat template parameters
    config = load_config(args.model)
    
    # Apply the chat template
    formatted_prompt = apply_chat_template(
        processor,
        config,
        prompt,
        num_images=1
    )

    print(f"Running task '{args.task.upper()}' with formatted prompt...")
    gen_start = time.time()
    
    # Generate response
    output = generate(
        model,
        processor,
        prompt=formatted_prompt,
        image=image,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        verbose=False # Set to True if token-by-token streaming is desired
    )
    
    gen_duration = time.time() - gen_start
    
    print("\n================== PARSED OUTPUT ==================")
    if hasattr(output, 'text'):
        print(output.text)
    else:
        print(output)
    print("===================================================")
    print(f"Inference finished in {gen_duration:.2f} seconds.")

if __name__ == "__main__":
    main()
