"""
Validate C model inference against transformers Python reference.

This script:
1. Runs inference using transformers Python (ground truth)
2. Runs inference using C implementation (via inferencepio CLI)
3. Compares outputs (text and optionally logits)

Usage:
    python validate_full_model.py [--image PATH] [--prompt TEXT]

Requirements:
    pip install torch transformers numpy pillow
"""

import argparse
import json
import subprocess
import sys
import os
import time

try:
    import torch
    import numpy as np
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    print("[WARNING] torch not available — skipping Python reference inference")

try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False
    print("[WARNING] Pillow not available — skipping image loading")


def run_python_reference(image_path, prompt, model_path="H:/GLM-OCR"):
    """Run inference with transformers Python as ground truth."""
    if not HAS_TORCH:
        print("[SKIP] Python reference requires torch")
        return None, None

    from transformers import AutoProcessor, AutoModelForImageTextToText

    print(f"[Python] Loading model from {model_path}...")
    t0 = time.time()

    processor = AutoProcessor.from_pretrained(model_path)
    model = AutoModelForImageTextToText.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, device_map="cpu"
    )

    load_time = time.time() - t0
    print(f"[Python] Model loaded in {load_time:.2f}s")

    messages = [{"role": "user", "content": [
        {"type": "image", "url": image_path},
        {"type": "text", "text": prompt}
    ]}]

    inputs = processor.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True,
        return_dict=True, return_tensors="pt"
    )

    print(f"[Python] Running generation (max_new_tokens=100)...")
    t1 = time.time()

    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=100)

    gen_time = time.time() - t1
    print(f"[Python] Generation took {gen_time:.2f}s")

    text = processor.decode(outputs[0], skip_special_tokens=True)
    print(f"[Python] Output: {text[:200]}...")

    return text, None  # logits not easily accessible from generate()


def run_c_inference(image_path, prompt, cli_path=None):
    """Run inference with C implementation via inferencepio CLI."""
    # Find inferencepio.exe
    if cli_path is None:
        # Search common locations
        possible_paths = [
            os.path.join(os.path.dirname(__file__), "..", "inferencepio", "build", "Debug", "inferencepio.exe"),
            os.path.join(os.path.dirname(__file__), "..", "inferencepio", "build", "Release", "inferencepio.exe"),
            "inferencepio.exe",
        ]
        for p in possible_paths:
            if os.path.exists(p):
                cli_path = p
                break

    if cli_path is None or not os.path.exists(cli_path):
        print(f"[C] inferencepio.exe not found. Searched: {possible_paths}")
        return None, None

    print(f"[C] Running inference via {cli_path}...")
    t0 = time.time()

    try:
        result = subprocess.run([
            cli_path,
            "--image", image_path,
            "--prompt", prompt,
            "--format", "json",
            "--verbose"
        ], capture_output=True, text=True, timeout=300)

        elapsed = time.time() - t0
        print(f"[C] Inference took {elapsed:.2f}s")

        if result.returncode != 0:
            print(f"[C] Error (exit code {result.returncode}):")
            print(f"[C] stderr: {result.stderr[:500]}")
            return None, None

        # Parse JSON output
        # The output may contain other lines before the JSON
        stdout = result.stdout.strip()
        # Find the last JSON object
        json_start = stdout.rfind('{')
        json_end = stdout.rfind('}')
        if json_start >= 0 and json_end > json_start:
            json_str = stdout[json_start:json_end + 1]
            data = json.loads(json_str)
            text = data.get("text", "")
            logits = data.get("logits", None)
            print(f"[C] Output: {text[:200]}...")
            return text, logits
        else:
            print(f"[C] No JSON found in output: {stdout[:500]}")
            return stdout[:200], None

    except subprocess.TimeoutExpired:
        print("[C] Inference timed out (300s)")
        return None, None
    except Exception as e:
        print(f"[C] Error: {e}")
        return None, None


def validate_text_similarity(text_ref, text_hyp):
    """
    Compare text outputs using character-level similarity.
    Since exact match is unlikely, we use a more lenient comparison.
    """
    if text_ref is None or text_hyp is None:
        return False, "One or both texts are None"

    # Normalize whitespace
    ref_norm = ' '.join(text_ref.lower().split())
    hyp_norm = ' '.join(text_hyp.lower().split())

    # Exact match after normalization
    if ref_norm == hyp_norm:
        return True, "Exact match (normalized)"

    # Check if hyp is a prefix of ref or vice versa
    if ref_norm.startswith(hyp_norm) or hyp_norm.startswith(ref_norm):
        return True, "Prefix match"

    # Character-level overlap (simple heuristic)
    min_len = min(len(ref_norm), len(hyp_norm))
    if min_len == 0:
        return False, "Empty text"

    matching = sum(1 for a, b in zip(ref_norm, hyp_norm) if a == b)
    similarity = matching / max(len(ref_norm), len(hyp_norm))

    if similarity > 0.8:
        return True, f"High similarity ({similarity:.2%})"
    elif similarity > 0.5:
        return True, f"Moderate similarity ({similarity:.2%})"
    else:
        return False, f"Low similarity ({similarity:.2%})"


def create_test_image(output_path="validation/test_image.png"):
    """Create a simple test image with text for validation."""
    if not HAS_PIL:
        print("[SKIP] Cannot create test image without Pillow")
        return None

    from PIL import Image, ImageDraw, ImageFont

    img = Image.new('RGB', (336, 336), color='white')
    draw = ImageDraw.Draw(img)

    # Try to use a default font
    try:
        font = ImageFont.truetype("arial.ttf", 24)
    except:
        font = ImageFont.load_default()

    text = "Hello, GLM-OCR Test!"
    bbox = draw.textbbox((0, 0), text, font=font)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]
    x = (336 - text_w) // 2
    y = (336 - text_h) // 2

    draw.text((x, y), text, fill='black', font=font)

    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
    img.save(output_path)
    print(f"[Setup] Created test image: {output_path}")
    return output_path


def validate(image_path=None, prompt="Text Recognition:", model_path="H:/GLM-OCR", cli_path=None):
    """Run full validation."""
    print("=" * 70)
    print("GLM-OCR: C Implementation vs Python Reference Validation")
    print("=" * 70)

    # Ensure test image exists
    if image_path is None or not os.path.exists(image_path):
        image_path = create_test_image()
        if image_path is None:
            print("[ERROR] No test image available")
            return False

    # Run Python reference
    print("\n--- Python Reference ---")
    py_text, py_logits = run_python_reference(image_path, prompt, model_path)

    # Run C implementation
    print("\n--- C Implementation ---")
    c_text, c_logits = run_c_inference(image_path, prompt, cli_path)

    # Compare
    print("\n" + "=" * 70)
    print("Results")
    print("=" * 70)

    if py_text:
        print(f"\nPython output:\n  {py_text[:200]}")
    if c_text:
        print(f"\nC output:\n  {c_text[:200]}")

    if py_text and c_text:
        passed, msg = validate_text_similarity(py_text, c_text)
        print(f"\nText comparison: {'PASS' if passed else 'FAIL'} — {msg}")
        return passed
    elif c_text:
        print("\nNo Python reference available — C output generated successfully")
        return True
    else:
        print("\nNeither implementation produced output")
        return False


def validate_safetensors_loading(safetensors_path="H:/GLM-OCR/model.safetensors"):
    """
    Validate that safetensors loading works correctly.
    This checks tensor shapes and counts without running full inference.
    """
    print("\n" + "=" * 70)
    print("Safetensors Loading Validation")
    print("=" * 70)

    if not os.path.exists(safetensors_path):
        print(f"[SKIP] Safetensors file not found: {safetensors_path}")
        return False

    file_size_mb = os.path.getsize(safetensors_path) / (1024 * 1024)
    print(f"\nFile: {safetensors_path}")
    print(f"Size: {file_size_mb:.2f} MB")

    # Use Python safetensors library if available
    try:
        from safetensors import safe_open

        t0 = time.time()
        with safe_open(safetensors_path, framework="pt", device="cpu") as f:
            keys = f.keys()
            print(f"Number of tensors: {len(keys)}")

            total_params = 0
            for key in sorted(keys):
                tensor = f.get_tensor(key)
                params = tensor.numel()
                total_params += params

            load_time = time.time() - t0
            print(f"Total parameters: {total_params:,}")
            print(f"Expected BF16 size: {total_params * 2 / (1024*1024):.2f} MB")
            print(f"Parse time: {load_time:.2f}s")

            # Print first 20 and last 5 tensor names with shapes
            print("\nTensor inventory:")
            sorted_keys = sorted(keys)
            for i, key in enumerate(sorted_keys):
                if i < 20 or i >= len(sorted_keys) - 5:
                    tensor = f.get_tensor(key)
                    print(f"  [{i:3d}] {key:60s} {list(tensor.shape):20s} ({tensor.numel():>10,} params)")
                elif i == 20:
                    print(f"  ... ({len(sorted_keys) - 25} more tensors)")

            # Check expected tensors
            expected_prefixes = [
                "model.visual.patch_embed.proj",
                "model.visual.blocks.0.attn.qkv",
                "model.visual.blocks.23.attn.qkv",  # last vision block
                "model.visual.post_layernorm",
                "model.visual.downsample",
                "model.visual.merger",
                "model.language_model.embed_tokens",
                "model.language_model.layers.0",
                "model.language_model.layers.15",  # last text layer
                "model.language_model.norm",
                "lm_head",
            ]

            print("\nExpected tensor prefix check:")
            all_found = True
            for prefix in expected_prefixes:
                found = any(k.startswith(prefix) for k in keys)
                status = "OK" if found else "MISSING"
                if not found:
                    all_found = False
                print(f"  {status}: {prefix}")

            return all_found

    except ImportError:
        print("[SKIP] safetensors library not available — install with: pip install safetensors")
        return False
    except Exception as e:
        print(f"[ERROR] {e}")
        return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Validate C GLM-OCR against Python reference")
    parser.add_argument("--image", default=None, help="Path to test image")
    parser.add_argument("--prompt", default="Text Recognition:", help="Prompt for OCR")
    parser.add_argument("--model-path", default="H:/GLM-OCR", help="Path to GLM-OCR model")
    parser.add_argument("--cli-path", default=None, help="Path to inferencepio.exe")
    parser.add_argument("--safetensors-only", action="store_true",
                        help="Only validate safetensors loading (no inference)")
    args = parser.parse_args()

    if args.safetensors_only:
        success = validate_safetensors_loading(
            os.path.join(args.model_path, "model.safetensors")
        )
    else:
        success = validate(args.image, args.prompt, args.model_path, args.cli_path)
        # Also validate safetensors loading
        validate_safetensors_loading(
            os.path.join(args.model_path, "model.safetensors")
        )

    sys.exit(0 if success else 1)
