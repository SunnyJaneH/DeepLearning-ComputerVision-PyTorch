import os
import shutil
import numpy as np
from PIL import Image
from qubee import mxq_compile
from qubee.calibration import make_calib_man
 
# config 
ONNX_PATH       = "/NPU_Projects/Jane/JaneHeng_NPU_Final.onnx"
CALIB_IMG_DIR   = "/NPU_Projects/Jane/calib_images"   
CALIB_SAVE_NAME = "jane_calib_data"                   
OUTPUT_MXQ      = "/NPU_Projects/Jane/JaneHeng_NPU_Final.mxq"
 
 
def preprocess(image_path: str) -> np.ndarray:
    """
    Load image -> resize to 256x256 -> normalize to [0, 1].
    Returns HWC float32 [256, 256, 3] — make_calib_man handles format internally.
    Matches professor example script exactly.
    """
    img = Image.open(image_path).convert("RGB").resize((256, 256), Image.BILINEAR)
    return np.array(img, dtype=np.float32) / 255.0
 
 
def main():
    print("=" * 60)
    print("  StrongSRNet NPU Compilation DATA255 Lab2 JaneHeng")
    print("=" * 60)
 
    # sanity checks
    if not os.path.exists(ONNX_PATH):
        raise FileNotFoundError(f"ONNX not found: {ONNX_PATH}")
    if not os.path.exists(CALIB_IMG_DIR):
        raise FileNotFoundError(f"Calibration image dir not found: {CALIB_IMG_DIR}")
 
    num_imgs = len([
        f for f in os.listdir(CALIB_IMG_DIR)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    ])
    print(f"ONNX  : {ONNX_PATH}")
    print(f"Calib : {num_imgs} images in {CALIB_IMG_DIR}")
 
    # clean up previous calib folder if exists
    if os.path.exists(CALIB_SAVE_NAME):
        shutil.rmtree(CALIB_SAVE_NAME)
 
    # STEP 1: generate calibration package
    print("\n[STEP 1] Generating calibration data ...")
    make_calib_man(
        pre_ftn=preprocess,
        data_dir=CALIB_IMG_DIR,
        save_dir=".",
        save_name=CALIB_SAVE_NAME,
        max_size=num_imgs
    )
    print(f"Calibration data saved to ./{CALIB_SAVE_NAME}")
 
    # STEP 2: compile ONNX -> MXQ
    print("\n[STEP 2] Compiling ONNX to NPU (.mxq) ...")
    try:
        mxq_compile(
            model=ONNX_PATH,
            calib_data_path=CALIB_SAVE_NAME,
            quantization_mode=2,      # INT8 post-training quantization
            is_quant_ch=True,         # per-channel quantization
            percentile=0.999,         # calibration percentile
            topk_ratio=0.01,
            quantization_output=0,
            save_path=OUTPUT_MXQ,
            backend="onnx"
        )
 
        if os.path.exists(OUTPUT_MXQ):
            size_mb = os.path.getsize(OUTPUT_MXQ) / 1024 / 1024
            print("\n" + "*" * 60)
            print(f"  SUCCESS: {OUTPUT_MXQ}")
            print(f"  File size: {size_mb:.1f} MB")
            print("*" * 60)
        else:
            print("[ERROR] Compilation finished but .mxq file not found.")
 
    except Exception as e:
        print(f"\n[ERROR] Compilation failed: {e}")
        raise
 
 
if __name__ == "__main__":
    main()