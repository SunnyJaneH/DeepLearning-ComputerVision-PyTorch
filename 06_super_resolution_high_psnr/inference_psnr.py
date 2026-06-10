import os
import glob
import numpy as np
import time
import statistics
from PIL import Image
from math import log10
import maccel
 

MXQ_PATH   = r"C:\NPU_Projects\Jane\JaneHeng_NPU_Final.mxq"
LR_DIR     = r"C:\NPU_Projects\Jane\LR_val"
HR_DIR     = r"C:\NPU_Projects\Jane\HR_val"
RESULT_DIR = r"C:\NPU_Projects\Jane\results"
os.makedirs(RESULT_DIR, exist_ok=True)
 

def preprocess(path: str) -> np.ndarray:
    """Load LR image -> resize -> normalize -> NCHW float32."""
    img = Image.open(path).convert("RGB").resize((256, 256), Image.BILINEAR)
    arr = np.array(img, dtype=np.float32) / 255.0        # HWC [0,1]
    arr = np.expand_dims(arr.transpose(2, 0, 1), 0)      # HWC -> NCHW (1,3,256,256)
    return arr.astype(np.float32)
 
def load_hr(path: str) -> np.ndarray:
    img = Image.open(path).convert("RGB").resize((256, 256), Image.BILINEAR)
    return np.array(img, dtype=np.float32) / 255.0
 
def calc_psnr(pred: np.ndarray, gt: np.ndarray) -> float:
    mse = np.mean((pred - gt) ** 2)
    return 100.0 if mse < 1e-10 else 10.0 * log10(1.0 / mse)
 
def main():
    print("=" * 60)
    print("  StrongSRNet NPU Inference + PSNR  —  DATA255 Lab2 JaneHeng")
    print("=" * 60)
 
    npu_device = maccel.Accelerator(0)
    npu_model  = maccel.Model(MXQ_PATH)
    npu_model.launch(npu_device)
    print(f"NPU model loaded: {MXQ_PATH}")
 
    dummy = np.zeros((1, 3, 256, 256), dtype=np.float32)
    for _ in range(3):
        npu_model.infer([dummy])
    print("Warmup done\n")
 
    # collect LR/HR image pairs
    lr_files = sorted(
        glob.glob(os.path.join(LR_DIR, "*.png")) +
        glob.glob(os.path.join(LR_DIR, "*.jpg"))
    )
    if not lr_files:
        raise FileNotFoundError(f"No LR images found in {LR_DIR}")
    print(f"Found {len(lr_files)} test images\n")
 
    psnr_list = []
    infer_times = []
 
    for lr_path in lr_files:
        fname = os.path.basename(lr_path)
        hr_path = os.path.join(HR_DIR, fname)
 
        # preprocess
        lr_nchw = preprocess(lr_path)               # (1,3,256,256) float32
 
        # NPU inference
        start = time.perf_counter()
        output = npu_model.infer([lr_nchw])         # list of outputs
        infer_times.append((time.perf_counter() - start) * 1000)
 
        # postprocess: NCHW -> HWC
        out_nchw = output[0]                        # (1,3,256,256)
        pred_hwc = np.clip(
            out_nchw.squeeze(0).transpose(1, 2, 0), # -> HWC
            0.0, 1.0
        )
 
        # save result image
        Image.fromarray((pred_hwc * 255).astype(np.uint8)).save(
            os.path.join(RESULT_DIR, fname)
        )
 
        # compute PSNR
        if os.path.exists(hr_path):
            gt_hwc = load_hr(hr_path)
            psnr = calc_psnr(pred_hwc, gt_hwc)
            psnr_list.append(psnr)
            print(f"  {fname:<35s}  PSNR = {psnr:.2f} dB")
        else:
            print(f"  {fname:<35s}  (no HR ground truth)")
 
    # cleanup
    npu_model.dispose()
 
    # summary
    print("\n" + "=" * 60)
    if psnr_list:
        avg  = sum(psnr_list) / len(psnr_list)
        diff = avg - 22.08
        sign = "+" if diff >= 0 else ""
        print(f"  Images evaluated : {len(psnr_list)}")
        print(f"  Average PSNR     : {avg:.2f} dB")
        print(f"  Baseline (FP32)  : 22.08 dB  (100-epoch PyTorch)")
        print(f"  NPU INT8 delta   : {sign}{diff:.2f} dB")
    if infer_times:
        avg_ms = statistics.mean(infer_times)
        print(f"  NPU latency      : {avg_ms:.2f} ms/image  ({1000/avg_ms:.1f} img/sec)")
    print(f"  Results saved   -> {RESULT_DIR}")
    print("[Done]")
 
 
if __name__ == "__main__":
    main()