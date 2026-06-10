import os
import glob
import numpy as np
import time
import statistics
from PIL import Image
from math import log10
import maccel

# ─── Config ───────────────────────────────────────────────────
MXQ_PATH   = r"C:\NPU_Projects\Jane\JaneHeng_Lab3_E.mxq"
RESULT_DIR = r"C:\NPU_Projects\Jane\results_lab3_E"
LR_DIR     = r"C:\NPU_Projects\Jane\LR_val"
HR_DIR     = r"C:\NPU_Projects\Jane\HR_val"

os.makedirs(RESULT_DIR, exist_ok=True)


def preprocess(path: str) -> np.ndarray:
    img = Image.open(path).convert("RGB").resize((256, 256), Image.BILINEAR)
    arr = np.array(img, dtype=np.float32) / 255.0
    arr = np.expand_dims(arr.transpose(2, 0, 1), 0)   # HWC -> NCHW
    return arr.astype(np.float32)

def load_hr(path: str) -> np.ndarray:
    img = Image.open(path).convert("RGB").resize((256, 256), Image.BILINEAR)
    return np.array(img, dtype=np.float32) / 255.0

def calc_psnr(pred: np.ndarray, gt: np.ndarray) -> float:
    mse = np.mean((pred - gt) ** 2)
    return 100.0 if mse < 1e-10 else 10.0 * log10(1.0 / mse)


def main():
    print("=" * 60)
    print("  SwiftSRNet NPU Inference + PSNR  DATA255 Lab3  JaneHeng")
    print("=" * 60)

    npu_device = maccel.Accelerator(0)
    npu_model  = maccel.Model(MXQ_PATH)
    npu_model.launch(npu_device)
    print(f"NPU model loaded: {MXQ_PATH}")

    dummy = np.zeros((1, 3, 256, 256), dtype=np.float32)
    for _ in range(3):
        npu_model.infer([dummy])
    print("Warmup done\n")

    lr_files = sorted(
        glob.glob(os.path.join(LR_DIR, "*.png")) +
        glob.glob(os.path.join(LR_DIR, "*.jpg"))
    )
    if not lr_files:
        raise FileNotFoundError(f"No LR images found in {LR_DIR}")
    print(f"Found {len(lr_files)} test images\n")

    psnr_list   = []
    infer_times = []

    for lr_path in lr_files:
        fname   = os.path.basename(lr_path)
        hr_path = os.path.join(HR_DIR, fname)

        lr_nchw = preprocess(lr_path)

        start  = time.perf_counter()
        output = npu_model.infer([lr_nchw])
        infer_times.append((time.perf_counter() - start) * 1000)

        out_nchw = output[0]
        pred_hwc = np.clip(out_nchw.squeeze(0).transpose(1, 2, 0), 0.0, 1.0)

        Image.fromarray((pred_hwc * 255).astype(np.uint8)).save(
            os.path.join(RESULT_DIR, fname)
        )

        if os.path.exists(hr_path):
            gt_hwc = load_hr(hr_path)
            psnr   = calc_psnr(pred_hwc, gt_hwc)
            psnr_list.append(psnr)
            print(f"  {fname:<35s}  PSNR = {psnr:.2f} dB")
        else:
            print(f"  {fname:<35s}  (no HR ground truth)")

    npu_model.dispose()

    print("\n" + "=" * 60)
    if psnr_list:
        avg  = sum(psnr_list) / len(psnr_list)
        print(f"  Images evaluated : {len(psnr_list)}")
        print(f"  Mean PSNR        : {avg:.2f} dB")
    if infer_times:
        avg_ms = statistics.mean(infer_times)
        print(f"  Mean latency     : {avg_ms:.2f} ms/image")
        print(f"  Throughput       : {1000/avg_ms:.1f} img/sec")
    print(f"  Results saved   -> {RESULT_DIR}")
    print("[Done]")


if __name__ == "__main__":
    main()
