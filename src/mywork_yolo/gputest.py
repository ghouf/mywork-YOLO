import torch
import ultralytics
import cv2
import sys


def main():

    print("=" * 50)
    print("TarkiZ - Environment Verification")
    print("=" * 50)

    print("Python:", sys.version.split()[0])
    print("PyTorch:", torch.__version__)
    print("Ultralytics:", ultralytics.__version__)
    print("OpenCV:", cv2.__version__)
    print("CUDA available:", torch.cuda.is_available())
    print("CUDA version:", torch.version.cuda)

    if not torch.cuda.is_available():
        print("ERROR: CUDA is unavailable.")
        return

    print("GPU:", torch.cuda.get_device_name(0))

    free, total = torch.cuda.mem_get_info()

    print(f"Total VRAM: {total / 1024**3:.2f} GB")
    print(f"Free VRAM: {free / 1024**3:.2f} GB")

    # Test GPU computation
    x = torch.rand(1000, 1000, device="cuda")
    y = x @ x

    torch.cuda.synchronize()

    print("GPU computation successful!")
    print("=" * 50)


if __name__ == "__main__":
    main()