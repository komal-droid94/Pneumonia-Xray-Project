"""Run this first on a GPU laptop:   python check_gpu.py
Tells you whether PyTorch can see your NVIDIA GPU and, if not, how to fix it."""
import sys

try:
    import torch
except ImportError:
    sys.exit("PyTorch is not installed. See README 'GPU setup' step 3.")

print(f"PyTorch {torch.__version__}")
print(f"Built with CUDA: {torch.version.cuda}")
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print(f"GPU found: {p.name}  ({p.total_memory / 1e9:.1f} GB memory)")
    x = torch.randn(2048, 2048, device="cuda")
    (x @ x).sum().item()
    print("GPU test calculation OK — you're ready to train.")
    if p.total_memory < 3.5e9:
        print("Small GPU memory: use  --batch-size 16  if you get 'CUDA out of memory'.")
else:
    print("\nNO GPU visible to PyTorch.")
    if torch.version.cuda is None:
        print("You have the CPU-only build of PyTorch. Fix (inside the .venv):")
        print("  pip uninstall -y torch torchvision")
        print("  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124")
    else:
        print("PyTorch has CUDA support but can't find the GPU:")
        print("  - Make sure the laptop has an NVIDIA GPU (AMD/Intel GPUs are not supported).")
        print("  - Update the NVIDIA driver (GeForce Experience or nvidia.com/drivers), then reboot.")
        print("  - Run  nvidia-smi  in a terminal; it should list your GPU.")
        print("  - Keep the laptop plugged in.")
