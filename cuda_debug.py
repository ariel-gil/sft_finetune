"""
CUDA Environment Diagnostic Script
Checks PyTorch CUDA installation and GPU availability
"""

import torch
import subprocess
import sys

print("="*70)
print("COMPREHENSIVE CUDA DIAGNOSTIC")
print("="*70)

# 1. Python environment
print(f"\n1. Python executable: {sys.executable}")

# 2. PyTorch info
print(f"\n2. PyTorch version: {torch.__version__}")
print(f"   CUDA compiled version: {torch.version.cuda}")
print(f"   CUDA available: {torch.cuda.is_available()}")
print(f"   CUDA device count: {torch.cuda.device_count()}")

# 3. Try to get GPU info
if torch.cuda.is_available():
    print(f"\n3. GPU Info:")
    print(f"   Device 0: {torch.cuda.get_device_name(0)}")
    print(f"   Capability: {torch.cuda.get_device_capability(0)}")
    print(f"\n✅ SUCCESS: CUDA is working!")
else:
    print(f"\nPROBLEM: CUDA not available")
    
    # Diagnose
    if torch.version.cuda is None:
        print("\n   -> PyTorch was installed WITHOUT CUDA support")
        print("   -> Solution: Reinstall with conda command (see below)")
    else:
        print(f"\n   -> PyTorch has CUDA {torch.version.cuda} but can't access GPU")
        print("   -> Possible issues:")
        print("      - GPU drivers not installed/outdated")
        print("      - CUDA runtime mismatch")

# 4. Check nvidia-smi
print(f"\n4. Checking nvidia-smi...")
try:
    result = subprocess.run(['nvidia-smi'], capture_output=True, text=True)
    if result.returncode == 0:
        # Parse CUDA version from nvidia-smi
        for line in result.stdout.split('\n'):
            if 'CUDA Version' in line:
                print(f"   System CUDA: {line.split('CUDA Version:')[1].split()[0]}")
                break
        print("   SUCCESS: nvidia-smi works, GPU detected")
    else:
        print("   FAILED: nvidia-smi failed")
except FileNotFoundError:
    print("   FAILED: nvidia-smi not found - NVIDIA drivers may not be installed")

print("\n" + "="*70)

if not torch.cuda.is_available():
    print("\nRECOMMENDED FIX:")
    print("pip uninstall torch torchvision torchaudio -y")
    print("conda install pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia -y")
    print("="*70)