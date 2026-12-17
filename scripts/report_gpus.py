"""Print the CUDA devices torch can see. Called by env/setup.sh --gpu."""
import torch

print(f"-- torch {torch.__version__}  cuda={torch.cuda.is_available()}")
if not torch.cuda.is_available():
    print("   no CUDA device visible to torch")
else:
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        print(f"   gpu{i}: {p.name}  {p.total_memory / 2**30:.1f} GiB")
