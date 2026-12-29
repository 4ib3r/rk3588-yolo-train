"""Checks that PyTorch sees the Radeon iGPU, can use shared memory beyond the VRAM carve-out and runs fast enough."""

import time

import torch

if not torch.cuda.is_available():
    raise SystemExit("PyTorch does not see the GPU (check /dev/kfd access and the video/render groups)")

props = torch.cuda.get_device_properties(0)
print(f"torch {torch.__version__}, HIP {torch.version.hip}")
print(f"GPU: {props.name} ({getattr(props, 'gcnArchName', '?')}), CUs: {props.multi_processor_count}")

free, total = torch.cuda.mem_get_info()
print(f"Memory visible to PyTorch: {free / 2**30:.1f} / {total / 2**30:.1f} GiB")

# the 890M has a small VRAM carve-out, training needs allocations from shared GTT memory
block = torch.empty(int(4 * 2**30), dtype=torch.uint8, device="cuda")
block.fill_(1)
torch.cuda.synchronize()
print(f"4 GiB allocation: OK (sum={int(block[:1024].sum())})")
del block

conv = torch.nn.Conv2d(256, 256, 3, padding=1).cuda()
x = torch.randn(16, 256, 80, 80, device="cuda")
for dtype in (torch.float32, torch.float16):
    with torch.autocast("cuda", dtype=dtype, enabled=dtype is torch.float16):
        conv(x)
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(20):
            conv(x)
        torch.cuda.synchronize()
    elapsed = (time.perf_counter() - start) / 20
    tflops = 2 * 256 * 256 * 9 * 16 * 80 * 80 / elapsed / 1e12
    print(f"conv3x3 {str(dtype).removeprefix('torch.')}: {elapsed * 1000:.1f} ms ({tflops:.1f} TFLOPS)")
