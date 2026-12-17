"""Verify the RTX 4070 deployment environment of the hotel-sentiment project.

Run with the project virtual environment:
    .venv\\Scripts\\python.exe vendor\\setup4070\\gpu_check.py

Checks the pinned course stack (Python 3.13, laya 0.4.12, CUDA PyTorch) and
proves that a real CUDA forward and backward pass runs on the GPU.
"""
import importlib.metadata as metadata
import sys

import torch

PACKAGES = ('laya', 'transformers', 'huggingface-hub', 'tokenizers',
            'safetensors', 'numpy', 'scipy', 'scikit-learn', 'joblib')


def version(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return 'NOT INSTALLED'


def main():
    print('Python:', sys.version.replace('\n', ' '))
    print('PyTorch:', torch.__version__)
    print('CUDA Runtime:', torch.version.cuda)
    print('CUDA Available:', torch.cuda.is_available())
    print('Laya:', version('laya'))
    print('Transformers:', version('transformers'))
    print('--- pinned packages ---')
    for name in PACKAGES:
        print(f'{name}: {version(name)}')

    assert sys.version_info[:2] == (3, 13), 'Python 3.13.x required'
    assert version('laya') == '0.4.12', 'laya 0.4.12 required'
    assert torch.cuda.is_available(), 'CUDA unavailable: check driver and CUDA build of PyTorch'

    name = torch.cuda.get_device_name(0)
    props = torch.cuda.get_device_properties(0)
    print('--- GPU ---')
    print('GPU:', name)
    print('VRAM GB:', round(props.total_memory / 1024 ** 3, 2))
    print('VRAM bytes:', props.total_memory)
    print('Compute Capability:', torch.cuda.get_device_capability(0))

    a = torch.randn(1024, 1024, device='cuda', requires_grad=True)
    b = torch.randn(1024, 1024, device='cuda')
    loss = (a @ b).square().mean()
    loss.backward()
    torch.cuda.synchronize()

    assert a.grad is not None
    assert torch.isfinite(a.grad).all().item()
    assert a.device.type == 'cuda'
    print('GPU forward and backward test passed.')
    print('Peak allocated MB:', round(torch.cuda.max_memory_allocated() / 1024 ** 2, 1))


if __name__ == '__main__':
    main()
