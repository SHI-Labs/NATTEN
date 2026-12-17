#################################################################################################
# Copyright (c) 2022 - 2026 Ali Hassani.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
#################################################################################################

from typing import Dict, Optional

import torch

_HAS_GPU = torch.cuda.is_available()
_IS_CUDA_BUILD = _HAS_GPU and torch.version.cuda is not None
_IS_ROCM_BUILD = _HAS_GPU and torch.version.hip is not None


def is_cuda(device: torch.device) -> bool:
    return _IS_CUDA_BUILD and device.type == "cuda"


def is_rocm(device: torch.device) -> bool:
    return _IS_ROCM_BUILD and device.type == "cuda"


def is_cpu(device: torch.device) -> bool:
    return device.type == "cpu"


def get_device_cc(device: Optional[torch.device] = None) -> int:
    device = device or torch.device("cuda")
    if not is_cuda(device):
        return 0

    index = torch.cuda.current_device() if device.index is None else device.index
    return _cuda_device_cc(index)


_CUDA_DEVICE_CC: Dict[int, int] = {}


def _cuda_device_cc(index: int) -> int:
    if index not in _CUDA_DEVICE_CC:
        major, minor = torch.cuda.get_device_capability(index)
        _CUDA_DEVICE_CC[index] = major * 10 + minor

    return _CUDA_DEVICE_CC[index]
