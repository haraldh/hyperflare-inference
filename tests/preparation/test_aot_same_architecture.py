"""Compiled-forward packages load across local GPU models that share a compute capability."""

import dataclasses

import pytest
import torch
from torch._dynamo.package import SystemInfo

from ignition.preparation.aot import same_architecture_packages

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def _info(name):
    return dataclasses.replace(SystemInfo.current(), gpu_name=name)


def test_package_from_same_capability_local_gpu_loads():
    current = _info("Board A")
    with same_architecture_packages(("Board A", "Board B")):
        _info("Board B").check_compatibility(current, "cuda")


def test_package_from_other_gpu_still_fails():
    with same_architecture_packages(("Board A", "Board B")), pytest.raises(RuntimeError, match="different GPU"):
        _info("Board C").check_compatibility(_info("Board A"), "cuda")


def test_other_versions_still_fail():
    stale = dataclasses.replace(_info("Board B"), torch_version="0.0")
    with same_architecture_packages(("Board A", "Board B")), pytest.raises(RuntimeError, match="PyTorch version"):
        stale.check_compatibility(_info("Board A"), "cuda")


def test_check_is_restored_after_loading():
    with same_architecture_packages(("Board A", "Board B")):
        pass
    with pytest.raises(RuntimeError, match="different GPU"):
        _info("Board B").check_compatibility(_info("Board A"), "cuda")
