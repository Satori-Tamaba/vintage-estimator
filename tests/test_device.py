"""Выбор устройства CLIP и подготовка тензора без загрузки весов.

Эти тесты не качают CLIP: проверяют только логику выбора device и
нормализацию пикселей. Именно здесь раньше был баг CUDA/MPS: mean/std
создавались на GPU, а тензор оставался на CPU.
"""

import numpy as np
import pytest
import torch

from vintage_estimator.encoder import clip_model
from vintage_estimator.encoder.encoder import _prepare_tensor


def test_select_device_defaults_to_cpu_without_accelerators(monkeypatch):
    monkeypatch.delenv(clip_model.DEVICE_ENV, raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(clip_model, "_mps_available", lambda: False)

    assert clip_model.select_device() == "cpu"


def test_select_device_prefers_mps_when_cuda_is_absent(monkeypatch):
    monkeypatch.delenv(clip_model.DEVICE_ENV, raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(clip_model, "_mps_available", lambda: True)

    assert clip_model.select_device() == "mps"


def test_select_device_prefers_cuda_over_mps(monkeypatch):
    monkeypatch.delenv(clip_model.DEVICE_ENV, raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(clip_model, "_mps_available", lambda: True)

    assert clip_model.select_device() == "cuda"


def test_select_device_honours_explicit_cpu(monkeypatch):
    monkeypatch.setenv(clip_model.DEVICE_ENV, "cpu")

    assert clip_model.select_device() == "cpu"


def test_select_device_rejects_unknown_value(monkeypatch):
    monkeypatch.setenv(clip_model.DEVICE_ENV, "tpu")

    with pytest.raises(ValueError, match="VINTAGE_DEVICE"):
        clip_model.select_device()


def test_select_device_rejects_unavailable_cuda(monkeypatch):
    monkeypatch.setenv(clip_model.DEVICE_ENV, "cuda")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    with pytest.raises(ValueError, match="CUDA"):
        clip_model.select_device()


def test_select_device_rejects_unavailable_mps(monkeypatch):
    monkeypatch.setenv(clip_model.DEVICE_ENV, "mps")
    monkeypatch.setattr(clip_model, "_mps_available", lambda: False)

    with pytest.raises(ValueError, match="MPS"):
        clip_model.select_device()


def test_prepare_tensor_normalizes_pixels_on_the_target_device():
    batch = np.array([[[[0, 127, 255]]]], dtype=np.uint8)  # N=1, H=1, W=1, C=3

    tensor = _prepare_tensor(batch, "cpu")

    assert tensor.shape == (1, 3, 1, 1)
    assert tensor.dtype == torch.float32
    assert tensor.device.type == "cpu"

    mean = np.array(clip_model.CLIP_MEAN, dtype=np.float32)
    std = np.array(clip_model.CLIP_STD, dtype=np.float32)
    expected = (np.array([0, 127, 255], dtype=np.float32) / 255.0 - mean) / std
    assert np.allclose(tensor[0, :, 0, 0].numpy(), expected, atol=1e-5)


@pytest.mark.skipif(not clip_model._mps_available(), reason="MPS недоступна")
def test_select_device_auto_uses_mps_when_cuda_is_absent(monkeypatch):
    monkeypatch.delenv(clip_model.DEVICE_ENV, raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    assert clip_model.select_device() == "mps"


@pytest.mark.skipif(not clip_model._mps_available(), reason="MPS недоступна")
def test_prepare_tensor_works_on_mps():
    """Регрессия на баг: mean/std и данные должны оказаться на одном device."""
    batch = np.array([[[[0, 127, 255]]]], dtype=np.uint8)

    tensor = _prepare_tensor(batch, "mps")

    assert tensor.device.type == "mps"
    assert tensor.shape == (1, 3, 1, 1)
    assert torch.isfinite(tensor).all().item()
