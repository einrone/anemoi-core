import pytest
import torch

from anemoi.models.layers.spectral_transforms import FFT2D


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_fft2d_chunking_matches_single_call(dtype):
    torch.manual_seed(0)
    data = torch.randn(2, 3, 12, 5, dtype=dtype, requires_grad=True)
    transform = FFT2D(x_dim=4, y_dim=3, fft_batch_size=1)

    chunked = transform(data)
    reference = torch.fft.fft2(data, dim=(-2, -3), norm="forward")
    print("chunked", chunked.shape)
    print("reference", reference.shape)

    assert torch.allclose(chunked, reference)

    chunked.real.sum().backward()
    assert data.grad is not None