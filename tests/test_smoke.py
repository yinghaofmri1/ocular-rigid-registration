import torch

from ocular_rigid_registration.cli import (
    RigidRegistrationNet,
    euler_to_theta,
    warp_volume,
)


def test_model_shapes():
    model = RigidRegistrationNet(
        maximum_rotation_degrees=12.0,
        maximum_translation_normalized=0.125,
    )
    reference = torch.randn(2, 1, 32, 32, 32)
    moving = torch.randn(2, 1, 32, 32, 32)
    theta, parameters = model(reference, moving)
    assert theta.shape == (2, 3, 4)
    assert parameters.shape == (2, 6)


def test_identity_warp():
    volume = torch.randn(1, 1, 16, 16, 16)
    rotation = torch.zeros(1, 3)
    translation = torch.zeros(1, 3)
    theta = euler_to_theta(rotation, translation)
    warped = warp_volume(volume, theta, mode="bilinear", padding_mode="border")
    assert torch.allclose(volume, warped, atol=1e-5)
