import numpy as np
import pytest

from minicar_core.camera import CameraModel

# A wide-ish 640x480 camera with noticeable barrel distortion, similar to a
# cheap USB/CSI module. The real intrinsics come from calibration on the car.
SIM_D = [-0.25, 0.08, 0.001, -0.0005, -0.01]


@pytest.fixture
def cam():
    return CameraModel.from_fov(640, 480, 70.0, D=SIM_D)


@pytest.fixture
def rng():
    return np.random.default_rng(1234)
