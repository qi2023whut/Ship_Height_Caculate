# tests/test_params_parser.py
"""
相机内参 / 几何模块单元测试
===========================

覆盖：
    - 由「焦距 + 视场角」推出的内参矩阵 K 是否正确
    - 投影 / 反投影互为逆运算
    - 参数合法性校验能否拦住非法输入
"""
import numpy as np
import pytest

from Core.params_parser import (
    CameraParameterValidator,
    create_default_params,
    get_camera_rotation_matrix,
    project_point_to_image,
    backproject_to_3d,
)


@pytest.fixture
def image():
    """1920x1080 的空白 BGR 图"""
    return np.zeros((1080, 1920, 3), dtype=np.uint8)


@pytest.fixture
def params(image):
    """一组合法的相机参数（12mm 镜头，36.57° 水平视场角）"""
    return create_default_params(
        image,
        focal_mm=12.0,
        fov_deg=36.57,
        pan_deg=0.0,
        tilt_deg=0.0,
        laser_distance=1000.0,
    )


def test_intrinsics_from_focal_and_fov(params):
    """f_y 应等于 焦距 / (传感器宽度 / 图像宽度)"""
    expected_f = 12.0 / (params["W_sensor"] / params["W_img"])
    assert params["W_sensor"] > 0
    assert params["f_y"] == pytest.approx(expected_f, rel=1e-6)
    assert params["f_x"] == pytest.approx(expected_f, rel=1e-6)


def test_principal_point_is_image_center(params):
    assert params["c_x"] == pytest.approx(960.0)
    assert params["c_y"] == pytest.approx(540.0)


def test_rotation_matrix_is_orthonormal(params):
    R = get_camera_rotation_matrix(params)
    assert R.shape == (3, 3)
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-9)


def test_project_backproject_roundtrip(params):
    """投影再反投影，应回到原 3D 点（同一深度平面）"""
    point = np.array([100.0, 50.0, 800.0])
    uv = project_point_to_image(params, point)
    assert uv is not None

    depth = float(np.linalg.norm(point))
    recovered = backproject_to_3d(params, tuple(uv), depth)
    assert np.allclose(recovered, point, atol=1e-3)


def test_project_point_behind_camera_returns_none(params):
    assert project_point_to_image(params, np.array([0.0, 0.0, -10.0])) is None


def test_validator_rejects_invalid_focal(params):
    params["f_mm"] = -1.0
    ok, errors = CameraParameterValidator.validate_intrinsic_params(params)
    assert ok is False
    assert any("焦距" in e for e in errors)


def test_validator_rejects_out_of_range_principal_point(params):
    params["c_x"] = params["W_img"] + 10
    ok, errors = CameraParameterValidator.validate_intrinsic_params(params)
    assert ok is False
    assert any("光心" in e for e in errors)


def test_create_default_params_rejects_empty_image():
    with pytest.raises(ValueError):
        create_default_params(np.zeros((0, 0, 3), dtype=np.uint8))
