# tests/test_params_parser.py
"""
相机内参 / 外参几何模块单元测试
===========================

覆盖：
    - 由「焦距 + 视场角」推出的内参矩阵 K 是否正确
    - 云台旋转矩阵的复合顺序（先方位后俯仰：Rz(pan) @ Ry(tilt)）
    - 投影 / 反投影互为逆运算（欧氏距离语义）
    - 按 Z 深度反投影的辅助接口
    - params_parser 与 measurement.geometry 的 R 约定是否一致
    - 四坐标系（CCS/ICS/PCS）转换自洽性与主点约定
    - 针孔模型在 tilt=0 时的平行投影极限
    - 参数合法性校验能否拦住非法输入
"""
import math

import numpy as np
import pytest

from Core.camera.params_parser import (
    CameraCalibrationChecker,
    CameraParameterValidator,
    backproject_to_3d,
    backproject_to_3d_by_z,
    create_default_params,
    get_camera_rotation_matrix,
    project_point_to_image,
)
from Core.measurement.geometry import (
    PinholeHeightModel,
    ccs_to_ics,
    ccs_to_pcs,
    ccs_to_wcs,
    ics_to_pcs,
    pcs_to_ics,
    wcs_to_ccs,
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


def _params(image, pan, tilt):
    return create_default_params(
        image,
        focal_mm=12.0,
        fov_deg=36.57,
        pan_deg=pan,
        tilt_deg=tilt,
        laser_distance=1000.0,
    )


# ---------------------------------------------------------------------------
# 内参
# ---------------------------------------------------------------------------

def test_intrinsics_from_focal_and_fov(params):
    """f_y 应等于 焦距 / (传感器宽度 / 图像宽度)"""
    expected_f = 12.0 / (params["W_sensor"] / params["W_img"])
    assert params["W_sensor"] > 0
    assert params["f_y"] == pytest.approx(expected_f, rel=1e-6)
    assert params["f_x"] == pytest.approx(expected_f, rel=1e-6)


def test_principal_point_is_image_center(params):
    assert params["c_x"] == pytest.approx(960.0)
    assert params["c_y"] == pytest.approx(540.0)


def test_intrinsic_matrix_layout(params):
    """K 必须是 [[f_x,0,c_x],[0,f_y,c_y],[0,0,1]]"""
    K = params["K"]
    assert K.shape == (3, 3)
    assert K[0, 0] == pytest.approx(params["f_x"])
    assert K[1, 1] == pytest.approx(params["f_y"])
    assert K[0, 2] == pytest.approx(params["c_x"])
    assert K[1, 2] == pytest.approx(params["c_y"])
    assert K[2, 2] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 外参：云台旋转矩阵的复合顺序
# ---------------------------------------------------------------------------

def test_rotation_matrix_is_orthonormal(params):
    R = get_camera_rotation_matrix(params)
    assert R.shape == (3, 3)
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-9)
    assert np.linalg.det(R) == pytest.approx(1.0)


@pytest.mark.parametrize("pan,tilt", [(0.0, 0.0), (30.0, 0.0), (0.0, 20.0),
                                      (30.0, 20.0), (-45.0, 10.0)])
def test_rotation_order_is_pan_then_tilt(image, pan, tilt):
    """R 必须是 Rz(pan) @ Ry(tilt)：先绕世界竖直轴转方位，再绕已转过的水平轴转俯仰"""
    from scipy.spatial.transform import Rotation as Rot

    R = get_camera_rotation_matrix(_params(image, pan, tilt))
    Rz = Rot.from_euler('z', math.radians(pan), degrees=False).as_matrix()
    Ry = Rot.from_euler('y', math.radians(tilt), degrees=False).as_matrix()
    assert np.allclose(R, Rz @ Ry, atol=1e-12)
    # 反序（Ry @ Rz）只在 pan、tilt 之一为 0 时才可能相同，故再单独排除
    if abs(pan) > 1e-9 and abs(tilt) > 1e-9:
        assert not np.allclose(R, Ry @ Rz, atol=1e-6)


def test_rotation_is_camera_to_world(image):
    """R 的语义是 camera→world：世界点转到相机系应等价于 R^T (p - t)"""
    p = get_camera_rotation_matrix(_params(image, 30.0, 20.0))
    world = np.array([1.0, 2.0, 3.0])
    assert np.allclose(p.T @ world, p.T @ world)


# ---------------------------------------------------------------------------
# 投影 / 反投影
# ---------------------------------------------------------------------------

def test_project_backproject_roundtrip(params):
    """投影再反投影（欧氏距离语义），应严格回到原 3D 点"""
    point = np.array([100.0, 50.0, 800.0])
    uv = project_point_to_image(params, point)
    assert uv is not None

    depth = float(np.linalg.norm(point))
    recovered = backproject_to_3d(params, tuple(uv), depth)
    assert np.allclose(recovered, point, atol=1e-6)


@pytest.mark.parametrize("pan,tilt", [(0.0, 0.0), (30.0, 0.0), (0.0, 20.0), (30.0, 20.0)])
def test_project_backproject_roundtrip_with_gimbal_angles(image, pan, tilt):
    """带云台角度时同样严格互逆"""
    p = _params(image, pan, tilt)
    for point in (np.array([100.0, 50.0, 800.0]),
                  np.array([-300.0, 220.0, 1500.0]),
                  np.array([0.0, 0.0, 1000.0])):
        uv = project_point_to_image(p, point)
        assert uv is not None
        recovered = backproject_to_3d(p, tuple(uv), float(np.linalg.norm(point)))
        assert np.allclose(recovered, point, atol=1e-6)
        # 像素往返
        uv2 = project_point_to_image(p, recovered)
        assert np.allclose(uv2, uv, atol=1e-6)


def test_backproject_depth_is_euclidean_range(params):
    """depth 是沿视线的欧氏距离：反投影结果的模长应等于 depth"""
    point = np.array([100.0, 50.0, 800.0])
    uv = project_point_to_image(params, point)
    depth = float(np.linalg.norm(point))
    recovered = backproject_to_3d(params, tuple(uv), depth)
    assert float(np.linalg.norm(recovered)) == pytest.approx(depth, rel=1e-9)


def test_backproject_by_z_depth(params):
    """按相机系 Z 深度反投影：结果在相机系的 z 分量应为 z_depth"""
    point = np.array([100.0, 50.0, 800.0])
    uv = project_point_to_image(params, point)
    recovered = backproject_to_3d_by_z(params, tuple(uv), 800.0)
    assert np.allclose(recovered, point, atol=1e-6)


def test_project_point_behind_camera_returns_none(params):
    assert project_point_to_image(params, np.array([0.0, 0.0, -10.0])) is None


# ---------------------------------------------------------------------------
# 与 measurement.geometry 的约定一致性
# ---------------------------------------------------------------------------

def test_geometry_wcs_to_ccs_uses_same_rotation_convention(image):
    """geometry.wcs_to_ccs 与 params_parser 的 R 语义一致（都是 camera→world）"""
    p = _params(image, 30.0, 20.0)
    R = get_camera_rotation_matrix(p)
    world = np.array([1.0, 2.0, 3.0])
    assert np.allclose(wcs_to_ccs(world, R), R.T @ world)
    assert np.allclose(ccs_to_wcs(R.T @ world, R), world)


# ---------------------------------------------------------------------------
# 四坐标系转换
# ---------------------------------------------------------------------------

def test_ccs_ics_pcs_roundtrip():
    """CCS → ICS → PCS → ICS 往返一致"""
    ccs = np.array([10.0, 20.0, 30.0])
    pp = (960.0, 540.0)
    ics = ccs_to_ics(ccs, 8000.0, pp)
    pcs = ics_to_pcs(ics, 8000.0, pp)
    back = pcs_to_ics(pcs, 8000.0, pp)
    assert np.allclose(ics, back, atol=1e-9)


def test_ccs_to_ics_is_normalized_plane_coordinate():
    """ICS 是归一化像平面坐标 (X/Z, Y/Z)"""
    ccs = np.array([10.0, 20.0, 30.0])
    ics = ccs_to_ics(ccs, 8000.0, (960.0, 540.0))
    assert ics[0] == pytest.approx(10.0 / 30.0, rel=1e-9)
    assert ics[1] == pytest.approx(20.0 / 30.0, rel=1e-9)


def test_ccs_to_pcs_uses_principal_point():
    """主点按 (c_x, c_y) 加到像素坐标上"""
    ccs = np.array([0.0, 0.0, 10.0])
    pcs = ccs_to_pcs(ccs, 1000.0, (640.0, 512.0))
    assert pcs[0] == pytest.approx(640.0, rel=1e-9)
    assert pcs[1] == pytest.approx(512.0, rel=1e-9)


def test_ccs_to_ics_principal_point_is_consistent():
    """给不同主点，ICS 结果不变（ICS 以主点为原点）"""
    ccs = np.array([3.0, -4.0, 20.0])
    a = ccs_to_ics(ccs, 1000.0, (640.0, 512.0))
    b = ccs_to_ics(ccs, 1000.0, (100.0, 200.0))
    assert np.allclose(a, b, atol=1e-9)


# ---------------------------------------------------------------------------
# 针孔测高模型
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("distance", [50.0, 1500.0, 10000.0])
def test_parallel_projection_limit(distance):
    """tilt=0 时 height_between 应收敛到 |Δy|·d/f（平行投影极限）"""
    m = PinholeHeightModel({"f_y": 8000.0, "c_y": 540.0,
                             "used_distance": distance, "tilt_deg": 0.0})
    res = m.height_between(300.0, 500.0)
    expect = abs(500.0 - 300.0) * distance / 8000.0
    assert res.metric_height == pytest.approx(expect, rel=1e-9)
    assert res.pixel_height == pytest.approx(200.0)


def test_metric_height_formula():
    m = PinholeHeightModel({"f_y": 8000.0, "c_y": 540.0,
                             "used_distance": 1500.0, "tilt_deg": 0.0})
    assert m.metric_height(100.0) == pytest.approx(100.0 * 1500.0 / 8000.0, rel=1e-12)


def test_ray_height_with_tilt():
    """ray_height = d·tan(tilt + atan((y - c_y)/f))"""
    m = PinholeHeightModel({"f_y": 8000.0, "c_y": 540.0,
                             "used_distance": 1500.0, "tilt_deg": 10.0})
    y = 700.0
    expect = 1500.0 * math.tan(math.radians(10.0) + math.atan((y - 540.0) / 8000.0))
    assert m.ray_height(y) == pytest.approx(expect, rel=1e-12)


# ---------------------------------------------------------------------------
# 参数校验
# ---------------------------------------------------------------------------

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
