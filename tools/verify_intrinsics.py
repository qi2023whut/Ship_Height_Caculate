"""
相机内参 / 外参 / 测距缺口的独立复算自检
==========================================

覆盖（本轮"功能正确性审查"新增的回归项）：

  1. 视场角轴向换算：水平 / 垂直 / 对角 ↔ 水平，公式自洽且可逆
  2. "焦距与视场角二选一即可"：只有视场角、只有焦距，两条路都能定出像元焦距
  3. 两条路径给出**同一个**像元焦距（口径统一）
  4. 参数校验：有视场角即可、有焦距即可、两者都无才非法；越界仍然拦得住
  5. 焦距 × 视场角 一致性自检：OSD 上报值互相矛盾时必须报出来
  6. 外参：R 正交、det=+1、复合顺序 Rz(pan)@Ry(tilt)、投影/反投影严格互逆
  7. 四坐标系转换互为逆
  8. 测距缺口**不编造**默认值（没有距离就没有高度）
  9. OCR 侧：视场角轴向识别、水平角不吞掉云台方位角
 10. OCR 侧与相机侧共用同一套换算公式（不会各写一份跑偏）

用法：python tools/verify_intrinsics.py
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

PASS = 0
FAIL = 0


def check(name, cond, detail=''):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f'  [PASS] {name}' + (f'  {detail}' if detail else ''))
    else:
        FAIL += 1
        print(f'  [FAIL] {name}' + (f'  {detail}' if detail else ''))


def section(title):
    print(f'\n=== {title} ===')


def close(a, b, rel=1e-9):
    try:
        return abs(float(a) - float(b)) <= rel * max(1.0, abs(float(b)))
    except (TypeError, ValueError):
        return False


# ----------------------------------------------------------------------
section('1. 视场角轴向换算')
from Core.utils.fov import (  # noqa: E402
    FOV_AXIS_DIAGONAL,
    FOV_AXIS_HORIZONTAL,
    FOV_AXIS_VERTICAL,
    convert_fov_to_horizontal,
    implied_sensor_width_mm,
)

W, H = 1920, 1080
ASPECT = W / H

# 水平视场角 60° 时，对应的垂直 / 对角视场角
fov_h = 60.0
tan_h = math.tan(math.radians(fov_h) / 2)
fov_v_expect = math.degrees(2 * math.atan(tan_h / ASPECT))
fov_d_expect = math.degrees(2 * math.atan(tan_h * math.sqrt(1 + 1 / ASPECT ** 2)))

check('水平视场角保持不变',
      close(convert_fov_to_horizontal(fov_h, FOV_AXIS_HORIZONTAL, ASPECT), fov_h),
      str(convert_fov_to_horizontal(fov_h, FOV_AXIS_HORIZONTAL, ASPECT)))

got_v = convert_fov_to_horizontal(fov_v_expect, FOV_AXIS_VERTICAL, ASPECT)
check('垂直视场角 → 水平视场角', close(got_v, fov_h), f'{got_v} vs {fov_h}')

got_d = convert_fov_to_horizontal(fov_d_expect, FOV_AXIS_DIAGONAL, ASPECT)
check('对角视场角 → 水平视场角', close(got_d, fov_h), f'{got_d} vs {fov_h}')

check('垂直视场角换算成水平后变大',
      convert_fov_to_horizontal(fov_v_expect, FOV_AXIS_VERTICAL, ASPECT) > fov_v_expect)
check('对角视场角换算成水平后变小',
      convert_fov_to_horizontal(fov_d_expect, FOV_AXIS_DIAGONAL, ASPECT) < fov_d_expect)

check('非法输入返回 None',
      convert_fov_to_horizontal(None) is None
      and convert_fov_to_horizontal(0) is None
      and convert_fov_to_horizontal(-1) is None)

check('反推传感器宽度 = 2·f·tan(fov/2)',
      close(implied_sensor_width_mm(12.0, 36.57),
            2 * 12.0 * math.tan(math.radians(36.57) / 2)))

# ----------------------------------------------------------------------
section('2. 焦距与视场角二选一即可')
import cv2  # noqa: E402,F401
from Core.camera.params_parser import (  # noqa: E402
    CameraParameterValidator,
    create_default_params,
    get_camera_rotation_matrix,
    project_point_to_image,
    backproject_to_3d,
)

img = np.zeros((H, W, 3), dtype=np.uint8)

p_fov = create_default_params(img, fov_deg=36.57, pan_deg=0.0, tilt_deg=0.0)
check('只有视场角 → 参数有效', p_fov.get('valid') is True,
      str(p_fov.get('validation_errors')))
check('只有视场角 → 像元焦距为正', float(p_fov.get('f_y') or 0) > 0,
      str(p_fov.get('f_y')))
check('只有视场角 → K 可逆', np.linalg.det(p_fov['K']) > 1e-10)
expect_f = (W / 2.0) / math.tan(math.radians(36.57) / 2.0)
check('只有视场角 → f = W/(2·tan(fov/2))', close(p_fov['f_y'], expect_f),
      f"{p_fov['f_y']} vs {expect_f}")

p_focal = create_default_params(img, focal_mm=12.0, pan_deg=0.0, tilt_deg=0.0)
check('只有焦距 → 参数有效', p_focal.get('valid') is True,
      str(p_focal.get('validation_errors')))
check('只有焦距 → 传感器宽度被标记为假设值',
      p_focal.get('sensor_width_assumed') is True)
check('只有焦距 → 反推出水平视场角', p_focal.get('fov_w_deg') is not None,
      str(p_focal.get('fov_w_deg')))

p_both = create_default_params(img, focal_mm=12.0, fov_deg=36.57)
check('焦距+视场角 → 两条路径给出同一像元焦距',
      close(p_both['f_y'], p_fov['f_y']) and close(p_both['f_y'], expect_f),
      f"{p_both['f_y']} / {p_fov['f_y']}")
check('焦距+视场角 → 传感器宽度由二者反推',
      close(p_both['W_sensor'],
            2 * 12.0 * math.tan(math.radians(36.57) / 2)))

# 垂直视场角必须先换算，否则像元焦距会差一个像幅比。
# 注意参照系：fov_v_expect 是**垂直**视场角，换算成水平后是 fov_h（60°），
# 对应的像元焦距是 (W/2)/tan(fov_h/2)，而不是用 36.57° 那个参照值。
p_vert = create_default_params(img, focal_mm=12.0, fov_deg=fov_v_expect,
                               fov_axis=FOV_AXIS_VERTICAL)
expect_f_vert = (W / 2.0) / math.tan(math.radians(fov_h) / 2.0)
check('垂直视场角 → 换算后与水平视场角同解',
      close(p_vert['f_y'], expect_f_vert),
      f"{p_vert['f_y']} vs {expect_f_vert}")
check('垂直视场角 → fov_w_deg 是水平值',
      close(p_vert['fov_w_deg'], fov_h), str(p_vert['fov_w_deg']))
check('若不换算，像元焦距会差一个像幅比',
      not close(p_vert['f_y'], (W / 2.0) / math.tan(math.radians(fov_v_expect) / 2.0)))

# ----------------------------------------------------------------------
section('3. 参数校验')
ok_params = dict(p_both)
valid, errs = CameraParameterValidator.validate_intrinsic_params(ok_params)
check('完整参数通过校验', bool(valid), str(errs))

v_only = dict(p_fov)
valid, errs = CameraParameterValidator.validate_intrinsic_params(v_only)
check('只有视场角通过校验', bool(valid), str(errs))

f_only = dict(p_focal)
valid, errs = CameraParameterValidator.validate_intrinsic_params(f_only)
check('只有焦距通过校验', bool(valid), str(errs))

none_params = {
    'W_img': W, 'H_img': H, 'f_mm': None, 'f_y': 0.0,
    'c_x': W / 2, 'c_y': H / 2, 'fov_w_deg': None,
    'K': np.eye(3),
}
valid, errs = CameraParameterValidator.validate_intrinsic_params(none_params)
check('两者都缺 → 判为非法', valid is False, str(errs))

bad_focal = dict(ok_params)
bad_focal['f_mm'] = -1.0
valid, errs = CameraParameterValidator.validate_intrinsic_params(bad_focal)
check('焦距越界仍被拦下', valid is False and any('焦距' in e for e in errs),
      str(errs))

bad_fov = dict(ok_params)
bad_fov['fov_w_deg'] = 200.0
valid, errs = CameraParameterValidator.validate_intrinsic_params(bad_fov)
check('视场角越界仍被拦下', valid is False and any('视场角' in e for e in errs),
      str(errs))

no_k = dict(ok_params)
no_k.pop('K', None)
valid, errs = CameraParameterValidator.validate_intrinsic_params(no_k)
check('缺 K 不会被 KeyError 打断', valid is False and any('内参' in e for e in errs),
      str(errs))

# ----------------------------------------------------------------------
section('4. 焦距 × 视场角 一致性自检')
consistent, note = CameraParameterValidator.check_intrinsic_consistency(
    {'f_mm': 12.0, 'fov_w_deg': 36.57})
check('自洽的一组给出正常结论', consistent is True, note)

# 人为构造一组互相矛盾的值（不是任何真实 OSD 读数），用来验证自检本身能报警。
# 实机 OSD（test_example_data/413289060示例数据.jpg）读数是
#   焦距位置 30mm + 视场角度 13.72° → 反推传感器宽度 7.22mm（1/1.8"），自检通过。
consistent, note = CameraParameterValidator.check_intrinsic_consistency(
    {'f_mm': 307.84, 'fov_w_deg': 13.72})
check('互相矛盾的一组被报出来', consistent is False, note)
check('矛盾说明里带反推传感器宽度', '74' in note or '传感器宽度' in note, note)

# 实机 OSD 读数：30mm + 13.72° → 7.22mm ≈ 1/1.8" 靶面，自检必须通过
consistent, note = CameraParameterValidator.check_intrinsic_consistency(
    {'f_mm': 30.0, 'fov_w_deg': 13.72})
check('实机 OSD 读数（30mm + 13.72°）自检通过', consistent is True, note)

consistent, note = CameraParameterValidator.check_intrinsic_consistency(
    {'f_mm': None, 'fov_w_deg': 13.72})
check('缺焦距时跳过自检而不是报错', consistent is True, note)

# ----------------------------------------------------------------------
section('5. 外参：旋转矩阵与投影/反投影')
p_geom = create_default_params(img, focal_mm=12.0, fov_deg=36.57,
                                pan_deg=329.28, tilt_deg=5.53)
R = get_camera_rotation_matrix(p_geom)
check('R 是 3x3', R.shape == (3, 3))
check('R 正交', np.allclose(R @ R.T, np.eye(3), atol=1e-12))
check('det(R) = +1（不是镜像）', close(np.linalg.det(R), 1.0, rel=1e-12),
      str(np.linalg.det(R)))

from scipy.spatial.transform import Rotation as Rot  # noqa: E402
Rz = Rot.from_euler('z', math.radians(329.28), degrees=False).as_matrix()
Ry = Rot.from_euler('y', math.radians(5.53), degrees=False).as_matrix()
check('复合顺序是 Rz(pan)@Ry(tilt)（先方位后俯仰）',
      np.allclose(R, Rz @ Ry, atol=1e-12))

pt = np.array([120.0, -35.0, 900.0])
uv = project_point_to_image(p_geom, pt)
check('投影得到像素点', uv is not None, str(uv))
recovered = backproject_to_3d(p_geom, tuple(uv), float(np.linalg.norm(pt)))
check('反投影严格回到原点', np.allclose(recovered, pt, atol=1e-6),
      str(recovered))

from Core.measurement.geometry import (  # noqa: E402
    ccs_to_ics, ccs_to_pcs, ccs_to_wcs, ics_to_pcs, pcs_to_ics, wcs_to_ccs,
)

world = np.array([3.0, -1.0, 7.0])
check('wcs_to_ccs ≡ R^T·(p-t)', np.allclose(wcs_to_ccs(world, R), R.T @ world))
check('ccs_to_wcs 是其逆', np.allclose(ccs_to_wcs(R.T @ world, R), world, atol=1e-9))
ics = ccs_to_ics(np.array([10.0, 20.0, 30.0]), 8000.0, (960.0, 540.0))
check('ICS = (X/Z, Y/Z)', close(ics[0], 10.0 / 30.0) and close(ics[1], 20.0 / 30.0))
check('ICS ↔ PCS 互逆', np.allclose(pcs_to_ics(ics_to_pcs(ics, 8000.0, (960.0, 540.0)),
                                                8000.0, (960.0, 540.0)),
                                   ics, atol=1e-9))

# ----------------------------------------------------------------------
section('6. 测距缺口不编造默认值')
from Core.measurement.geometry import PinholeHeightModel  # noqa: E402

m_no_dist = PinholeHeightModel({'f_y': 8000.0, 'c_y': 540.0, 'tilt_deg': 0.0})
check('缺距离 → 模型失效', m_no_dist.is_valid is False, str(m_no_dist.distance))
res = m_no_dist.height_between(300.0, 500.0)
check('缺距离 → 不给出高度', res.metric_height == 0.0 and res.valid is False,
      f"{res.metric_height} valid={res.valid}")

m_zero_dist = PinholeHeightModel({'f_y': 8000.0, 'c_y': 540.0,
                                  'used_distance': 0.0, 'tilt_deg': 0.0})
check('距离为 0 → 模型失效', m_zero_dist.is_valid is False)

m_ok = PinholeHeightModel({'f_y': 8000.0, 'c_y': 540.0,
                            'used_distance': 1500.0, 'tilt_deg': 0.0})
check('距离齐全 → 平行投影极限 |Δy|·d/f',
      close(m_ok.height_between(300.0, 500.0).metric_height,
            200.0 * 1500.0 / 8000.0))

# ----------------------------------------------------------------------
section('7. OCR 侧：视场角轴向与云台角')
from Core.ocr.parser import OSDParamParser  # noqa: E402

parser = OSDParamParser()
norm = parser.normalize_text

check('"水平角度" 不再被改写成"视场角度"',
      '视场角度' not in norm('水平角度:329.28'),
      norm('水平角度:329.28'))
check('"水平角度" 仍保留为"水平角"（云台方位角不丢）',
      '水平角' in norm('水平角度:329.28'), norm('水平角度:329.28'))

pan = parser.extract_pan_deg(norm('水平角度:329.28'))
check('云台方位角仍能解析出来', pan is not None and close(pan, 329.28),
      str(pan))

axis_fov = parser.extract_fov_by_axis(norm('垂直视场角:13.72'))
check('垂直视场角被识别为垂直轴',
      axis_fov.get(FOV_AXIS_VERTICAL) is not None
      and close(axis_fov[FOV_AXIS_VERTICAL], 13.72), str(axis_fov))

axis_fov = parser.extract_fov_by_axis(norm('对角视场角:20.0'))
check('对角视场角被识别为对角轴',
      axis_fov.get(FOV_AXIS_DIAGONAL) is not None, str(axis_fov))

axis_fov = parser.extract_fov_by_axis(norm('水平视场:1.2 度'))
check('水平视场被识别为水平轴',
      axis_fov.get(FOV_AXIS_HORIZONTAL) is not None
      and close(axis_fov[FOV_AXIS_HORIZONTAL], 1.2), str(axis_fov))

res = parser.parse('视场角度:13.72', img_shape=(H, W))
check('通用视场角按水平处理', close(res.get('fov_deg'), 13.72), str(res.get('fov_deg')))
check('通用视场角轴向标记为 None（未知）',
      res.get('fov_axis') is None, str(res.get('fov_axis')))

res = parser.parse('垂直视场角:13.72', img_shape=(H, W))
check('垂直视场角：原始读数 + 轴向都报出来',
      close(res.get('fov_deg'), 13.72) and res.get('fov_axis') == FOV_AXIS_VERTICAL,
      f"{res.get('fov_deg')} / {res.get('fov_axis')}")

# 相机侧拿到"原始读数 + 轴向"后必须换算成水平视场角
p_from_ocr = create_default_params(img, fov_deg=res.get('fov_deg'),
                                   fov_axis=res.get('fov_axis') or FOV_AXIS_HORIZONTAL)
expect_h = convert_fov_to_horizontal(13.72, FOV_AXIS_VERTICAL, ASPECT)
check('相机侧把垂直视场角换算成水平视场角',
      close(p_from_ocr['fov_w_deg'], expect_h), str(p_from_ocr['fov_w_deg']))
check('换算后像元焦距与水平视场角一致',
      close(p_from_ocr['f_y'], (W / 2.0) / math.tan(math.radians(expect_h) / 2.0)))

# ----------------------------------------------------------------------
section('8. OCR 侧与相机侧口径一致')
check('两侧共用同一实现（同一函数对象）',
      convert_fov_to_horizontal is
      __import__('Core.camera.params_parser', fromlist=['x']).convert_fov_to_horizontal)

# ----------------------------------------------------------------------
section('9. 实机 OSD 文本 → 内参全链路')
#
# 真实 OSD 原文（test_example_data/413289060示例数据.jpg，1920x1080）：
#     云台： 49.120°/-3.400°北偏东49.12
#     视场角度：13.72°
#     焦距位置：30mm
#     放大倍数：2.50/83.33 x1.0
#
# 期望：f_mm=30、pan=49.12、tilt=-3.4、fov=13.72（水平）、
#       反推传感器宽度 7.22mm ≈ 1/1.8"、像元焦距 7979.7 px
OSD_REAL = ('2026-03-25 16:14:31\n跟踪正常\n'
            '云台： 49.120°/-3.400°北偏东49.12\n'
            '视场角度：13.72°\n焦距位置：30mm\n'
            '放大倍数：2.50/83.33 x1.0')

res = parser.parse(OSD_REAL, img_shape=(1080, 1920))
check('实机 OSD：焦距 30mm', close(res.get('f_mm'), 30.0), str(res.get('f_mm')))
check('实机 OSD：方位角 49.12', close(res.get('pan_deg'), 49.12), str(res.get('pan_deg')))
check('实机 OSD：俯仰角 -3.4', close(res.get('tilt_deg'), -3.4), str(res.get('tilt_deg')))
check('实机 OSD：视场角 13.72', close(res.get('fov_deg'), 13.72), str(res.get('fov_deg')))
check('实机 OSD：变倍 2.50/83.33',
      close(res.get('zoom_current'), 2.5) and close(res.get('zoom_max'), 83.33),
      f"{res.get('zoom_current')}/{res.get('zoom_max')}")
check('实机 OSD：时间戳', '2026-03-25' in str(res.get('timestamp')), str(res.get('timestamp')))

p_real = create_default_params(img, focal_mm=res.get('f_mm'),
                                fov_deg=res.get('fov_deg'),
                                fov_axis=res.get('fov_axis') or FOV_AXIS_HORIZONTAL,
                                pan_deg=res.get('pan_deg'), tilt_deg=res.get('tilt_deg'))
check('实机 OSD → 参数有效', p_real.get('valid') is True, str(p_real.get('validation_errors')))
expect_f_real = (1920 / 2.0) / math.tan(math.radians(13.72) / 2.0)
check('实机 OSD → 像元焦距 7979.7px', close(p_real['f_y'], expect_f_real),
      f"{p_real['f_y']} vs {expect_f_real}")
check('实机 OSD → 反推传感器宽度 7.22mm（1/1.8"）',
      close(p_real['W_sensor'], 2 * 30.0 * math.tan(math.radians(13.72) / 2)),
      str(p_real['W_sensor']))
consistent, note = CameraParameterValidator.check_intrinsic_consistency(p_real)
check('实机 OSD → 焦距/视场角一致性自检通过', consistent is True, note)

# 云台方位角绝不能被当成焦距（OSD 里 307.840° 是方位角，不是 307.840mm）
res_pan = parser.parse('云台： 307.840°/-0.640°\n视场角度：13.72°\n焦距位置：30mm',
                        img_shape=(1080, 1920))
check('大方位角不会被误当成焦距',
      close(res_pan.get('f_mm'), 30.0) and close(res_pan.get('pan_deg'), 307.84),
      f"f_mm={res_pan.get('f_mm')} pan={res_pan.get('pan_deg')}")

print('\n' + '=' * 60)
print(f'通过 {PASS} 项，失败 {FAIL} 项')
print('全部通过 ✔' if FAIL == 0 else '存在失败项 ✘')
print('=' * 60)
sys.exit(0 if FAIL == 0 else 1)
