# 第 2 周视觉代码归档

| 文件 | 用途 |
| --- | --- |
| [course/vision.py](course/vision.py) | 优化后的颜色检测、顶面定位和坐标投影。 |
| [tests/test_vision.py](tests/test_vision.py) | 课程视觉局部测试。 |
| [鲁棒性测试](tests/test_vision_robustness.py) · [扩展测试](tests/test_vision_extension.py) | 覆盖目标缺失、多候选、遮挡与压暗等条件。 |
| [week2_reference.py](week2/vision_extension/week2_reference.py) | 优化前的完整参考实现，可用归档哈希核对。 |
| [compare.py](week2/vision_extension/compare.py) | 同帧对比、消融与单帧耗时测量入口。 |

## 运行视觉测试

切换到本目录，使用具备 NumPy、OpenCV 和 pytest 的 Python 环境。归档验证环境为 Python 3.12.10、NumPy 2.2.6、OpenCV 4.12.0 和 pytest 8.4.2。

```powershell
python -m pytest tests/test_vision.py -q
python -m pytest tests/test_vision_robustness.py tests/test_vision_extension.py -q
```

[已保存的运行结果](../视觉测试记录.txt)

## 复现实验

标定和同帧对照需要课程 `student_starter` 工程及其 MuJoCo 模型和依赖。以本目录为相对路径根目录，将 `course/vision.py`、三份 `tests/` 文件、`week2/vision_extension/` 下的两个 Python 文件复制到课程工程的对应位置。`compare.py` 通过 `week2/evidence.json` 读取原版哈希。课程工程已有该存档时可直接保留。

从课程工程根目录运行标定和对照。对照脚本会在课程工程中的 `week2/vision_extension/` 生成新的 CSV、JSON 和放大对照图。

```powershell
.\.venv\Scripts\python.exe -m course.calibrate --output week2/vision_extension/calibration
.\.venv\Scripts\python.exe week2/vision_extension/compare.py
```

[五布局前后数据](../五布局改进前后.csv) · [同帧对照与消融报告](../README.md)
