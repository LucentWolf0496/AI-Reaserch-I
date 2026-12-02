# 第三周 Copilot 触发实现与 5 cm 练习

## 实现方法

`copilot_target` 根据阶段选择第二周 RGB 识别出的世界坐标。`manual_pick` 选黄色方块，`manual_place` 选蓝色放置区。函数比较实际末端 XY 到目标的欧氏距离，支持 3、5、7 cm 半径。距离小于或等于半径时返回目标坐标的独立副本，状态机保存该坐标并进入 `align_pick` 或 `align_place`，由原控制器完成限速对准和抓放。

非手动阶段、半径无效、目标缺失或坐标无效时，函数返回 `None`。状态机在视觉观测无效时传入空目标表。此时手动阶段继续处理方向输入。练习开场出现 `RGB invalid` 时，可按 `R` 重开一轮以重新观测。手动控制用带方向的速度指令，触发则依据实测末端位置。每次介入都写入 `copilot_trigger` 事件，记录仿真时间、阶段、实际 XY、目标 XY、距离和半径。

[触发实现](代码/course/policy.py)

## 验证记录

| 检查 | 结果 |
| --- | --- |
| 3、5、7 cm 的半径边界与两种阶段 | 边界处触发，略超出即拒绝。抓取返回黄块中心，放置返回蓝区中心。返回坐标独立于原检测数据。 |
| 目标缺失、坐标非有限、观测无效且留有旧目标 | 状态机保持 `manual_pick`，方向输入仍推动末端，辅助介入次数为 0，未写入触发事件。 |
| 5 cm 脚本输入检查 | 3.36 s 在距黄块 49.53 mm 时触发抓取，27.80 s 在距蓝区 49.80 mm 时触发放置，43.56 s 达到 `placed_and_stable`。 |

42 项局部与回归测试通过，涵盖 Copilot、Baseline 停留、输入和环境演示。5 cm 检查使用练习布局和脚本方向输入，记录类型为 `synthetic_test`。

[局部测试结果](copilot_tests.txt) · [失效处理测试](代码/tests/test_copilot.py) · [5 cm 检查事件](engineering_checks/copilot_5cm/20261202-191205-58e6c014/t000.jsonl) · [试次结果](engineering_checks/copilot_5cm/20261202-191205-58e6c014/t000.json)

## 5 cm 人工练习

```powershell
.\.venv\Scripts\python.exe -m course.run --practice --condition copilot --radius 0.05 --output week3/practice/copilot
```

1. 等界面显示 `copilot R=0.05`、`manual_pick` 和 `RGB ready`。方向键控制末端在桌面平面内移动。
2. 用方向键把夹爪移向黄块。看到 `align_pick` 就松键，观察自动对准和抓取。可按空格暂停，截下包含底部状态栏的完整窗口，命名为 `Copilot-抓取接管.png`，再按空格继续。错过该状态时，可在 `descend_pick` 或 `manual_place` 截图，并按画面状态命名。
3. 黄块抬起且出现 `manual_place` 后，用方向键向蓝区搬运。看到 `align_place` 就松键，按空格暂停并保存 `Copilot-放置接管.png`，随后恢复并让系统完成放置。若错过对准，可在 `descend_place` 暂停截图。练习运行到终局时窗口自动关闭，成功结果会写进日志。
4. 需要重练时，在当前练习窗口内按 `R` 开新一轮。结束用 `Esc`。

把两张截图放到终端 `Run:` 打印的会话目录。保留目录中的 `run.json`、对应试次的 `.json` 和 `.jsonl`。试次结果以 `success: true` 和 `termination_reason: placed_and_stable` 确认，事件日志用两条 `copilot_trigger` 核对接管时机。若实际看到 `RGB invalid`，可补一张截图并记录界面原因，目标失效的受控用例已有局部测试记录。
