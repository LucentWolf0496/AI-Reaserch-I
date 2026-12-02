# 第 3 周 · Baseline 与 Copilot

## 阶段提交

| 课程要求 | 演示或记录 |
| --- | --- |
| Baseline 演示 | 脚本方向输入完成对准抓放，人工练习演示空位触发和重新观察。[抓取成功](Baseline-抓取成功.png) · [放置成功](Baseline-放置成功.png) · [演示说明](Baseline-演示与抓空记录.md) |
| Copilot 演示 | 人工练习使用 5 cm 半径，两次分别在距黄块 4.968 cm、距蓝区 4.967 cm 时接管，48.48 仿真秒稳定放置。[抓取接管](Copilot-抓取接管.png) · [放置接管](Copilot-放置接管.png) · [人工事件日志](practice/copilot/20261202-191912-3643ebb3/t000.jsonl) |
| 触发逻辑 | Baseline 先实际移动至少 1 cm，再满足 1 秒停留窗口。Copilot 根据手动阶段选黄块或蓝区，到达 3／5／7 cm 半径时接管。[Baseline 说明](基线触发与练习.md) · [Copilot 说明](Copilot-触发逻辑与5cm练习.md) · [策略代码](代码/course/policy.py) |
| 抓空与目标缺失 | Baseline 抓空后退回安全高度、重新观测，再次移动至少 1 cm 后重新允许触发。Copilot 目标无效时继续接受手动方向输入。[抓空截图](Baseline-抓空重观察.png) · [抓空日志](practice/baseline/20261202-185442-ea877ae4/t000.jsonl) · [目标失效用例](代码/tests/test_copilot.py) |

## 课程集成验收

5 个布局覆盖 Baseline 和 Copilot 三档半径，**20/20 轮稳定放置**，每轮一次抓取成功。逐轮记录了停留窗口、接管距离和终止原因。上表的人工练习和本节的脚本验收均为阶段记录，正式人工数据采集安排在第 5 周。

[合成验收报告](合成集成测试验收.md) · [逐轮验收 CSV](合成集成测试逐轮验收.csv) · [Baseline 测试记录](baseline_tests.txt) · [Copilot 测试记录](copilot_tests.txt)

## 拓展对照

| 实验 | 观察结果 |
| --- | --- |
| 全图压暗 | 固定 5 cm Copilot，原版／优化版视觉分别处理原图和 `RGB × 0.22`，共 40 轮。原图下均为 10/10，压暗后原版 0/10、优化版 10/10。[实验报告与数据](visual_disturbance/README.md) |
| 模拟方向错误 | 两组配对注入约 20% 的反向指令，各 10 轮。两组均为 10/10，Copilot 平均总用时少 3.06 仿真秒。[实验报告、配对图与日志](direction_errors/README.md) |
