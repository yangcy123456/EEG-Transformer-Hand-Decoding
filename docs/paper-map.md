# 论文、程序与证据对应表

对应文档为《大创中期报告_第三稿重做》。公开仓库只含代码、合成示例、总体结果和可公开图件。自采波形、逐试次预测、受试者编号和权重留在本地，因此涉及自采真实图表时只能用授权资料重建。

| 报告位置 | 模型或实验 | 程序入口 | 公开证据 |
|---|---|---|---|
| 第 2 节、图 2 | 初代 64×640 网络 | `src/models/initial` | `docs/history.md` |
| 第 3 节 | 自采实验范式和输入约束 | `src/preprocessing/self_collected.py` | `experiments/self_collected/README.md` |
| 第 4.2 节 | 频带功率与逻辑回归 | `experiments/self_collected/fit.py` | `results/aggregate/basic_summary.csv` |
| 第 4.3 节、图 8～10 | CNN-Transformer、时序编码、手别—张握分支 | `src/models/cnn_transformer` | `docs/models.md` |
| 第 4.4 节、图 11～12 | 频率、空间、增强与分解输出 | `src/models/cnn_transformer` | `docs/models.md` |
| 第 4.5 节 | 留一被试、内层选择和断点恢复 | `experiments/self_collected/pipeline.py` | 本地 `report/inner_selection.csv` |
| 第 5.1、5.8 节、图 13、17 | 公开 ATCNet 与前端消融 | `experiments/public_mi`、`src/models/upgrades` | `results/aggregate/validation_summary.csv`、`test_summary.csv` |
| 第 5.2～5.7 节 | 自采二分类、四动作和压力测试 | `experiments/self_collected/report.py` | `results/aggregate/self_actions.csv` |
| 第 5.9 节、图 18 | 按被试配对差异与区间 | `src/evaluation/paired.py` | `results/aggregate/test_paired.csv`、`enhanced_paired.csv` |
| 第 6 节 | 实际运动与运动想象的短节 | 历史工程记录 | 本次不重训，不提供真实记录 |
| 第 7 节、图 19 | 虚拟机械手离线演示 | 本地 `虚拟机械臂/打开演示.html` | 仅保留说明，不上传真实演示 |
| 附录 A | 按被试四动作结果 | `experiments/self_collected/report.py` | 仅本地，公开仓库不含逐人结果 |

## 固定结果

结果以仓库 `v1.0.0` 的聚合文件和第三稿实跑版为准。新环境重训产生的差异另存于本地验收目录，不覆盖旧的第三稿结果。公开任务测试者均在训练阶段出现，结论是已见被试跨场次探索性结果。

论文中的代码说明写为“仓库地址为 https://github.com/yangcy123456/EEG-Transformer-Hand-Decoding，固定版本为 v1.0.0”，并在内部验收记录中保留发布提交 `44a00c578b00a5f2cf5a0c0c3b207088708763a9`。未发布版本不使用不存在的 tag 或 commit 链接。
