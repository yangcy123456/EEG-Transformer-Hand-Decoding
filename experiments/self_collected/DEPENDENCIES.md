# 运行依赖

建议使用独立 Python 3.12 环境并固定以下运行时包版本。

- Python 3.12.14
- numpy 2.5.3
- scipy 1.18.1
- scikit-learn 1.9.1
- torch 2.12.0.dev20260408+cu128
- CUDA 12.8（使用 GPU 时）

模块入口是 `python -B -m experiments.self_collected`。合成检查只需 CPU。真实训练建议在与上述版本一致的环境运行，并在独立输出目录执行 `prepare`、`train`、`replay`、`report` 和 `verify`。
