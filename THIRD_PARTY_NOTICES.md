# 权利、引用与外部依赖

© 2026 杨晨奕。项目自有代码和图文保留全部权利，暂不授予开源许可。任何第三方软件、数据和文献均按各自条款使用。此声明不改变第三方许可，也不授权访问本项目的自采数据。

## 模型依赖

ATCNet 来自 [Braindecode 1.8.1](https://pypi.org/project/braindecode/1.8.1/)。该发行包的许可文件为 BSD 3-Clause，版权归 Braindecode Developers 所有。项目通过适配器从已经安装的 wheel 加载 ATCNet，不在仓库中分发其源码或二进制文件。算法出处为 Altaheri、Muhammad 和 Alsulaiman 的 [Physics-Informed Attention Temporal Convolutional Network for EEG-Based Motor Imagery Classification](https://doi.org/10.1109/TII.2022.3197419)。

[PyTorch](https://github.com/pytorch/pytorch)、[NumPy](https://github.com/numpy/numpy)、[SciPy](https://github.com/scipy/scipy)、[pandas](https://github.com/pandas-dev/pandas)、[scikit-learn](https://github.com/scikit-learn/scikit-learn)、[MNE-Python](https://github.com/mne-tools/mne-python) 和 [Matplotlib](https://github.com/matplotlib/matplotlib) 均由使用者单独安装。安装清单列出本次验收用到的版本。发行包中的版权与许可文件以对应版本为准。

## 数据与历史证据

公开实验使用 [GuttmannFlury2025 运动想象记录](https://doi.org/10.5281/zenodo.18970793)，对应 Zenodo 收录的 EEG 转 BDF 版本。请从数据提供方取得并按其要求引用。本仓库不重新分发原始归档、眼动序列或衍生试次。

早期模型与其他任务所用的 [PhysioNet EEGMMIDB](https://physionet.org/content/eegmmidb/1.0.0/) 和 [BCI Competition IV](https://www.bbci.de/competition/iv/) 的数据未包含在发布包中。第三稿的演示截图、被试图、问卷和原始刺激视频也未发布。

