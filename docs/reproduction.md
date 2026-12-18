# 从干净环境复现

所有路径均相对仓库根目录。请保留源码原样，原始数据、缓存、预测、报告和权重放在仓库之外。每次独立复训使用新目录，如 `../work-v1/run-01`。运行时不要传入 `-O` 或设置 `PYTHONOPTIMIZE`。

## 1　安装与检查

通用安装可在 Python 3.12 的新环境中执行 `python -m pip install .`，这会解析 Braindecode 声明的完整依赖。只需要本项目使用的 ATCNet 模块时，下面的精简方式可避免安装无关模型及音频网络。两种安装方式选其一。

本次 Windows 验收使用 64 位 Python 3.12.14、PyTorch 2.12.0.dev20260408+cu128、CUDA 12.8、Braindecode 1.8.1。显卡为 RTX 5060 Laptop 8 GB。精简安装先安装与设备匹配的 PyTorch，再从下列步骤安装其余包。历史 nightly 的二进制文件没有随仓库分发。若无法获得同一构建，可按 [PyTorch 安装说明](https://pytorch.org/get-started/locally/)选用支持本机的平台版本，并在新运行中记录实际版本。历史结果的逐位一致性只在同配置下核验。

~~~powershell
py -3.12 -m venv ../eeg-env
../eeg-env/Scripts/Activate.ps1
python -m pip install -U pip
python -m pip install torch
python -m pip install -r environments/windows-py312.txt
python -m pip install --no-deps braindecode==1.8.1
python -B scripts/eeg.py doctor
python -B -m unittest discover -s tests -v
python -B scripts/eeg.py smoke all --output ../work-v1/smoke-01
~~~

Windows 清单记录本次安装版本。使用同版 PyTorch wheel 时，用本地 wheel 路径替换安装 torch 的命令。其 SHA-256 为 `74387a554c90785c4ffa74bebd9fc97d8dc868476ca99637675a542783f7a847`。Braindecode wheel 的 SHA-256 为 `9c25a8fe87e7fe8b1ef9e0a3236e8ced752a07bbb986911a9136742a5746dc7c`。精简方式只测试 ATCNet 的必要模块，`pip check` 可能列出 Braindecode 其他模型的可选运行依赖。需要完整包功能时请使用通用安装。

## 2　公开同步眼动实验

从 [数据发布页](https://doi.org/10.5281/zenodo.18970793)按原平台条款取得 S01.zip 至 S31.zip。保留压缩包原名，无需手动解压。预处理会核对场次、脑电、坐标与眼动时间格，重新生成 63 场缓存。压缩包约 26.2 GB，另外预留解压和运行空间。正式 GPU 流程使用 BF16。没有相应 GPU 时可用 CPU 合成测试，完整 CPU 训练需明确添加 `--device cpu`，其浮点路径和耗时不同。

~~~bash
python -B scripts/eeg.py prepare public --archives ../mi-zips --workers 4 --output ../work-v1/public-01
python -B scripts/eeg.py controls public --output ../work-v1/public-01
python -B scripts/eeg.py train public --output ../work-v1/public-01
python -B scripts/eeg.py verify public --output ../work-v1/public-01
python -B scripts/eeg.py replay public --output ../work-v1/public-01
python -B scripts/eeg.py report public --output ../work-v1/public-01
~~~

训练中断后使用 `resume public` 和同一输出目录，从上一完整轮继续。首次运行某个种子时先训练 raw，再训练其余组。可使用 `--seeds 17 --ids raw full` 做子集试验，完整报告仍要求 42 组。每组输出最佳权重、末轮断点、训练历史、两套分类和眼动预测、回放与核验记录。具体设计见[公开实验](../experiments/public_mi/README.md)。

## 3　自采四动作实验

本节仅适用于持有原始 BrainVision 记录及已审核事件标记的人。私有清单使用 position、role、header、binary_sha256 四列，记录顺序和波形摘要由采集阶段确认。自采原始文件、受试者索引及筛选结果不公开。合成检查无需这份清单。[格式和退出条件](../experiments/self_collected/README.md)包括问卷与标记的前置处理。

~~~bash
python -B scripts/eeg.py prepare self --manifest ../private/manifest_locked.csv --output ../work-v1/self-01
python -B scripts/eeg.py train self --device cuda --output ../work-v1/self-01
python -B scripts/eeg.py verify self --output ../work-v1/self-01
python -B scripts/eeg.py replay self --device cuda --output ../work-v1/self-01
python -B scripts/eeg.py report self --output ../work-v1/self-01
~~~

自采以完成一个留出折为最小恢复单位，使用 `resume self` 配合同一目录和设备。全量运行有 360 个主实验拟合、15 个压力拟合和 90 个内层验证拟合。内层选择后复用对应的外折预测，不额外把同一条预测重复计入拟合次数。

## 4　复算与画图

`verify` 检查保存的预测、划分、指纹与已有记录，不重写原运行。`replay` 从保存的权重创建实例并重新执行推理，要求类别一致、最大概率绝对差小于 0.00001。它与重新初始化、从头训练的含义不同。报告命令会在独立运行目录下写入统计表和 `report/aggregate`，包括正确数、准确率、宏 F1、按被试配对的区间。

~~~bash
python -B scripts/eeg.py report figures --output ../work-v1/charts
python -B -m examples.synthetic.features --output ../work-v1/synthetic-plots
~~~

第一条命令使用已发布的三种子汇总重画图 16、17、18。也可指定 `--aggregate ../work-v1/self-01/report/aggregate` 或对应公开运行的目录绘制该任务的配对区间。第二条命令展示波形、功率谱及卷积激活，默认完全合成。加入 `--private-run ../work-v1/self-01` 可在本地绘制实际特征，生成的文件不得公开。

## 5　如何解读复训差异

仓库的聚合表是第三稿固定结果，独立复训结果应放在新的工作目录中。验收时已使用同一输入清单、同一场次切分和 17、23、29 三个随机种子进行回放与复训。权重回放的预测类别一致，最大概率差满足 `1e-5` 阈值。新环境从头训练会受到 CUDA、PyTorch、BLAS 和 GPU 非确定性影响，公开完整前端测试准确率为 74.56%，固定结果为 74.51%，差值为 0.05 个百分点。部分辅助模块的逐条预测会变化，详见 `results/aggregate/public_retrain_comparison.csv`。因此复训用于检查流程和结论方向，不能要求与历史浮点数逐位相同。若差异改变模型选型、结论方向或数据划分，应停止发布并追溯环境和代码。

## 6　常见问题

- 导入失败时先用 `doctor` 检查当前 Python 与 Braindecode 版本。最小安装的适配器仅支持 1.8.1。
- 如果数据清单、训练协议或已有断点不匹配，请保留原目录，用另一运行编号重新开始。不得通过改写记录跳过核验。
- 公开测试者均在训练场次出现。测试末场曾在历史开发中查看，不能当作从未参与过开发的独立人群。
- 三个种子代表训练随机性。受试者数量没有因此增加。所有负向结果和跨零区间均保留。
