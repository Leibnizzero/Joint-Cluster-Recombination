# 未知类别发现中的多簇联合重组

本仓库对应《未知类别发现中的多簇联合重组：邻域支持约束与类别覆盖》。研究从固定的新类候选图像池和指定簇数开始。预测过程不使用查询图像的真实类别。语义可恢复性分析在预测完成后使用真实类别检验覆盖、延续和调整成本。

## 怎样核对论文

完整解压或克隆仓库，在包含 `reproduce.py` 的目录下打开终端。请保留目录层次和文件原始字节。各命令应使用新的输出目录。推荐 Python 3.12，禁止使用 -O 关闭断言。

仅检查文件和汇总记录时无需安装第三方库。

```powershell
python -B reproduce.py verify
python -B reproduce.py quick --out runs/quick
```

逐份预测复算正文和补充材料时，使用以下命令。

```powershell
conda create -n semantic-k python=3.12 pip -y
conda activate semantic-k
python -m pip install -r requirements.txt
python -m pip check
python -B reproduce.py replay --out runs/review
```

复算包括主实验 4,144 条输出记录、两个小类别数据集的 240 次配对轮换和 FGVC-Aircraft 的 394 个成本目标。成功时末行显示 `PASS replay`。查看 `runs/review/reconstructed` 下的 T1–T6 和 S1–S12，及 `runs/review/checks.json`。标题和行名沿用参考表。底层程序的历史回归测试有自己的编号，不应直接作为当前论文表格。

如需从上游划分重新计算回收前的结果，同时逐个比对中心回收输出，可加用以下独立命令。默认回放使用归档的回收前记录。

```powershell
python -B reproduce.py replay --centers --out runs/extra
```

## 结果解读

- [表 1](tables/T1.csv) 是事后选例。每一行的来源及同次对照在[选例索引](tables/T1_index.csv)中，不能用跨行差值估计方法增益。
- [表 2](tables/T2.csv) 在同阶段、同一组上游划分和同一起点下配对。[表 S5](tables/S5.csv) 保留不同初始化下的正负变化。重复使用同一批图像的各次运行存在相关性。
- [表 3](tables/T3.csv) 和[表 4](tables/T4.csv) 分别检验消融和代表保留。代码中的 KMU 指中心回收，Joint 指固定尺度消融，AllScale 才是论文的多簇联合重组。
- [表 5](tables/T5.csv) 按真实频数和人为稀缺条件记录小簇保留及覆盖。[表 6](tables/T6.csv) 用求解上下界核对恢复成本，未决情形单列。核验现有解与重新证明所有最优值是不同任务。

## 从原图开始

```powershell
python -B reproduce.py prepare --out runs/work
```

按照[核心程序说明](Semantic-Recoverability/README.md)准备 CIFAR-100、CUB、Aircraft、DINOv2 与 OmniGCD，再用[小类别说明](KSmall01/README.md)处理 Caltech-101 及 Flowers-102。仓库提供输入 ID、设定、结果、校验信息和后端源码。原图、模型权重、完整视觉嵌入、前端训练工程不在本仓库内。固定样本池和图像可见性说明见[数据协议](Semantic-Recoverability/docs/DATA.md)。
