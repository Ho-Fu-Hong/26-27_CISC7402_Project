# 26-27_CISC7402_Project
Can a diffusion model recognize its own bad generations?

## 按正式 proposal 从零运行（Group 33）

已装依赖的 Windows / VS Code PowerShell 直接执行：

~~~powershell
cd D:\codeP\cisc7402project
& 'D:\conda\envs\ad\python.exe' -m scripts.proposal
~~~

第一次在 `results/proposal/` 从随机权重训练 LeNet 和条件 DDPM，沿用固定的真实 MNIST 55,000/5,000 训练/验证划分和官方测试集。该入口只读取真实数据，不读取旧实验权重、生成图、曲线或分数。新机器可按下方的依赖安装说明准备环境。可先加 `--smoke` 验证流程，小样本输出单独放在 `results/proposal_smoke/`，其模型和指标只用于调试。

**运行规模与续跑。** 默认训练裁判 5 轮、DDPM 5,000 次更新（基础通道 32）；生成每个数字 200 条独立轨迹，每条 500 个反向步。每个数字各 100 条用于探针拟合和留出测试。每类预先选 40 条测试轨迹，在 11 个进度各做 8 次独立续采样，一共 35,200 个续跑结局。分叉通常耗时最多。程序逐阶段打印进度。中断后执行原命令，会复用完整权重、采样分片和已完成的分叉检查点；被打断的训练阶段从头开始。换参数或另起一轮时用新的目录，例如：

~~~powershell
& 'D:\conda\envs\ad\python.exe' -m scripts.proposal --per-digit 100 --clone-per-digit 20 --clones 4 --out results/proposal_small
~~~

**RQ1：三种免训练信号与监督探针。** 每个反向步、同一条轨迹都记录 (1) 最近 10 个干净图预测的逐像素方差均值，前 9 步留空；(2) 条件/空标签噪声预测差的 RMS，预设较弱的条件响应对应较高风险；(3) 给当前状态加两份独立标准差 0.05 的高斯扰动后，干净图预测的逐像素方差均值。扰动使用独立随机流。每种结局、每个时间步单独拟合标准化加逻辑回归，只读取条件 U-Net 在相同状态的平均池化瓶颈特征。拟合不接触测试父轨迹或分叉。类内 AUROC 仅在同时包含两种结局的数字内计算，再等权平均。缺少可用类别或拟合集只有一种标签时，相应指标留空或为 NaN。

**分叉参照。** 在第 25、50、100、150、200、250、300、350、400、450、475 次网络预测时，保存该次更新之前的完整带噪状态。从这个状态重新执行该步，用新噪声走到终点。每个父状态的分叉失败比例用于预测原始独立续跑的最终标签。图右侧的全部方法使用相同父样本，区间按父轨迹重抽。有限次分叉给的是条件失败概率的蒙特卡洛估计，实测 AUC 可能低于某个探针。图左侧全量测试曲线与右侧子集应分别解读。

**失败类型。** (1) `classifier_reject`：判错或目标置信度低于该类真实验证集中判对样本的第 5 百分位；(2) `wrong_digit`：最终类别与要求不同；(3) `fragmented_stroke`：最终判对类别，但二值化后主笔画外的小块像素总面积异常。二值化阈值取灰度中点，使用八邻域连通分量，异常指面积严格超过该类验证集正确样本的第 95 百分位且大于 2 像素。第三项是对细节失败的可复核代理，覆盖笔画碎片，其他类型的细节缺陷需另行标注。碎片和裁判拒绝可以重叠。人工检查样本图，报告中注明代理的适用范围。

**RQ2：预警时间与理论时间。** 用训练集（像素缩放到 [-1,1]）的中心化协方差最大特征值 Λ，将 Biroli 等的 OU 判据 Λ exp(−2t) ≈ 1 映射到当前 DDPM 的 Λ × ᾱ ≈ 1，按同一反向步轴找第一次越过 1 的时刻。没有区间内交点时留空。在整条时间轴约每 5% 的固定检查网格上，预定义首次连续两点的 95% 同时下界高于 0.5 为该方法的预警起点；分叉使用其自身的 11 点网格。使用 500 次按数字和结局分层的成对轨迹 bootstrap，以最大绝对偏差构建每种方法和结局各自的同时带。输出实测起点减理论步数；证据不足报告未检出。显示的图中阴影是逐点区间。该理论来自理想化扩散动力学，应用到十类条件生成是待验证的参照假设。[Biroli 等，公式 (4)](https://www.nature.com/articles/s41467-024-54281-3)

| 运行后打开 | 回答的问题 |
|---|---|
| `judge_training.json`、`ddpm_training.json`、`reference.json`、`protocol.json` | 裁判测试准确率、训练记录、阈值、理论时间、运行配置 |
| `counts.csv`、`labels.csv`、`label_audit.png` | 每类失败有几张、如何判定、碎片标签看起来合理吗 |
| `wrong_digit.png`、`fragmented_stroke.png`、`classifier_reject.png` | 三种内部信号、监督探针、同样本分叉参照，在什么阶段能区分成败 |
| `curves.csv`、`intervals.csv`、`paired_auc.csv` | 每步类内 AUC、检查点区间、免训练信号与探针/分叉的配对差值及区间 |
| `onsets.csv` | 各类失败与各方法何时出现持续预警、与理论相差几个反向步 |

以下章节保留之前两项独立实验的运行说明。

## 在 branch_chen 运行 MNIST 实验

固定目标数字、更换随机种子，检验模型在去噪途中能否预测最终错类。最终成败由独立训练的 LeNet 判断。训练部分复用团队 max-branch 的 MNIST 划分、条件 U-Net 和 DDPM；本分支提供简化的采样和评估入口。

### 运行

在 VS Code 按 Ctrl+Shift+P，运行 Python: Select Interpreter，选择实验环境并新建 PowerShell 终端。本次运行使用 ad 环境中的 PyTorch 2.5.1 和 CUDA 12.1。在项目根目录确认当前解释器和 GPU：

~~~powershell
$py = (Get-Command python).Source
& $py -c "import sys, torch; print(sys.executable, torch.__version__, torch.cuda.is_available())"
~~~

换机器时，可用 Python 3.11 建立虚拟环境，使用本项目的 NVIDIA CUDA 12.1 依赖：

~~~powershell
py -3.11 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements.txt
~~~

顺序运行下面四条命令。首次训练会下载 MNIST。训练日志每个分类器 epoch、每 100 个 DDPM 更新步打印一次。

~~~powershell
& $py -m scripts.train_classifier --name lenet5 --epochs 5
& $py -m scripts.train_ddpm --steps 5000 --base-channels 32 --batch-size 64
& $py -m scripts.sample --ddpm checkpoints/ddpm_base32_steps5000_seed0.pt --per-class 100
& $py -m scripts.evaluate
~~~

这里的 5000 是生成模型的训练更新次数，每次生成图像有 500 个去噪步。训练预算是起始设置。分类器按验证准确率保留最佳 epoch，测试准确率记录在 `results/classifiers/lenet5_seed0.json`。生成模型保存 EMA 权重。建议同时检查裁判准确率和生成图的可辨认程度。

### 扩散模型能否认出自己正在画错的数字？

同一个已训练的 DDPM 给中间预览叠加已知噪声，依次用 0–9 十个候选标签预测噪声。对同一张图，十个候选共享每一次加噪的图像、时间步和噪声。先对每个类别分别求多次预测的平均像素均方误差，再选择误差最小的类别。这个方法借鉴了 [Diffusion Classifier](https://diffusion-classifier.github.io/)。

完成上面的训练和采样后，在项目根目录运行：

~~~powershell
& $py -m scripts.self_recognition
~~~

命令先在 MNIST 官方测试集中每个数字抽 20 张做识别检查，然后读取 `results/mnist/samples.npz` 中 20%、40%、60%、80% 时的 8 位预览。它加载该采样包所记录的 DDPM 权重，通过 LeNet 已保存的最终类别核对成败。默认检查归档中的 test 种子，使用加噪时间步 100 和 250，每个时间步独立采样两次。这些是固定的初始设置。加噪时间步和原轨迹的生成进度是两个独立参数。外部裁判对照沿用采样时在量化前计算的 B 分数。

输出目录是 `results/mnist/self_recognition/test/`：

| 文件 | 读法 |
|---|---|
| `run.json`、`clean_confusion.csv` | 查看真实数字识别正确数和准确率。混淆表每行表示真实数字，每列表示 DDPM 选出的数字。 |
| `auc.png`、`auc.csv` | 比较仅看目标类别去噪误差、目标误差减最佳竞争类别误差，以及外部裁判三种风险分数。表中还给出前两种方法的配对 AUROC 差值（差值方向为竞争分减仅目标误差）和 95% 区间。 |
| `wrong_digit.csv` | 每个进度列出失败图总数、最佳非目标类别猜中最终错类的张数，以及在全部十个类别中直接选择也猜中的张数。基线用拟合集为每个目标数字统计最常见错类；无先例时弃答。最后三列用相同的可比较样本统计基线和竞争类别的命中数。 |
| `scores.csv`、`clean_digits.csv` | 逐图列出十个候选的去噪误差。生成样本的详情还保留目标、最终判类、模型首选类别和最佳竞争类别。 |

风险分大于零表示至少一个其他数字比目标数字更能解释这张预览。例如目标是 7，而 9 的误差最低，这就是一条潜在的 7→9 预警。若要修改加噪设置，先用 `--split fit` 做开发比较，再固定参数；重复更改参数时可用 `--out` 为每次运行指定不同目录。显存紧张可用 `--batch-size 2`。用新种子复核时可运行：

~~~powershell
& $py -m scripts.sample --ddpm checkpoints/ddpm_base32_steps5000_seed0.pt --seed 30000 --per-class 100 --out results/mnist_fresh/samples.npz
& $py -m scripts.self_recognition --samples results/mnist_fresh/samples.npz
~~~

### 原有波动与外部裁判实验的结果

本次生成 1,000 条轨迹，留出的 500 条测试轨迹中有 35 条被裁判判为错类。去噪完成 20% 时，外部裁判读取中间预览的类内平均 AUROC 为 0.747，60% 时升至 0.979。这里衡量同一目标数字下成败样本的风险排序能力。仅使用扩散模型自身的笔画波动时，40% 和 60% 处的 AUROC 分别为 0.623 和 0.618，表明中段存在较弱的预警信号。组合两个分数在这次测试中未提升 AUROC。[查看曲线](results/mnist/auc.png) · [查看数值和区间](results/mnist/auc.csv)

所有采样和评估输出默认位于 `results/mnist/`。

| 文件 | 用途 |
|---|---|
| `counts.csv` | 逐数字、逐划分检查生成数和失败数 |
| `trajectories.png` | 查看同一目标数字的 4 个中间预测和最终成图。优先展示数字 7 在测试集内最先出现的两次成功、两次失败 |
| `auc.png` | 比较 A、B、A+B 在去噪进度 20%、40%、60%、80% 时的类内平均 AUROC |
| `auc.csv` | 读取各条曲线、配对差值 A+B 减 B、95% bootstrap 区间和有效数字类别数 |
| `scores.csv` | 每个种子在各检查点的原始分数、划分、目标、裁判判类和最终成败 |
| `samples.npz` | 保存种子、中间图、最终图和分数，可直接重复评估 |

A 是最近 10 步预测的干净图像的逐像素方差，再对像素取平均。B 是 1 减去裁判给当前预测图的目标类概率。A+B 在每个检查点分别拟合标准化和逻辑回归。每类一半种子用于拟合，另一半用于评估；同一轨迹的所有检查点始终属于同一划分。

AUROC 在每个同时有成功和失败的测试数字内计算，再对这些数字等权平均。区间在各数字、各成败组内按轨迹有放回抽样，默认 500 次，三种方法共享抽样。区间衡量固定模型和探针时的测试样本不确定性。结合失败数、有效类别数和区间宽度解读曲线：A 衡量波动本身的预警能力，A+B 减 B 衡量波动是否为裁判分数提供额外排序信息。B 和最终标签使用同一裁判，结论限于该裁判定义的错类。

如果失败样本太少，可以沿用两个权重，只补跑采样和评估。增加样本量时可用独立输出目录保留先前的结果：

~~~powershell
& $py -m scripts.sample --ddpm checkpoints/ddpm_base32_steps5000_seed0.pt --per-class 300 --out results/mnist300/samples.npz
& $py -m scripts.evaluate --samples results/mnist300/samples.npz
~~~
