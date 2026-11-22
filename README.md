# 26-27_CISC7402_Project
Can a diffusion model recognize its own bad generations?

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

### 结果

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
