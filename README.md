# miniGPT from scratch

从零实现的 GPT（不含任何优化技巧），用于深入理解 Transformer 的每个组件。
代码通过跟写 Andrej Karpathy 的 "Let's build GPT" 完成。

## 模型结构
- 多头自回归注意力（causal mask + 1/√d 缩放）
- Pre-LN Transformer blocks（x + f(LN(x)) 形式）
- 字符级词表，参数量 ~10.8M

## 训练结果
| 指标 | 值 |
|---|---|
| 参数量 | 10.739777 M |
| train loss | 1.3229 |
| val loss | 1.5667 |

（生成结果和训练loss图可见 assets/loss_curve.png和assets/sample.txt）

### 生成样本
KING RICHARD II:
Boy for either, all taking, for spicious joints,
There's not by our in this true best in,
And addle to a liberhapd's flict-good.

LEONTES:
Now, friends, sir, I look with the king?

DUKE OF AUMERLE:
Our days to be make: hence a truly long.

## 复现
### 环境要求
- Python 3.10+
- PyTorch 2.x（CPU 可跑，NVIDIA GPU 更快）

### 步骤
```bash
# 1. 克隆
git clone https://github.com/vanissh2/minigpt-from-scratch.git
cd minigpt-from-scratch

# 2. 创建虚拟环境（推荐，避免系统 Python 的包管理冲突）
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. 安装依赖
pip install torch matplotlib     # 有 NVIDIA GPU 时默认即装 CUDA 版
                                 # 无 GPU 可装轻量 CPU 版：
                                 # pip install torch --index-url https://download.pytorch.org/whl/cpu

# 4. 训练 + 生成（自动产出 assets/loss_curve.png 与 assets/sample.txt）
python train.py
```

语料 `data/input.txt`（Tiny Shakespeare，公有领域）已随仓库提供，无需额外下载。
