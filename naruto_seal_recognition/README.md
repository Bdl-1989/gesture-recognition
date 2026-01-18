# Naruto Hand Seal Recognition & Generation

基于扩散模型的火影忍者手印识别与生成系统。

## 概述

本项目实现了一个端到端的系统，可以：
1. 从视频中提取手印姿态数据
2. 训练扩散模型学习手印到姿态的映射
3. 根据手印名称生成3D手部姿态
4. 将生成的姿态映射到机器人手控制

**核心特性**:
- 文本到姿态生成（Text-to-Pose）
- 基于扩散模型的高质量姿态生成
- 支持12个基础手印和组合忍术
- 与aero-hand-open机器人集成
- 实时姿态生成和控制

## 系统架构

```
文本输入 → 文本编码器 → 条件扩散模型 → 3D手部姿态 → 机器人控制
  (子)      (CLIP/BERT)    (Denoising)    (21×3 landmarks)  (7 DoF)
```

## 安装

### 1. 克隆仓库

```bash
cd gesture-recognition/naruto_seal_recognition
```

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

### 3. 安装手部跟踪系统（可选）

如果需要从视频提取姿态：

```bash
cd ../hand_pose_mapping
pip install -r requirements.txt
```

## 快速开始

### 数据准备

#### 方法1: 从视频提取姿态

```bash
# 单个视频
python scripts/extract_poses_from_video.py \
    --video path/to/video.mp4 \
    --seal_name "子" \
    --output data/extracted/子.pkl

# 批量处理
python scripts/extract_poses_from_video.py \
    --video_dir path/to/videos/ \
    --output data/extracted/

# 合并数据
python scripts/extract_poses_from_video.py \
    --merge \
    --video_dir data/extracted/ \
    --output data/naruto_hand_seals/extracted_poses/
```

#### 方法2: 使用示例数据

```bash
# 生成合成数据用于测试
python scripts/generate_synthetic_data.py \
    --output data/naruto_hand_seals/extracted_poses/ \
    --num_samples 100
```

### 训练模型

```bash
python scripts/train.py --config config/train_config.yaml
```

**训练监控**:
- 使用Weights & Biases: 在config中设置 `use_wandb: true`
- 检查点保存在 `checkpoints/` 目录

### 生成手印姿态

```bash
# 生成单个手印
python scripts/inference.py \
    --checkpoint checkpoints/best_model.pt \
    --config config/train_config.yaml \
    --seal "子" \
    --visualize

# 生成忍术序列
python scripts/inference.py \
    --checkpoint checkpoints/best_model.pt \
    --config config/train_config.yaml \
    --jutsu "影分身之术" \
    --visualize

# 自定义序列
python scripts/inference.py \
    --checkpoint checkpoints/best_model.pt \
    --config config/train_config.yaml \
    --sequence "子" "丑" "寅" \
    --visualize
```

### 集成机器人控制

```bash
# 交互模式
python scripts/integrated_system.py \
    --checkpoint checkpoints/best_model.pt \
    --config config/train_config.yaml \
    --simulation \
    --interactive

# 执行单个手印
python scripts/integrated_system.py \
    --checkpoint checkpoints/best_model.pt \
    --config config/train_config.yaml \
    --simulation \
    --seal "子"

# 执行忍术
python scripts/integrated_system.py \
    --checkpoint checkpoints/best_model.pt \
    --config config/train_config.yaml \
    --simulation \
    --jutsu "影分身之术"
```

## 项目结构

```
naruto_seal_recognition/
├── models/
│   ├── diffusion_model.py      # 扩散模型实现
│   ├── text_encoder.py         # 文本编码器（CLIP/BERT/Simple）
│   └── __init__.py
├── utils/
│   ├── dataset.py              # 数据集类
│   └── __init__.py
├── scripts/
│   ├── extract_poses_from_video.py  # 从视频提取姿态
│   ├── train.py                     # 训练脚本
│   ├── inference.py                 # 推理脚本
│   ├── integrated_system.py         # 集成系统
│   └── generate_synthetic_data.py   # 生成合成数据
├── config/
│   └── train_config.yaml       # 训练配置
├── data/
│   └── naruto_hand_seals/
│       ├── raw_videos/         # 原始视频
│       ├── extracted_poses/    # 提取的姿态
│       └── combinations/       # 忍术序列
├── checkpoints/                # 模型检查点
├── requirements.txt
└── README.md
```

## 支持的手印

### 12个基础手印

| 中文 | 英文 | 罗马音 |
|------|------|--------|
| 子 | Rat | Ne |
| 丑 | Ox | Ushi |
| 寅 | Tiger | Tora |
| 卯 | Rabbit | U |
| 辰 | Dragon | Tatsu |
| 巳 | Snake | Mi |
| 午 | Horse | Uma |
| 未 | Ram | Hitsuji |
| 申 | Monkey | Saru |
| 酉 | Rooster | Tori |
| 戌 | Dog | Inu |
| 亥 | Boar | I |

### 预定义忍术序列

- **影分身之术**: 子 → 丑 → 寅
- **螺旋丸**: 子 → 午 → 寅
- **火遁·豪火球之术**: 巳 → 未 → 申 → 亥 → 午 → 寅
- **水遁·水龙弹之术**: 子 → 丑 → 申 → 卯 → 辰 → 巳 → 午 → 未 → 申 → 酉 → 戌 → 亥
- **雷遁·千鸟**: 子 → 卯 → 申

## 模型架构

### 扩散模型

```python
# 前向过程（加噪）
x_t = sqrt(α_t) * x_0 + sqrt(1 - α_t) * ε

# 反向过程（去噪）
x_{t-1} = μ_θ(x_t, t, c) + σ_t * z

# 条件: c = TextEncoder(seal_name)
```

### 文本编码器选项

1. **Simple Encoder** (推荐用于快速原型)
   - 可学习的嵌入表
   - 轻量快速
   - 仅支持12个基础手印

2. **BERT Encoder**
   - 预训练中文BERT
   - 更好的语义理解
   - 支持组合和变体

3. **CLIP Encoder**
   - 多模态预训练
   - 强大的泛化能力
   - 支持中英文

## 训练配置

关键超参数（`config/train_config.yaml`）:

```yaml
model:
  text_encoder_type: 'simple'  # 'clip', 'bert', 'simple'
  timesteps: 1000              # 扩散步数
  hidden_dim: 512              # 隐藏层维度

training:
  batch_size: 32
  epochs: 100
  learning_rate: 1e-4
  optimizer: 'adamw'

data:
  augment: true                # 数据增强
  normalize: true              # 姿态归一化
```

## 数据增强

训练时自动应用：
- 随机旋转 (±15°)
- 随机缩放 (0.9-1.1)
- 随机平移 (±20mm)
- 高斯噪声 (σ=2mm)

## 评估指标

- **MPJPE**: Mean Per Joint Position Error (mm)
- **PA-MPJPE**: Procrustes Aligned MPJPE
- **Joint Angle Error**: 关节角度误差 (degrees)
- **User Study**: 人工评估准确率

**目标性能**:
- MPJPE < 15mm
- Joint Angle Error < 8°
- 推理时间 < 100ms
- 用户识别准确率 > 90%

## 故障排除

### 数据不足

```bash
# 生成合成数据用于测试
python scripts/generate_synthetic_data.py --num_samples 500
```

### GPU内存不足

在 `train_config.yaml` 中调整：
```yaml
training:
  batch_size: 16  # 减小batch size
```

### 生成质量差

1. 增加训练轮数
2. 增加推理步数: `--steps 100`
3. 收集更多高质量训练数据
4. 调整数据增强参数

### 模型不收敛

1. 降低学习率
2. 使用预训练文本编码器（BERT/CLIP）
3. 检查数据质量和标注

## 高级用法

### 自定义文本编码器

```python
from models.text_encoder import create_text_encoder

# 使用BERT
encoder = create_text_encoder('bert', model_name='bert-base-chinese')

# 使用CLIP
encoder = create_text_encoder('clip', model_name='openai/clip-vit-base-patch32')
```

### 自定义扩散调度

```python
from models.diffusion_model import ConditionalDiffusion

model = ConditionalDiffusion(
    timesteps=1000,
    beta_schedule='cosine'  # 'linear' or 'cosine'
)
```

### 导出为ONNX

```python
import torch
from models.diffusion_model import NarutoHandSealGenerator

model = NarutoHandSealGenerator.load_pretrained('checkpoints/best_model.pt')
model.eval()

dummy_input = torch.randn(1, 63)
torch.onnx.export(model, dummy_input, 'model.onnx')
```

## 性能优化

### 推理加速

1. **减少推理步数**: `--steps 25` (质量略降)
2. **使用DDIM采样**: 更快的采样算法
3. **模型蒸馏**: 训练轻量学生模型
4. **量化**: INT8量化加速

### 训练加速

1. **混合精度训练**: 使用AMP
2. **梯度累积**: 模拟更大batch size
3. **多GPU训练**: 使用DDP

## 引用

如果使用本项目，请引用：

```bibtex
@software{naruto_hand_seal_recognition,
  title={Naruto Hand Seal Recognition and Generation},
  author={Research Project},
  year={2026},
  url={https://github.com/your-repo/naruto-seal-recognition}
}
```

## 相关项目

- [handpose3d](https://github.com/TemugeB/handpose3d) - 双相机3D手部重建
- [aero-hand-open](https://github.com/TetherIA/aero-hand-open) - 机器人手仿真
- [MediaPipe Hands](https://google.github.io/mediapipe/solutions/hands) - 2D手部检测

## 许可证

本项目仅供研究和教育用途。

## 贡献

欢迎贡献！请：
1. Fork本仓库
2. 创建特性分支
3. 提交Pull Request

## 支持

遇到问题？
- 查看故障排除部分
- 查看示例脚本
- 提交Issue

---

**作者**: Research Project
**日期**: 2026-01-18
**版本**: 1.0.0
