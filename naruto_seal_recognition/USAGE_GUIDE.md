# 火影手印识别系统 - 完整使用指南

## 目录

1. [快速开始](#快速开始)
2. [详细安装](#详细安装)
3. [数据准备](#数据准备)
4. [模型训练](#模型训练)
5. [模型推理](#模型推理)
6. [系统集成](#系统集成)
7. [高级功能](#高级功能)
8. [常见问题](#常见问题)

---

## 快速开始

### 5分钟快速测试

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 生成测试数据
python scripts/generate_synthetic_data.py --num_samples 50

# 3. 快速训练（小规模）
python scripts/train.py --config config/train_config.yaml

# 4. 生成手印
python scripts/inference.py \
    --checkpoint checkpoints/best_model.pt \
    --config config/train_config.yaml \
    --seal "子" \
    --visualize

# 5. 运行示例
python examples/usage_examples.py
```

### 一键运行

```bash
# 运行完整流程
python scripts/quick_start.py --all
```

---

## 详细安装

### 系统要求

- **操作系统**: Windows 10+, Linux, macOS
- **Python**: 3.8+
- **GPU**: 推荐NVIDIA GPU (CUDA 11.0+)
- **内存**: 8GB+ RAM
- **存储**: 5GB+ 可用空间

### 步骤1: 克隆项目

```bash
cd D:\Research\gesture-recognition
```

### 步骤2: 创建虚拟环境（推荐）

```bash
# 使用conda
conda create -n naruto_seals python=3.9
conda activate naruto_seals

# 或使用venv
python -m venv venv
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows
```

### 步骤3: 安装依赖

```bash
cd naruto_seal_recognition
pip install -r requirements.txt
```

### 步骤4: 验证安装

```bash
python -c "import torch; print(f'PyTorch: {torch.__version__}')"
python -c "import mediapipe; print('MediaPipe: OK')"
python -c "import transformers; print('Transformers: OK')"
```

---

## 数据准备

### 方法1: 使用合成数据（快速测试）

```bash
# 生成合成数据
python scripts/generate_synthetic_data.py \
    --output data/naruto_hand_seals/extracted_poses \
    --num_samples 100 \
    --noise_std 2.0

# 验证数据
python -c "
import pickle
import os
data_dir = 'data/naruto_hand_seals/extracted_poses'
files = [f for f in os.listdir(data_dir) if f.endswith('.pkl')]
print(f'Found {len(files)} seal files')
for f in files:
    with open(os.path.join(data_dir, f), 'rb') as fp:
        data = pickle.load(fp)
        print(f'{f}: {len(data)} samples')
"
```

### 方法2: 从视频提取（真实数据）

#### 准备视频

1. 收集火影手印视频
2. 按手印名称组织：
   ```
   videos/
   ├── 子_video1.mp4
   ├── 子_video2.mp4
   ├── 丑_video1.mp4
   └── ...
   ```

#### 提取姿态

```bash
# 单个视频
python scripts/extract_poses_from_video.py \
    --video videos/子_video1.mp4 \
    --seal_name "子" \
    --output data/extracted/子_video1.pkl \
    --quality_threshold 0.8 \
    --frame_skip 5

# 批量处理
python scripts/extract_poses_from_video.py \
    --video_dir videos/ \
    --output data/extracted/ \
    --quality_threshold 0.8

# 合并数据
python scripts/extract_poses_from_video.py \
    --merge \
    --video_dir data/extracted/ \
    --output data/naruto_hand_seals/extracted_poses/
```

### 数据质量检查

```bash
# 检查数据统计
python -c "
from utils.dataset import compute_dataset_statistics
stats = compute_dataset_statistics('data/naruto_hand_seals')
print('Dataset Statistics:')
print(f'Mean hand size: {stats[\"hand_size_mean\"]:.2f} mm')
print(f'Std hand size: {stats[\"hand_size_std\"]:.2f} mm')
"
```

---

## 模型训练

### 配置训练参数

编辑 `config/train_config.yaml`:

```yaml
# 快速测试配置
model:
  text_encoder_type: 'simple'
  timesteps: 100  # 减少用于快速测试

training:
  batch_size: 16
  epochs: 10
  learning_rate: 1e-4

# 完整训练配置
model:
  text_encoder_type: 'bert'  # 或 'clip'
  timesteps: 1000

training:
  batch_size: 32
  epochs: 100
  learning_rate: 1e-4
```

### 开始训练

```bash
# 基础训练
python scripts/train.py --config config/train_config.yaml

# 从检查点恢复
python scripts/train.py \
    --config config/train_config.yaml \
    --resume checkpoints/checkpoint_epoch_50.pt

# 使用Weights & Biases监控
# 在config中设置 use_wandb: true
python scripts/train.py --config config/train_config.yaml
```

### 监控训练

```bash
# 查看日志
tail -f logs/training.log

# 查看检查点
ls -lh checkpoints/

# 查看最佳模型
python -c "
import torch
ckpt = torch.load('checkpoints/best_model.pt')
print(f'Epoch: {ckpt[\"epoch\"]}')
print(f'Best val loss: {ckpt[\"best_val_loss\"]:.4f}')
"
```

---

## 模型推理

### 生成单个手印

```bash
python scripts/inference.py \
    --checkpoint checkpoints/best_model.pt \
    --config config/train_config.yaml \
    --seal "子" \
    --steps 50 \
    --visualize \
    --output output/
```

### 生成忍术序列

```bash
# 预定义忍术
python scripts/inference.py \
    --checkpoint checkpoints/best_model.pt \
    --config config/train_config.yaml \
    --jutsu "影分身之术" \
    --visualize

# 自定义序列
python scripts/inference.py \
    --checkpoint checkpoints/best_model.pt \
    --config config/train_config.yaml \
    --sequence "子" "丑" "寅" "卯" \
    --visualize
```

### 批量生成

```bash
# 生成所有12个基础手印
python scripts/inference.py \
    --checkpoint checkpoints/best_model.pt \
    --config config/train_config.yaml \
    --visualize \
    --output output/all_seals/
```

### 调整生成质量

```bash
# 更高质量（更多步数）
python scripts/inference.py \
    --checkpoint checkpoints/best_model.pt \
    --config config/train_config.yaml \
    --seal "子" \
    --steps 100 \
    --visualize

# 更快速度（更少步数）
python scripts/inference.py \
    --checkpoint checkpoints/best_model.pt \
    --config config/train_config.yaml \
    --seal "子" \
    --steps 25 \
    --visualize
```

---

## 系统集成

### 与机器人控制集成

#### 准备工作

1. 确保hand_pose_mapping系统已安装
2. 完成机器人校准
3. 连接机器人硬件（可选）

#### 运行集成系统

```bash
# 仅仿真模式
python scripts/integrated_system.py \
    --checkpoint checkpoints/best_model.pt \
    --config config/train_config.yaml \
    --simulation \
    --seal "子"

# 硬件+仿真
python scripts/integrated_system.py \
    --checkpoint checkpoints/best_model.pt \
    --config config/train_config.yaml \
    --hardware \
    --simulation \
    --seal "子"

# 执行忍术
python scripts/integrated_system.py \
    --checkpoint checkpoints/best_model.pt \
    --config config/train_config.yaml \
    --simulation \
    --jutsu "影分身之术" \
    --hold 2.0
```

### 交互模式

```bash
python scripts/integrated_system.py \
    --checkpoint checkpoints/best_model.pt \
    --config config/train_config.yaml \
    --simulation \
    --interactive
```

交互命令：
- `seal 子` - 执行单个手印
- `jutsu 影分身之术` - 执行忍术
- `sequence 子 丑 寅` - 执行自定义序列
- `list` - 列出所有手印和忍术
- `quit` - 退出

---

## 高级功能

### 模型评估

```bash
# 基础评估
python scripts/evaluate.py \
    --checkpoint checkpoints/best_model.pt \
    --config config/train_config.yaml \
    --data_dir data/naruto_hand_seals

# 完整评估（包括生成质量）
python scripts/evaluate.py \
    --checkpoint checkpoints/best_model.pt \
    --config config/train_config.yaml \
    --data_dir data/naruto_hand_seals \
    --eval_quality \
    --quality_samples 100 \
    --output evaluation_results.json
```

### 模型转换

```bash
# 导出为ONNX
python scripts/convert_model.py \
    --checkpoint checkpoints/best_model.pt \
    --config config/train_config.yaml \
    --onnx \
    --output_dir exported_models/

# 量化模型
python scripts/convert_model.py \
    --checkpoint checkpoints/best_model.pt \
    --config config/train_config.yaml \
    --quantize \
    --output_dir exported_models/

# 剪枝模型
python scripts/convert_model.py \
    --checkpoint checkpoints/best_model.pt \
    --config config/train_config.yaml \
    --prune \
    --prune_amount 0.3 \
    --output_dir exported_models/

# 性能基准测试
python scripts/convert_model.py \
    --checkpoint checkpoints/best_model.pt \
    --config config/train_config.yaml \
    --benchmark

# 全部转换
python scripts/convert_model.py \
    --checkpoint checkpoints/best_model.pt \
    --config config/train_config.yaml \
    --all \
    --output_dir exported_models/
```

### 可视化工具

```bash
# 使用可视化工具
python -c "
from utils.visualization import HandPoseVisualizer
import numpy as np

# 创建示例姿态
pose = np.random.randn(21, 3) * 50

# 可视化
visualizer = HandPoseVisualizer()
visualizer.plot_3d_pose(pose, title='Test Pose', show_labels=True)
"
```

### 运行测试

```bash
# 运行单元测试
python tests/test_models.py

# 使用pytest
pytest tests/ -v

# 测试覆盖率
pytest tests/ --cov=models --cov=utils
```

---

## 常见问题

### Q1: 训练时GPU内存不足

**解决方案**:
```yaml
# 在config/train_config.yaml中调整
training:
  batch_size: 8  # 减小batch size
```

或使用梯度累积：
```python
# 在train.py中添加
accumulation_steps = 4
```

### Q2: 生成的手印质量不好

**解决方案**:
1. 增加训练轮数
2. 收集更多高质量数据
3. 增加推理步数：`--steps 100`
4. 使用更好的文本编码器：`text_encoder_type: 'bert'`

### Q3: MediaPipe检测不到手部

**解决方案**:
1. 确保光照充足
2. 手部完整可见
3. 调整检测阈值：
   ```python
   min_detection_confidence=0.3  # 降低阈值
   ```

### Q4: 模型推理速度慢

**解决方案**:
1. 减少推理步数：`--steps 25`
2. 使用量化模型
3. 使用ONNX Runtime
4. 使用GPU

### Q5: 数据不足

**解决方案**:
1. 使用合成数据进行预训练
2. 应用数据增强
3. 使用预训练文本编码器
4. 从网络收集更多视频

### Q6: 如何添加新的手印

**步骤**:
1. 在`models/text_encoder.py`中添加手印名称
2. 收集该手印的训练数据
3. 重新训练模型

```python
# 在text_encoder.py中
SEAL_NAMES_ZH = [
    "子", "丑", "寅", "卯", "辰", "巳",
    "午", "未", "申", "酉", "戌", "亥",
    "新手印"  # 添加新手印
]
```

### Q7: 如何提高生成多样性

**解决方案**:
1. 在训练时增加数据增强
2. 调整扩散模型的噪声调度
3. 使用不同的随机种子生成

### Q8: 模型文件太大

**解决方案**:
```bash
# 量化模型
python scripts/convert_model.py \
    --checkpoint checkpoints/best_model.pt \
    --config config/train_config.yaml \
    --quantize

# 剪枝模型
python scripts/convert_model.py \
    --checkpoint checkpoints/best_model.pt \
    --config config/train_config.yaml \
    --prune \
    --prune_amount 0.5
```

---

## 性能优化建议

### 训练优化

1. **使用混合精度训练**
   ```python
   from torch.cuda.amp import autocast, GradScaler
   scaler = GradScaler()
   ```

2. **多GPU训练**
   ```bash
   python -m torch.distributed.launch \
       --nproc_per_node=2 \
       scripts/train.py --config config/train_config.yaml
   ```

3. **梯度累积**
   ```python
   accumulation_steps = 4
   loss = loss / accumulation_steps
   ```

### 推理优化

1. **批量推理**
   ```python
   # 一次生成多个手印
   seal_names = ["子", "丑", "寅"]
   poses = [model.generate(s) for s in seal_names]
   ```

2. **缓存常用手印**
   ```python
   # 预先生成并缓存
   cache = {}
   for seal in SEAL_NAMES_ZH:
       cache[seal] = model.generate(seal)
   ```

3. **使用ONNX Runtime**
   ```python
   import onnxruntime as ort
   session = ort.InferenceSession('model.onnx')
   ```

---

## 部署建议

### 本地部署

```bash
# 导出优化模型
python scripts/convert_model.py --all

# 使用优化模型
python scripts/inference.py \
    --checkpoint exported_models/model_quantized.pt \
    --config config/train_config.yaml
```

### 云端部署

1. **Docker容器化**
   ```dockerfile
   FROM pytorch/pytorch:2.0.0-cuda11.7-cudnn8-runtime
   COPY . /app
   WORKDIR /app
   RUN pip install -r requirements.txt
   CMD ["python", "scripts/integrated_system.py", "--interactive"]
   ```

2. **API服务**
   ```python
   from fastapi import FastAPI
   app = FastAPI()

   @app.post("/generate")
   def generate_seal(seal_name: str):
       pose = model.generate(seal_name)
       return {"pose": pose.tolist()}
   ```

---

## 资源链接

- **项目文档**: README.md
- **API文档**: 查看各模块的docstring
- **示例代码**: examples/usage_examples.py
- **测试代码**: tests/test_models.py
- **问题反馈**: 提交Issue

---

## 更新日志

### v1.0.0 (2026-01-18)
- ✅ 初始版本发布
- ✅ 完整的训练和推理流程
- ✅ 12个基础手印支持
- ✅ 机器人控制集成
- ✅ 完整文档和示例

---

**最后更新**: 2026-01-18
**版本**: 1.0.0
