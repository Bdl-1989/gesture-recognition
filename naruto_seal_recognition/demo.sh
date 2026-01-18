#!/bin/bash
# 火影手印识别系统 - 完整演示脚本

echo "=========================================="
echo "火影手印识别系统 - 完整演示"
echo "=========================================="
echo ""

# 检查Python环境
echo "[1/7] 检查Python环境..."
python --version
if [ $? -ne 0 ]; then
    echo "错误: Python未安装"
    exit 1
fi
echo "✓ Python环境正常"
echo ""

# 检查依赖
echo "[2/7] 检查依赖..."
python -c "import torch; print(f'PyTorch: {torch.__version__}')" 2>/dev/null
if [ $? -ne 0 ]; then
    echo "警告: PyTorch未安装，正在安装依赖..."
    pip install -r requirements.txt
fi
echo "✓ 依赖检查完成"
echo ""

# 生成合成数据
echo "[3/7] 生成合成数据..."
python scripts/generate_synthetic_data.py \
    --output data/naruto_hand_seals/extracted_poses \
    --num_samples 50 \
    --noise_std 2.0
echo "✓ 数据生成完成"
echo ""

# 快速训练（演示用）
echo "[4/7] 快速训练模型（演示用，仅10轮）..."
echo "注意: 这是快速演示，实际使用请训练更多轮次"

# 创建演示配置
cat > config/demo_config.yaml << EOF
model:
  text_encoder_type: 'simple'
  pose_dim: 63
  condition_dim: 512
  timesteps: 100
  hidden_dim: 256
  num_layers: 2

data:
  data_dir: '../data/naruto_hand_seals'
  num_workers: 0
  augment: true
  normalize: true

training:
  batch_size: 8
  epochs: 10
  learning_rate: 1e-4
  min_lr: 1e-6
  optimizer: 'adamw'
  beta1: 0.9
  beta2: 0.999
  weight_decay: 0.01
  grad_clip: 1.0
  scheduler: 'cosine'
  use_perceptual_loss: false
  use_physical_loss: false
  checkpoint_dir: '../checkpoints'
  save_every: 5

logging:
  use_wandb: false
  project_name: 'naruto-hand-seals-demo'
  run_name: 'quick-demo'

inference:
  num_inference_steps: 25
  device: 'cpu'
EOF

python scripts/train.py --config config/demo_config.yaml
echo "✓ 训练完成"
echo ""

# 生成手印
echo "[5/7] 生成手印姿态..."
python scripts/inference.py \
    --checkpoint checkpoints/best_model.pt \
    --config config/demo_config.yaml \
    --seal "子" \
    --steps 25 \
    --visualize \
    --output output/demo/
echo "✓ 手印生成完成"
echo ""

# 生成序列
echo "[6/7] 生成忍术序列..."
python scripts/inference.py \
    --checkpoint checkpoints/best_model.pt \
    --config config/demo_config.yaml \
    --jutsu "影分身之术" \
    --steps 25 \
    --visualize \
    --output output/demo/
echo "✓ 序列生成完成"
echo ""

# 运行示例
echo "[7/7] 运行使用示例..."
echo "注意: 这将打开交互式示例，按Ctrl+C退出"
python examples/usage_examples.py
echo ""

echo "=========================================="
echo "演示完成！"
echo "=========================================="
echo ""
echo "生成的文件位于:"
echo "  - 数据: data/naruto_hand_seals/extracted_poses/"
echo "  - 模型: checkpoints/best_model.pt"
echo "  - 输出: output/demo/"
echo ""
echo "下一步:"
echo "  1. 查看生成的可视化: output/demo/"
echo "  2. 运行交互系统: python scripts/integrated_system.py --interactive"
echo "  3. 评估模型: python scripts/evaluate.py"
echo "  4. 查看文档: README.md, USAGE_GUIDE.md"
echo ""
