# 图像到图像生成实验 - Pix2Pix实现

基于Pix2Pix (Conditional GAN) 的图像到图像转换项目，实现从Cityscapes语义标签图生成真实街景照片。

## 项目结构

```
.
├── config.py              # 配置文件
├── dataset.py             # 数据集加载和处理
├── train.py               # 训练脚本
├── test.py                # 测试/评估脚本
├── models/
│   ├── __init__.py
│   └── pix2pix.py         # Generator和Discriminator模型定义
├── utils/
│   ├── __init__.py
│   ├── metrics.py         # 评估指标计算 (PSNR, SSIM, MAE, FID)
│   └── visualization.py   # 可视化工具
├── requirements.txt       # Python依赖
├── cityscapes/           # 数据集目录
│   ├── train/            # 训练集
│   └── val/              # 验证集
├── checkpoints/          # 模型检查点 (训练后生成)
├── results/              # 结果输出目录 (训练后生成)
│   ├── samples/          # 生成样例图像
│   ├── training_curves.png
│   ├── metrics_curves.png
│   └── training_history.json
└── README.md
```

## 环境要求

- Python ≥ 3.8
- PyTorch ≥ 1.12.0
- CUDA ≥ 11.3 (GPU训练推荐)

## 安装依赖

```bash
pip install -r requirements.txt
```

## 数据集

数据集格式：每张图片是左右拼接的图像，左侧为真实街景照片，右侧为语义标签图。

数据集应放置在 `cityscapes/` 目录下：
```
cityscapes/
├── train/  # 训练集图像 (2975张)
└── val/    # 验证集图像 (500张)
```

## 使用方法

### 1. 配置参数

在 `config.py` 中可以调整以下参数：

- `BATCH_SIZE`: 批次大小（默认：4）
- `NUM_EPOCHS`: 训练轮数（默认：200）
- `LEARNING_RATE_G/D`: 生成器和判别器的学习率（默认：0.0002）
- `LAMBDA_L1`: L1损失的权重（默认：100.0）
- `IMAGE_SIZE`: 图像大小（默认：256）
- `EVAL_INTERVAL`: 评估间隔（每N个epoch评估一次，默认：10）
- `SAVE_INTERVAL`: 保存间隔（每N个epoch保存一次，默认：10）

### 2. 训练模型

```bash
python train.py
```

训练过程中会：
- 自动保存检查点到 `checkpoints/` 目录
- 每个评估间隔在验证集上计算指标并保存三联图到 `results/samples/validation/`
- 保存训练曲线和指标曲线到 `results/`

训练日志示例：
```
Epoch 1/200
G_loss: 2.3456, D_loss: 0.8923, G_gan: 1.2345, G_l1: 1.1111

Validating...
Validation Metrics:
  PSNR: 18.4567
  SSIM: 0.6234
  MAE:  0.1234
  FID:  45.6789
```

### 3. 测试/评估模型

使用训练好的检查点进行评估：

```bash
python test.py --checkpoint checkpoints/checkpoint_epoch_0200.pth --mode val --max_samples 500
```

参数说明：
- `--checkpoint`: 模型检查点路径（必需）
- `--mode`: 数据集模式 ('val' 或 'train')，默认：'val'
- `--output_dir`: 输出目录，默认：`results/test_epoch_<epoch>`
- `--max_samples`: 最大评估样本数，默认：500
- `--generate_only`: 仅生成样本，不计算指标

### 4. 仅生成样例图像

```bash
python test.py --checkpoint checkpoints/checkpoint_epoch_0200.pth --generate_only --max_samples 50
```

## 模型架构

### Generator (U-Net)
- 编码器-解码器架构，带跳跃连接
- 输入：语义标签图 (256×256×3)
- 输出：生成的照片 (256×256×3)
- 使用 Tanh 激活函数，输出范围 [-1, 1]

### Discriminator (PatchGAN)
- 70×70 PatchGAN架构
- 输入：拼接的标签图和照片
- 输出：30×30的真假判别图
- 使用 Sigmoid 激活函数

## 损失函数

总生成器损失：
```
L_G = L_GAN + λ_L1 * L_L1
```

其中：
- `L_GAN`: 对抗损失（Generator试图欺骗Discriminator）
- `L_L1`: L1像素损失（确保生成图像与真实图像相似）
- `λ_L1 = 100.0`: L1损失权重

判别器损失：
```
L_D = 0.5 * (L_D_real + L_D_fake)
```

## 评估指标

- **PSNR** (Peak Signal-to-Noise Ratio): 峰值信噪比，衡量像素误差（越高越好）
- **SSIM** (Structural Similarity Index): 结构相似性，衡量结构一致性（越高越好，范围0-1）
- **MAE** (Mean Absolute Error): 平均绝对误差，衡量像素级偏差（越低越好）
- **FID** (Fréchet Inception Distance): 感知质量指标，衡量生成分布与真实分布的距离（越低越好）

## 结果输出

训练和测试后，结果保存在 `results/` 目录：

1. **三联图** (`results/samples/`): Label | Generated | Ground Truth
2. **训练曲线** (`results/training_curves.png`): 损失函数曲线
3. **指标曲线** (`results/metrics_curves.png`): PSNR, SSIM, MAE, FID曲线
4. **评估结果** (`results/test_*/metrics.json`): 详细的指标数值

## 实验建议

1. **初始训练**：使用默认参数开始训练，观察前几个epoch的结果
2. **参数调整**：
   - 如果生成图像模糊，可增加 `LAMBDA_L1` 权重
   - 如果训练不稳定，可降低学习率
   - 根据GPU内存调整 `BATCH_SIZE`
3. **损失函数实验**：
   - 尝试不同的 L1 权重（50, 100, 200）
   - 可以添加 Perceptual Loss 或 Feature Matching Loss
4. **模型对比**：
   - 可以尝试不同的架构（如修改 ngf/ndf）
   - 对比不同损失函数的组合效果

## 常见问题

**Q: 训练时显存不足怎么办？**
A: 减小 `BATCH_SIZE` 或 `IMAGE_SIZE`

**Q: 如何继续训练？**
A: 训练脚本会自动从 `checkpoints/latest.pth` 恢复训练

**Q: FID计算报错？**
A: FID需要下载Inception模型，首次运行可能较慢。如果出错，可以注释掉FID计算或使用更专业的FID库（如clean-fid）

**Q: 生成的图像质量不佳？**
A: 
- 增加训练轮数
- 调整损失权重
- 检查数据预处理是否正确
- 尝试数据增强策略

## 参考论文

- **Pix2Pix**: Isola, P., et al. "Image-to-image translation with conditional adversarial networks." CVPR 2017.
- **Cityscapes Dataset**: Cordts, M., et al. "The Cityscapes Dataset for Semantic Urban Scene Understanding." CVPR 2016.

## 许可证

本项目仅供学习和研究使用。

## 联系方式

如有问题，请联系：guangyu.ryan@yahoo.com

