# EfficientNet-B0 ImageNette 图像分类

使用 [timm](https://github.com/huggingface/pytorch-image-models) 库加载预训练的 EfficientNet-B0，在 [ImageNette](https://github.com/fastai/imagenette) 数据集上进行全参数微调。

## 环境要求

- Python 3.8+
- PyTorch 2.0+
- torchvision
- timm
- TensorBoard

一键安装依赖：

```bash
pip install torch torchvision timm tensorboard
```

## 数据集

ImageNette 是 ImageNet 的一个子集，包含 10 个易于区分的类别（如鱼、相机、链条锯等）。

数据集目录结构：

```
/home/ivi/zqx/ImageNette/
├── train/
│   ├── n01440764/   (鱼)
│   ├── n02102040/   (狗)
│   ├── ...
│   └── n03888257/   (雨伞)
└── val/
    ├── n01440764/
    ├── n02102040/
    ├── ...
    └── n03888257/
```

程序自动使用 `torchvision.datasets.ImageFolder` 加载，无需额外配置。

## 使用方法

### 训练

```bash
python train.py
```

训练会自动完成以下流程：
1. 加载预训练的 EfficientNet-B0
2. 执行 50 个 epoch 的全参数微调
3. 前 3 个 epoch 线性预热学习率，后 47 个 epoch 余弦退火
4. 自动保存验证集上最佳模型为 `best_model.pth`

### 查看训练曲线

```bash
tensorboard --logdir runs --port 6006 --bind_all
```

浏览器打开 `http://<服务器IP>:6006` 查看。

## 配置说明

所有超参数在 `train.py` 头部集中定义：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `data_dir` | `/home/ivi/zqx/ImageNette` | 数据集路径 |
| `batch_size` | 64 | 批次大小 |
| `num_epochs` | 50 | 总训练轮数 |
| `warmup_epochs` | 3 | 线性预热轮数 |
| `lr` | 1e-3 | 初始学习率 |
| `weight_decay` | 1e-2 | 权重衰减系数 |
| `num_workers` | 8 | 数据加载线程数 |

## 训练策略

### 学习率调度

采用 **Warmup + Cosine Annealing** 策略：
- 前 3 个 epoch 学习率从 0 线性上升至 `lr`（warmup）
- 后 47 个 epoch 按余弦曲线从 `lr` 衰减至 0

这种策略有助于训练初期稳定收敛，后期精细调优。

### AMP 混合精度训练

使用 PyTorch 的 `autocast` + `GradScaler` 进行自动混合精度训练：
- 前向传播使用 FP16，减少显存占用并加速计算
- 权重更新使用 FP32，保证精度
- GradScaler 自动防止 FP16 梯度下溢出

### 优化器

使用 **AdamW**（Adam with Decoupled Weight Decay）：
- 对权重衰减和梯度更新分别处理，正则化效果更好
- 适用于 Transformer、EfficientNet 等现代架构

### 数据增强

训练集：随机裁剪缩放（RandomResizedCrop）+ 随机水平翻转 + 归一化
验证集：缩放至 256 + 中心裁剪 224 + 归一化（无增强）

## 模型

使用 `timm.create_model("efficientnet_b0", pretrained=True)`：
- EfficientNet-B0 是 EfficientNet 系列中最小的模型
- 使用 NAS（神经架构搜索）设计的复合缩放结构
- 预训练权重在 ImageNet-1K 上训练得到
- 输出层已适配为 10 类（ImageNette）

## 输出文件

| 文件 | 说明 |
|------|------|
| `best_model.pth` | 验证集上准确率最高的模型权重 |
| `runs/` | TensorBoard 日志目录 |
| `train.py` | 训练脚本 |

## 推理示例

训练完成后加载模型进行预测：

```python
import torch
import timm
from PIL import Image
import torchvision.transforms as T

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = timm.create_model("efficientnet_b0", pretrained=False, num_classes=10)
model.load_state_dict(torch.load("best_model.pth"))
model.to(device).eval()

transform = T.Compose([
    T.Resize(256),
    T.CenterCrop(224),
    T.ToTensor(),
    T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])

img = Image.open("path/to/image.jpg")
input_tensor = transform(img).unsqueeze(0).to(device)

with torch.no_grad():
    output = model(input_tensor)
    pred = output.argmax(1).item()

print(f"Predicted class index: {pred}")
```
