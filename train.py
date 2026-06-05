"""
EfficientNet-B0 图像分类训练脚本
===============================
使用 timm 库加载预训练的 EfficientNet-B0，在 ImageNette 数据集上
进行全参数微调。支持 AMP 混合精度训练、TensorBoard 可视化、
warmup + 余弦退火学习率调度。
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import torchvision.transforms as T
from torchvision.datasets import ImageFolder
from torch.amp import autocast, GradScaler
import timm
import math
import os

# ============================================================
# 1. 运行环境配置
# ============================================================

# 根据 CUDA 是否可用自动选择设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ============================================================
# 2. 超参数设置
# ============================================================

data_dir = "/home/ivi/zqx/ImageNette"  # 数据集根目录（含 train/ 和 val/）
batch_size = 64                         # 批次大小
num_epochs = 50                         # 总训练轮数
warmup_epochs = 3                       # 线性预热轮数
num_workers = 8                         # 数据加载线程数
lr = 1e-3                               # 初始学习率
weight_decay = 1e-2                     # AdamW 权重衰减系数

# ============================================================
# 3. 数据增强与预处理
# ============================================================

# ImageNet 标准化参数（EfficientNet 预训练权重使用）
TRAIN_MEAN = (0.485, 0.456, 0.406)
TRAIN_STD = (0.229, 0.224, 0.225)

# 训练集：随机裁剪缩放 + 水平翻转 + 归一化
train_transform = T.Compose([
    T.RandomResizedCrop(224),
    T.RandomHorizontalFlip(),
    T.ToTensor(),
    T.Normalize(TRAIN_MEAN, TRAIN_STD),
])

# 验证集：缩放 + 中心裁剪 + 归一化（无数据增强）
val_transform = T.Compose([
    T.Resize(256),
    T.CenterCrop(224),
    T.ToTensor(),
    T.Normalize(TRAIN_MEAN, TRAIN_STD),
])

# ============================================================
# 4. 数据集与 DataLoader
# ============================================================

# ImageFolder 要求目录结构为：root/train/<class>/<image> 和 root/val/<class>/<image>
train_dataset = ImageFolder(os.path.join(data_dir, "train"), transform=train_transform)
val_dataset = ImageFolder(os.path.join(data_dir, "val"), transform=val_transform)

train_loader = DataLoader(
    train_dataset,
    batch_size=batch_size,
    shuffle=True,              # 训练集打乱
    num_workers=num_workers,
    pin_memory=True,           # 加速 GPU 数据传输
    drop_last=True,            # 丢弃最后一个不完整的 batch
)

val_loader = DataLoader(
    val_dataset,
    batch_size=batch_size,
    shuffle=False,              # 验证集不打乱
    num_workers=num_workers,
    pin_memory=True,
)

# ============================================================
# 5. 模型构建
# ============================================================

# timm.create_model 加载预训练的 EfficientNet-B0，ImageNette 有 10 个类别
model = timm.create_model("efficientnet_b0", pretrained=True, num_classes=10)
model.to(device)

print(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")

# ============================================================
# 6. 优化器、损失函数与学习率调度
# ============================================================

optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
criterion = nn.CrossEntropyLoss()

# 计算总的迭代步数和预热步数（用于逐 step 调度）
total_steps = len(train_loader) * num_epochs
warmup_steps = len(train_loader) * warmup_epochs

def lr_lambda(current_step):
    """
    自定义学习率调度函数：
    - current_step < warmup_steps: 线性预热，从 0 上升至 1
    - 之后: 余弦退火，从峰值衰减至 0
    """
    if current_step < warmup_steps:
        return float(current_step) / float(max(1, warmup_steps))
    progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

# ============================================================
# 7. AMP（混合精度训练）与 TensorBoard
# ============================================================

# GradScaler 防止 FP16 梯度下溢出
scaler = GradScaler("cuda")
# TensorBoard 日志记录
writer = SummaryWriter(log_dir="runs/efficientnet_b0_imagenette")

# ============================================================
# 8. 训练循环
# ============================================================

best_acc = 0.0       # 记录最佳验证准确率
global_step = 0      # 全局步数计数器

for epoch in range(num_epochs):
    # -------- 训练阶段 --------
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:
        images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)

        optimizer.zero_grad()

        # 混合精度上下文：FP16 前向 + FP32 权重更新
        with autocast(device_type="cuda"):
            outputs = model(images)
            loss = criterion(outputs, labels)

        # 反向传播（scaler 管理 FP16 梯度缩放）
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        # 更新学习率
        scheduler.step()

        # 统计
        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

        # 每 50 步记录一次 loss 和 lr 到 TensorBoard
        if global_step % 50 == 0:
            writer.add_scalar("Train/Loss", loss.item(), global_step)
            writer.add_scalar("Train/LR", optimizer.param_groups[0]["lr"], global_step)

        global_step += 1

    # 计算并打印 epoch 平均训练指标
    train_loss = running_loss / total
    train_acc = 100.0 * correct / total
    print(f"Epoch [{epoch+1}/{num_epochs}] Train Loss: {train_loss:.4f}, Acc: {train_acc:.2f}%")
    writer.add_scalar("Train/Epoch_Loss", train_loss, epoch)
    writer.add_scalar("Train/Epoch_Acc", train_acc, epoch)

    # -------- 验证阶段 --------
    model.eval()
    val_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)

            with autocast(device_type="cuda"):
                outputs = model(images)
                loss = criterion(outputs, labels)

            val_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    # 计算并打印 epoch 平均验证指标
    val_loss = val_loss / total
    val_acc = 100.0 * correct / total
    print(f"Epoch [{epoch+1}/{num_epochs}] Val Loss: {val_loss:.4f}, Acc: {val_acc:.2f}%")
    writer.add_scalar("Val/Loss", val_loss, epoch)
    writer.add_scalar("Val/Acc", val_acc, epoch)

    # 保存最佳模型
    if val_acc > best_acc:
        best_acc = val_acc
        torch.save(model.state_dict(), "best_model.pth")
        print(f"Best model saved with acc: {best_acc:.2f}%")

# ============================================================
# 9. 训练完成
# ============================================================

writer.close()
print(f"Training completed. Best val acc: {best_acc:.2f}%")
