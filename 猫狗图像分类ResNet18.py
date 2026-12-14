import torch
import torch.nn as nn
import torchvision.models as models
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# 自动选择设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"当前使用设备: {device}")

# ========== 1. 数据加载 ==========
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

train_dataset = datasets.ImageFolder('./cat_dog_data/train', transform=transform)
test_dataset = datasets.ImageFolder('./cat_dog_data/test', transform=transform)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

# ========== 2. 构建迁移学习模型 ==========
resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

# 冻结主干网络
for param in resnet.parameters():
    param.requires_grad = False

# 修改最后一层适配二分类
in_features = resnet.fc.in_features
resnet.fc = nn.Linear(in_features, 2)
resnet = resnet.to(device)

# ========== 3. 训练配置 ==========
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(resnet.fc.parameters(), lr=1e-3)

# ========== 4. 训练循环（含训练/测试准确率）==========
num_epochs = 10
for epoch in range(num_epochs):
    # ---------- 训练阶段 ----------
    resnet.train()
    running_loss = 0.0
    train_correct = 0
    train_total = 0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        outputs = resnet(images)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

        # 统计训练集正确数
        _, predicted = torch.max(outputs, 1)
        train_total += labels.size(0)
        train_correct += (predicted == labels).sum().item()

    train_acc = 100.0 * train_correct / train_total
    avg_loss = running_loss / len(train_loader)

    # ---------- 测试阶段 ----------
    resnet.eval()
    test_correct = 0
    test_total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = resnet(images)

            _, predicted = torch.max(outputs, 1)
            test_total += labels.size(0)
            test_correct += (predicted == labels).sum().item()

    test_acc = 100.0 * test_correct / test_total

    # ---------- 打印结果 ----------
    print(f"Epoch [{epoch + 1}/{num_epochs}] | "
          f"Loss: {avg_loss:.4f} | "
          f"Train Acc: {train_acc:.2f}% | "
          f"Test Acc: {test_acc:.2f}%")