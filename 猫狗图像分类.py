# 1 数据加载与预处理代码
# 导入所需库
import torch
import torchvision
from torchvision import transforms, datasets
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

# ===================== 1. 设备选择 =====================
# 优先使用GPU，无GPU使用CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("本次训练设备：",device)

# ===================== 2. 数据预处理与增强 =====================
# 训练集：带数据增强
train_transform = transforms.Compose([
    transforms.Resize((128,128)),       # 统一图像尺寸
    transforms.RandomHorizontalFlip(),  # 随机水平翻转，数据增强
    transforms.ToTensor(),              # 转为张量、归一化0-1
    transforms.Normalize(mean=[0.485,0.456,0.406],
                         std=[0.229,0.224,0.225]) # 标准化
])

# 验证集/测试集：不需要随机增强，保证结果稳定
val_test_transform = transforms.Compose([
    transforms.Resize((128,128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406],std=[0.229,0.224,0.225])
])

# ===================== 3. 读取数据集 =====================
# 自动根据文件夹分类读取数据
train_dataset = datasets.ImageFolder("./cat_dog_data/train", transform=train_transform)
val_dataset = datasets.ImageFolder("./cat_dog_data/val", transform=val_test_transform)

# 批量加载器：batch_size=32，每次读32张图；shuffle打乱训练集
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=0)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=0)

# ===================== 4. 输出数据集信息 =====================
print("训练集总样本数：",len(train_dataset))
print("验证集总样本数：",len(val_dataset))
print("类别映射关系：",train_dataset.class_to_idx)
# 输出结果应为 {'cat':0, 'dog':1}



# 2 自定义CNN模型搭建代码
import torch.nn as nn

# 自定义猫狗分类CNN网络
class CatDogCNN(nn.Module):
    def __init__(self):
        super(CatDogCNN,self).__init__()
        # 特征提取层：堆叠卷积、BN、激活、池化
        self.features = nn.Sequential(
            # 第1卷积块
            nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # 第2卷积块
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2,2),

            # 第3卷积块
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2,2)
        )
        # 随机失活层，防止过拟合
        self.dropout = nn.Dropout(0.5)
        # 分类层
        self.classifier = nn.Sequential(
            nn.Linear(128 * 16 * 16, 512),
            nn.ReLU(),
            nn.Linear(512, 2) # 最终输出2类
        )

    # 前向传播过程
    def forward(self, x):
        x = self.features(x)      # 特征提取
        x = torch.flatten(x,1)    # 展平为一维向量
        x = self.dropout(x)       # 随机失活
        x = self.classifier(x)    # 分类输出
        return x

# 初始化模型并迁移到设备
model = CatDogCNN().to(device)
print("网络模型结构搭建完成！")



#3 模型训练、验证、绘图完整代码
# ===================== 1. 损失函数与优化器 =====================
criterion = nn.CrossEntropyLoss()       # 二分类交叉熵损失
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3) # 学习率0.001

# ===================== 2. 超参数设置 =====================
EPOCHS = 15  # 迭代轮数
train_loss_record = [] # 保存每轮训练损失
val_acc_record = []    # 保存每轮验证准确率

# ===================== 3. 训练循环 =====================
for epoch in range(EPOCHS):
    # ---------- 训练阶段 ----------
    model.train() # 开启训练模式（启用Dropout、BN）
    total_train_loss = 0.0

    for batch_img, batch_label in train_loader:
        # 数据迁移到GPU/CPU
        batch_img = batch_img.to(device)
        batch_label = batch_label.to(device)

        optimizer.zero_grad()       # 清空梯度
        output = model(batch_img)   # 前向传播
        loss = criterion(output, batch_label) # 计算损失
        loss.backward()             # 反向传播
        optimizer.step()           # 参数更新

        total_train_loss += loss.item()

    # 计算本轮平均训练损失
    avg_loss = total_train_loss / len(train_loader)
    train_loss_record.append(avg_loss)

    # ---------- 验证阶段 ----------
    model.eval() # 开启评估模式（关闭Dropout）
    correct_num = 0
    total_num = 0

    # 关闭梯度计算，节省显存与速度
    with torch.no_grad():
        for batch_img, batch_label in val_loader:
            batch_img = batch_img.to(device)
            batch_label = batch_label.to(device)
            output = model(batch_img)
            _, pred = torch.max(output, dim=1) # 取概率最大类别
            total_num += batch_label.size(0)
            correct_num += (pred == batch_label).sum().item()

    val_acc = correct_num / total_num
    val_acc_record.append(val_acc)

    # 打印本轮结果
    print(f"【第{epoch+1:2d}轮】训练损失：{avg_loss:.4f} | 验证准确率：{val_acc:.4f}")

# ===================== 4. 绘制训练曲线 =====================
plt.rcParams["font.family"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

plt.figure(figsize=(12,5))
# 损失曲线
plt.subplot(1,2,1)
plt.plot(train_loss_record, color="red", label="训练损失")
plt.xlabel("迭代轮数")
plt.ylabel("损失值")
plt.title("训练损失变化曲线")
plt.legend()

# 准确率曲线
plt.subplot(1,2,2)
plt.plot(val_acc_record, color="blue", label="验证准确率")
plt.xlabel("迭代轮数")
plt.ylabel("准确率")
plt.title("验证集准确率变化曲线")
plt.legend()
plt.tight_layout()
plt.show()