# 猫狗分类-基于 PyTorch 的猫狗图像二分类系统

一个可直接运行的 PyTorch 猫狗图像二分类实验。提供两种模型实现：从零训练的 CNN（`猫狗图像分类.py`）与基于预训练 ResNet18 的迁移学习（`猫狗图像分类ResNet18.py`）。

## 目录结构

| 路径 | 说明 |
|---|---|
| `猫狗图像分类.py` | 从零搭建 CNN，含数据增强、训练与测试 |
| `猫狗图像分类ResNet18.py` | 基于 torchvision 预训练 ResNet18 的迁移学习实现 |
| `cat_dog_data/` | 数据集，按 `train/` `val/` `test/` 分目录，每类各含 cat/dog 两个子目录 |
| `cat_dog_data/classes.txt` | 类别名称（cat、dog） |
| `cat_dog_data/{train,val,test}.txt` | 对应划分的图片清单 |
| `2-猫狗图像分类-实验指导书.docx` | 实验指导书 |

## 数据集

共 640 张图片：训练集 428 张（cat/dog 各 214）、验证集 104 张（各 52）、测试集 108 张（各 54）。

## 运行环境

- Python 3.x
- PyTorch、torchvision、matplotlib
- 有 GPU 时自动使用 CUDA，否则使用 CPU

## 运行

```bash
python 猫狗图像分类.py            # CNN 从零训练
python 猫狗图像分类ResNet18.py     # ResNet18 迁移学习
```

数据路径在脚本中通过 `./cat_dog_data/train` 等相对路径引用，请在项目根目录运行。
