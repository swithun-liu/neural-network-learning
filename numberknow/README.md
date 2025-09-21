# 神经网络学习项目

一个简单的神经网络学习项目，用于识别手写数字（MNIST数据集）。

## 项目结构

```
neural-network-learning/
├── src/                 # 源代码
│   ├── data_loader.py  # 数据加载和预处理
│   ├── model.py        # 神经网络模型定义
│   ├── train.py        # 模型训练
│   └── predict.py      # 模型预测和测试
├── data/               # 数据目录
├── models/             # 保存训练好的模型
├── notebooks/          # Jupyter笔记本
└── venv/              # Python虚拟环境
```

## 安装依赖

1. 创建虚拟环境（已自动创建）：
```bash
python3 -m venv venv
```

2. 激活虚拟环境：
```bash
source venv/bin/activate
```

3. 安装依赖（已自动安装）：
```bash
pip install tensorflow matplotlib numpy
```

## 使用方法

### 1. 激活虚拟环境
```bash
source venv/bin/activate
```

### 2. 训练模型
```bash
cd src
python train.py
```

### 3. 测试模型
```bash
python predict.py
```

### 4. 交互式预测
运行 `predict.py` 后选择交互模式，可以输入测试样本索引进行预测。

## 模型架构

- **简单全连接神经网络**: 128 → 64 → 10
- 使用 ReLU 激活函数
- 使用 Dropout 防止过拟合
- 输出层使用 Softmax 激活函数

## 数据集

使用 MNIST 手写数字数据集：
- 60,000 张训练图片
- 10,000 张测试图片
- 28x28 像素灰度图
- 0-9 十个数字类别

## 预期性能

经过20个epoch的训练，预期可以达到：
- 训练准确率: ~98%
- 测试准确率: ~97%

## 学习要点

1. **数据预处理**: 归一化、reshape、one-hot编码
2. **模型构建**: 全连接层、激活函数、Dropout
3. **训练过程**: 损失函数、优化器、回调函数
4. **评估指标**: 准确率、损失曲线
5. **模型保存和加载**: 保存最佳模型

## 下一步学习

1. 尝试卷积神经网络（CNN）
2. 调整超参数（学习率、批次大小等）
3. 添加数据增强
4. 尝试不同的优化器
5. 实现自定义回调函数