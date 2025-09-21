import tensorflow as tf
from tensorflow.keras import layers, models

def create_simple_nn(input_shape=(784,), num_classes=10):
    """创建简单的全连接神经网络"""
    # models.sequential 是keras中构建模型最简单的方式，它允许你按顺序堆叠层
    model = models.Sequential([
        # layers.dense 是全连接层（或称密集层）。每个输入节点都与该层的所有输出节点相连。
        # 128: 该层有128个神经元（或称单元）。
        # activation='relu': 使用relu（rectified linear unit）激活函数。它将所有负值变为0，正值保持不变。
        #                    这是深度学习中最常用的激活函数之一，因为它有助于解决梯度消失问题。
        # input_shape=input_shape: 告诉模型输入的形状是什么 (这里是784个像素点)。只有第一层需要指定。
        layers.Dense(128, activation='relu', input_shape=input_shape),
        
        # layers.dropout(0.2): dropout是一种正则化技术。
        #                      在训练过程中，它随机地“关闭”20%的神经元。
        #                      这有助于防止模型过拟合（即模型在训练数据上表现很好，但在新数据上表现很差）。
        layers.Dropout(0.2),
        
        layers.Dense(64, activation='relu'), # 第二个全连接层，有64个神经元
        layers.Dropout(0.2),
        
        # 最后一个全连接层，神经元数量等于类别数 (10)。
        # activation='softmax': softmax激活函数。它将输出转换为概率分布，所有输出值的和为1。
        #                       每个输出值代表输入属于该类别的概率。
        layers.Dense(num_classes, activation='softmax')
    ])
    
    return model

def create_cnn_model(input_shape=(28, 28, 1), num_classes=10):
    """创建卷积神经网络（可选）"""
    # 卷积神经网络 (CNN) 更适合处理图像数据，因为它能自动学习图像中的空间特征。
    model = models.Sequential([
        # layers.Conv2D(32, (3, 3), activation='relu', input_shape=input_shape): 卷积层。
        # 32: 卷积核（或滤波器）的数量。每个卷积核会学习检测不同的特征（如边缘、纹理）。
        # (3, 3): 卷积核的大小。
        # input_shape=(28, 28, 1): 对于CNN，输入需要是二维图像加上通道数。
        #                         MNIST是灰度图，所以通道数是1。如果是彩色图 (RGB)，通道数是3。
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
        
        # layers.MaxPooling2D((2, 2)): 最大池化层。
        # 它通过在2x2的窗口中取最大值来降低特征图的维度，减少计算量，并使模型对图像的微小位移具有鲁棒性。
        layers.MaxPooling2D((2, 2)),
        
        layers.Conv2D(64, (3, 3), activation='relu'), # 第二个卷积层
        layers.MaxPooling2D((2, 2)),
        
        layers.Conv2D(64, (3, 3), activation='relu'), # 第三个卷积层
        
        # layers.Flatten(): 在将卷积层的输出连接到全连接层之前，需要将多维的特征图展平为一维向量。
        layers.Flatten(),
        
        layers.Dense(64, activation='relu'), # 全连接层
        layers.Dropout(0.5), # 同样使用Dropout防止过拟合
        
        layers.Dense(num_classes, activation='softmax') # 输出层
    ])
    
    return model

def compile_model(model, learning_rate=0.001):
    """编译模型"""
    # 编译模型是配置学习过程的最后一步。
    model.compile(
        # optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate): 优化器。
        # 优化器负责根据损失函数的结果调整模型内部的权重，以最小化损失。Adam是一种非常流行的优化器。
        # learning_rate: 学习率，决定了每次权重更新的幅度。
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        
        # loss='categorical_crossentropy': 损失函数。
        # 损失函数衡量模型预测结果与真实标签之间的差异。
        # 对于多类别分类问题，当标签是one-hot编码时，通常使用分类交叉熵。
        loss='categorical_crossentropy',
        
        # metrics=['accuracy']: 评估指标。
        # 在训练和测试过程中，除了损失，我们还想知道模型的准确率。
        metrics=['accuracy']
    )
    return model

if __name__ == "__main__":
    # 测试模型创建和编译
    model = create_simple_nn() # 创建一个简单全连接模型
    model = compile_model(model) # 编译模型
    model.summary() # 打印模型摘要，显示每层的结构、输出形状和参数数量




# 神经网络 (Neural Network)： 受到生物大脑启发的计算模型，由相互连接的“神经元”（或节点）组成，分层排列。
# 全连接层 (Dense/Fully Connected Layer)： 每一层的每个神经元都与前一层的所有神经元相连。
# 激活函数 (Activation Function)： 引入非线性，使神经网络能够学习更复杂的模式。
# ReLU (Rectified Linear Unit)： max(0, x)，计算效率高且有效。
# Softmax： 将输出转换为概率分布，常用于多分类问题的最后一层。
# Dropout 层： 一种正则化技术，随机“关闭”一部分神经元，防止过拟合。
# 卷积神经网络 (CNN)： 特别适用于处理图像数据的神经网络。
# 卷积层 (Conv2D)： 通过卷积核（滤波器）扫描图像，自动提取特征（如边缘、纹理等）。
# 池化层 (MaxPooling2D)： 降低特征图的空间维度，减少计算量，并使模型对输入的小变化具有鲁棒性。
# 展平层 (Flatten)： 将多维特征图转换为一维向量，以便输入到全连接层。
# 模型编译 (Compile)： 在训练模型之前，需要定义模型的学习过程：
# 优化器 (Optimizer)： 指导模型如何通过调整权重来减少损失。
# Adam： 一种自适应学习率优化器，通常表现良好。
# 损失函数 (Loss Function)： 衡量模型预测与真实值之间的差距。
# 分类交叉熵 (Categorical Crossentropy)： 常用于多分类问题，当标签是 one-hot 编码时。
# 评估指标 (Metrics)： 衡量模型性能的指标，如准确率 (accuracy)。
# model.summary()： 打印模型结构概述，包括每层的名称、输出形状、参数数量等，非常有助于理解模型结构。