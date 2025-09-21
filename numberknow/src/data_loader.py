# 文件名: data_loader.py

import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

# --------------------------------------------------------------------------------
# 函数定义部分 (这部分和你的原始代码基本一致)
# --------------------------------------------------------------------------------

def load_mnist_data():
    """加载并预处理MNIST手写数字数据集"""
    # 这一行从Keras内置数据集中加载MNIST数据
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    
    # --- 数据预处理 ---
    
    # 1. 展平 (Reshape): 将28x28的灰度图像展平为784个像素点的一维向量
    # 2. 类型转换 (astype): 将数据类型转换为浮点数
    # 3. 归一化 (Normalize): 将像素值从0-255缩放到0-1
    x_train_processed = x_train.reshape(-1, 28*28).astype('float32') / 255.0
    x_test_processed = x_test.reshape(-1, 28*28).astype('float32') / 255.0
    
    # 4. One-Hot编码: 将标签转换为one-hot编码
    y_train_processed = tf.keras.utils.to_categorical(y_train, 10)
    y_test_processed = tf.keras.utils.to_categorical(y_test, 10)
    
    return (x_train_processed, y_train_processed), (x_test_processed, y_test_processed)

# --- ✨ 新增的“文本可视化”函数 ---
def visualize_array_as_text(image_array):
    """将一个28x28的数组用字符在控制台里打印出来，模拟图像"""
    print("+" + "-" * 28 + "+") # 打印上边框
    for row in image_array:
        print("|", end="") # 打印左边框
        for pixel_value in row:
            if pixel_value == 0:
                print(" ", end="") # 0 (黑色) -> 空格
            elif pixel_value < 50:
                print(".", end="") # 较暗 -> .
            elif pixel_value < 150:
                print("*", end="") # 中等亮度 -> *
            else:
                print("#", end="") # 亮 -> #
        print("|") # 打印右边框
    print("+" + "-" * 28 + "+") # 打印下边框

def visualize_sample_images(x_data, y_data, num_samples=5):
    """可视化样本图片"""
    plt.figure(figsize=(10, 2))
    for i in range(num_samples):
        plt.subplot(1, num_samples, i + 1)
        # 注意：这里我们假设传入的y_data是one-hot编码的，所以用np.argmax取回原始数字
        plt.imshow(x_data[i].reshape(28, 28), cmap='gray')
        plt.title(f'Label: {np.argmax(y_data[i])}')
        plt.axis('off')
    plt.show()

# --------------------------------------------------------------------------------
# 主程序入口 (这里是核心改动，一个详细的“数据侦探”脚本)
# --------------------------------------------------------------------------------

if __name__ == "__main__":
    
    # --- 步骤 1: 加载最最原始的数据，不做任何处理 ---
    print("🕵️  第一步: 加载原始数据，看看它到底是什么...")
    (raw_x_train, raw_y_train), _ = tf.keras.datasets.mnist.load_data()
    print("原始数据加载完成！\n")

    # --- 步骤 2: 检查原始数据的 “三围” 和 “内在” ---
    print("🔬 第二步: 深入检查第一条训练数据 (索引为0的数据)\n")
    
    # 获取第一条数据
    first_image_raw = raw_x_train[0]
    first_label_raw = raw_y_train[0]

    print(f"原始图片(raw_x_train[0])的形状 (Shape): {first_image_raw.shape}")
    print("➡️  解读: 这说明它是一个 28x28 的二维数组 (矩阵)。\n")

    print(f"原始标签(raw_y_train[0])的值: {first_label_raw}")
    print("➡️  解读: 这说明它的标签就是一个简单的数字。\n")

    print("原始图片(raw_x_train[0])的数据内容 (只显示前5行):")
    print(first_image_raw[:5, :])
    print("➡️  解读: 你可以看到，里面的值都是 0 到 255 之间的整数，代表像素的亮度。\n")

    # --- 步骤 2.5: ✨ 全打印出来！ ---
    print("📜 这是完整的 28x28 原始数据数组:")
    # 设置numpy打印选项，使得数组不会被折叠
    np.set_printoptions(linewidth=200) 
    print(first_image_raw)
    print("\n➡️  解读: 这就是图片在计算机内存中的真实样子——一个数字矩阵。仔细看，你应该能在中间找到非0的数字簇。\n")

    print("🎨 下面，我们用字符来模拟像素的亮度，把整个 28x28 的图片‘画’在你的控制台里：\n")
    visualize_array_as_text(first_image_raw)
    print("\n➡️  解读: 是不是能清楚地看到一个'5'的样子了？这证明了数据不仅存在，而且是正确的！\n")


    # --- 步骤 3: 运行你的预处理函数，看看数据发生了什么变化 ---
    print("⚙️  第三步: 调用你的 load_mnist_data() 函数进行预处理...\n")
    (processed_x_train, processed_y_train), _ = load_mnist_data()
    
    # 获取预处理后的第一条数据
    first_image_processed = processed_x_train[0]
    first_label_processed = processed_y_train[0]

    print(f"处理后图片(processed_x_train[0])的形状 (Shape): {first_image_processed.shape}")
    print("➡️  解读: 形状从 (28, 28) 变成了 (784,)，这就是“展平”(Reshape)操作的结果。\n")

    print(f"处理后标签(processed_y_train[0])的值: {first_label_processed}")
    print(f"➡️  解读: 标签从一个数字 {first_label_raw} 变成了上面的向量，这就是“One-Hot编码”的结果。向量中第 {first_label_raw} 个位置是1。\n")
    
    print("处理后图片(processed_x_train[0])的数据内容 (只显示前20个值):")
    print(first_image_processed[:20])
    print("➡️  解读: 里面的值都变成了 0 到 1 之间的小数(浮点数)，这就是“归一化”(Normalization)的结果。\n")

    # --- 步骤 4: 可视化对比，眼见为实 ---
    print("🖼️  第四步: 把原始图片和处理后的图片都画出来看看...\n")

    # 创建一个1行2列的图
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    
    # 左图：显示原始图片
    ax1.imshow(first_image_raw, cmap='gray')
    ax1.set_title(f"原始图片\nShape: {first_image_raw.shape}\nLabel: {first_label_raw}")
    
    # 右图：显示处理后的图片
    # 注意：为了能显示，我们需要把它从一维的784变回二维的28x28
    ax2.imshow(first_image_processed.reshape(28, 28), cmap='gray')
    ax2.set_title(f"处理后的图片 (Reshaped for viewing)\nOriginal Shape: {first_image_processed.shape}\nLabel: {np.argmax(first_label_processed)}")

    print("请看弹出的图片窗口，直观感受一下数据的样子。")
    print("虽然处理后数据在内存中的“形状”和“数值”都变了，但它本质上还是同一张图。")
    plt.show()