# 文件名: train.py

import tensorflow as tf
from data_loader import load_mnist_data
from model import create_simple_nn, create_cnn_model, compile_model
import matplotlib.pyplot as plt
import os
# 不再需要 argparse

# (字体和路径设置保持不变)
plt.rcParams['font.sans-serif'] = ['PingFang HK']
plt.rcParams['axes.unicode_minus'] = False

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(SCRIPT_DIR, '..', 'models')


def train_model(model_type='fcnn'):
    """根据指定的类型训练神经网络模型"""
    # (这个函数内部的逻辑完全不变，为了简洁此处省略)
    # ... 请保持你原来的函数内容 ...
    (x_train, y_train), (x_test, y_test) = load_mnist_data()
    if model_type == 'cnn':
        print("模式: 卷积神经网络 (CNN)")
        x_train = x_train.reshape(-1, 28, 28, 1)
        x_test = x_test.reshape(-1, 28, 28, 1)
        model = create_cnn_model(input_shape=(28, 28, 1))
    else:
        print("模式: 全连接神经网络 (FCNN)")
        model = create_simple_nn(input_shape=(784,))
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    model_filepath = os.path.join(MODELS_DIR, f'mnist_model_{model_type}.keras')
    history_filepath = os.path.join(MODELS_DIR, f'training_history_{model_type}.png')
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=3),
        tf.keras.callbacks.ModelCheckpoint(filepath=model_filepath, monitor='val_accuracy', save_best_only=True, mode='max')
    ]
    print(f"开始训练 {model_type.upper()} 模型...")
    history = model.fit(x_train, y_train, epochs=20, batch_size=128, validation_split=0.2, callbacks=callbacks, verbose=1)
    print(f"\n评估 {model_type.upper()} 模型性能...")
    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
    print(f"测试集准确率: {test_accuracy:.4f}")
    print(f"测试集损失: {test_loss:.4f}")
    return history, test_accuracy, history_filepath


def plot_training_history(history, save_path):
    """绘制训练历史图表"""
    # (这个函数内部的逻辑完全不变，为了简洁此处省略)
    # ... 请保持你原来的函数内容 ...
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(history.history['accuracy'], label='训练准确率')
    ax1.plot(history.history['val_accuracy'], label='验证准确率')
    ax1.set_title('模型准确率')
    ax1.legend()
    ax2.plot(history.history['loss'], label='训练损失')
    ax2.plot(history.history['val_loss'], label='验证损失')
    ax2.set_title('模型损失')
    ax2.legend()
    plt.tight_layout()
    plt.savefig(save_path)
    plt.show()

if __name__ == "__main__":
    # --- ✨ 使用交互式菜单代替命令行参数 ✨ ---
    while True:
        print("\n请选择要训练的模型:")
        print("1. 全连接神经网络 (FCNN)")
        print("2. 卷积神经网络 (CNN)")
        choice = input("请输入选项 (1 或 2): ")
        if choice == '1':
            model_type_to_train = 'fcnn'
            break
        elif choice == '2':
            model_type_to_train = 'cnn'
            break
        else:
            print("无效输入，请重新输入。")
    # --- 菜单结束 ---

    os.makedirs(MODELS_DIR, exist_ok=True)
    
    history, test_accuracy, history_filepath = train_model(model_type=model_type_to_train)
    
    plot_training_history(history, history_filepath)
    
    print(f"\n{model_type_to_train.upper()} 模型训练完成！最终测试准确率: {test_accuracy:.4f}")