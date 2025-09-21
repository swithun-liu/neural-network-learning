# 简单的测试脚本，绕过 macOS 版本检查
import tensorflow as tf
import numpy as np
import os

# 检查模型是否存在
def check_model():
    models_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models')
    
    print("检查模型文件...")
    for model_type in ['fcnn', 'cnn']:
        model_path = os.path.join(models_dir, f'mnist_model_{model_type}.keras')
        if os.path.exists(model_path):
            print(f"✓ 找到 {model_type} 模型: {model_path}")
            
            # 尝试加载模型
            try:
                model = tf.keras.models.load_model(model_path)
                print(f"✓ {model_type} 模型加载成功!")
                print(f"  模型架构: {model.summary()}")
                return True
            except Exception as e:
                print(f"✗ {model_type} 模型加载失败: {e}")
        else:
            print(f"✗ 未找到 {model_type} 模型")
    
    return False

# 简单的 TensorFlow 测试
def test_tensorflow():
    print("\n测试 TensorFlow 基本功能...")
    try:
        # 创建一个简单的张量
        x = tf.constant([[1, 2], [3, 4]])
        y = tf.constant([[5, 6], [7, 8]])
        result = tf.matmul(x, y)
        print(f"✓ TensorFlow 矩阵乘法测试成功:")
        print(f"  结果:\n{result.numpy()}")
        return True
    except Exception as e:
        print(f"✗ TensorFlow 测试失败: {e}")
        return False

if __name__ == "__main__":
    print("=== 神经网络模型测试 ===")
    
    # 测试 TensorFlow
    tf_works = test_tensorflow()
    
    # 检查模型
    model_exists = check_model()
    
    print("\n=== 测试结果 ===")
    if tf_works:
        print("✓ TensorFlow 正常工作")
    else:
        print("✗ TensorFlow 有问题")
        
    if model_exists:
        print("✓ 模型文件存在且可加载")
    else:
        print("✗ 模型文件不存在或无法加载")
        print("请先运行 train.py 训练模型")