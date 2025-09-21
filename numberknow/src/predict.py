# 文件名: predict.py

import tensorflow as tf
from tensorflow import keras
import numpy as np
import matplotlib.pyplot as plt
import cv2
import os
from data_loader import load_mnist_data

# 字体和路径设置
plt.rcParams['font.sans-serif'] = ['PingFang HK']
plt.rcParams['axes.unicode_minus'] = False
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(SCRIPT_DIR, '..', 'models')

def load_trained_model(model_type='fcnn'):
    model_filename = f'mnist_model_{model_type}.keras'
    model_path = os.path.join(MODELS_DIR, model_filename)
    try:
        model = keras.models.load_model(model_path)
        print(f"模型 '{model_filename}' 加载成功！")
        return model
    except Exception as e:
        print(f"模型文件 '{model_filename}' 不存在或加载失败: {e}")
        return None

def predict_single_image(model, image, model_type='fcnn'):
    if model_type == 'cnn':
        image_reshaped = image.reshape(1, 28, 28, 1)
    else:
        image_reshaped = image.reshape(1, 784)
    prediction = model.predict(image_reshaped, verbose=0)
    predicted_class = tf.argmax(prediction, axis=1).numpy()[0]
    confidence = tf.reduce_max(prediction, axis=1).numpy()[0]
    return predicted_class, confidence

def preprocess_custom_image(image_path):
    img_gray = cv2.cvtColor(cv2.imread(image_path), cv2.COLOR_BGR2GRAY)
    _, img_bin = cv2.threshold(img_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(img_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours: return np.zeros((784,), dtype=np.float32)
    contour = max(contours, key=cv2.contourArea)
    mask = np.zeros_like(img_gray)
    cv2.drawContours(mask, [contour], -1, (255), thickness=cv2.FILLED)
    digit_mean_intensity = cv2.mean(img_gray, mask=mask.astype(np.uint8))[0]
    background_mean_intensity = cv2.mean(img_gray, mask=(255-mask).astype(np.uint8))[0]
    if digit_mean_intensity < background_mean_intensity: img_bin = 255 - img_bin
    x, y, w, h = cv2.boundingRect(contour)
    digit_crop = img_bin[y:y+h, x:x+w]
    max_dim = max(w, h)
    scale = 20.0 / max_dim
    new_w, new_h = int(w * scale), int(h * scale)
    resized_digit = cv2.resize(digit_crop, (new_w, new_h), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((28, 28), dtype=np.uint8)
    pad_x = (28 - new_w) // 2
    pad_y = (28 - new_h) // 2
    canvas[pad_y:pad_y+new_h, pad_x:pad_x+new_w] = resized_digit
    final_image = canvas.astype('float32') / 255.0
    return final_image.reshape(784)

def predict_custom_image(model, image_path, model_type):
    try:
        image_flat = preprocess_custom_image(image_path)
        predicted_class, confidence = predict_single_image(model, image_flat, model_type)
        print(f"\n--- 正在预测图片: {os.path.basename(image_path)} ---")
        print(f"预测结果: {predicted_class}")
        print(f"置信度: {confidence:.4f}")
        plt.figure(figsize=(12, 4))
        plt.subplot(1, 3, 1); plt.imshow(cv2.imread(image_path, cv2.IMREAD_GRAYSCALE), cmap='gray'); plt.title('原始图片'); plt.axis('off')
        plt.subplot(1, 3, 2); plt.imshow(image_flat.reshape(28, 28), cmap='gray'); plt.title('预处理后'); plt.axis('off')
        plt.subplot(1, 3, 3)
        if model_type == 'cnn': image_for_pred = image_flat.reshape(1, 28, 28, 1)
        else: image_for_pred = image_flat.reshape(1, 784)
        prediction = model.predict(image_for_pred, verbose=0)[0]
        plt.bar(range(10), prediction); plt.title(f'预测: {predicted_class}\n置信度: {confidence:.2f}'); plt.xlabel('数字'); plt.ylabel('概率')
        plt.tight_layout(); plt.show()
    except Exception as e:
        print(f"处理图片 '{os.path.basename(image_path)}' 时出错: {e}")

def select_images_with_dialog():
    """支持多种方式批量添加图片"""
    print("\n=== 批量添加图片 ===")
    print("1. 拖拽单个或多个文件到终端")
    print("2. 拖拽整个文件夹到终端")
    print("3. 手动输入文件路径（支持通配符）")
    
    choice = input("请选择添加方式 (1/2/3): ").strip()
    
    if choice == '1':
        print("\n请将图片文件拖拽到终端窗口中（支持多选）:")
        filepaths_input = input("拖拽文件到这里 → ").strip()
        return _parse_dragged_files(filepaths_input)
    
    elif choice == '2':
        print("\n请将文件夹拖拽到终端窗口中:")
        folder_path = input("拖拽文件夹到这里 → ").strip()
        return _get_images_from_folder(folder_path)
    
    elif choice == '3':
        print("\n请输入文件路径（支持通配符如 *.png）:")
        print("例如: /Users/username/Desktop/*.png")
        pattern = input("请输入路径: ").strip()
        return _expand_file_pattern(pattern)
    
    else:
        print("无效选择，使用拖拽方式。")
        filepaths_input = input("拖拽文件到这里 → ").strip()
        return _parse_dragged_files(filepaths_input)

def _parse_dragged_files(filepaths_input):
    """解析拖拽的文件路径"""
    if not filepaths_input:
        print("未拖拽任何文件。")
        return []
    
    filepaths = []
    current_path = ""
    i = 0
    while i < len(filepaths_input):
        if filepaths_input[i] == '\\' and i + 1 < len(filepaths_input):
            if filepaths_input[i + 1] == ' ':
                current_path += ' '
                i += 2
            else:
                current_path += filepaths_input[i]
                i += 1
        elif filepaths_input[i] == ' ':
            if current_path:
                filepaths.append(current_path)
                current_path = ""
            i += 1
        else:
            current_path += filepaths_input[i]
            i += 1
    
    if current_path:
        filepaths.append(current_path)
    
    return _validate_files(filepaths)

def _get_images_from_folder(folder_path):
    """从文件夹获取所有图片文件"""
    if not os.path.isdir(folder_path):
        print(f"错误: {folder_path} 不是有效文件夹")
        return []
    
    image_extensions = ['.png', '.jpg', '.jpeg', '.bmp', '.gif']
    image_files = []
    
    for filename in os.listdir(folder_path):
        filepath = os.path.join(folder_path, filename)
        if os.path.isfile(filepath) and any(filename.lower().endswith(ext) for ext in image_extensions):
            image_files.append(filepath)
    
    print(f"从文件夹中找到 {len(image_files)} 张图片")
    return image_files

def _expand_file_pattern(pattern):
    """扩展文件通配符模式"""
    import glob
    filepaths = glob.glob(pattern)
    return _validate_files(filepaths)

def _validate_files(filepaths):
    """验证文件是否存在"""
    valid_files = []
    for filepath in filepaths:
        if os.path.exists(filepath):
            valid_files.append(filepath)
        else:
            print(f"警告: 文件不存在 - {filepath}")
    
    print(f"找到 {len(valid_files)} 个有效文件")
    return valid_files

def interactive_prediction(model, model_type):
    """交互式预测"""
    _, (x_test, y_test) = load_mnist_data()
    while True:
        try:
            print("\n--- 预测菜单 ---")
            print("1. 测试MNIST样本")
            print("2. 从文件中选择图片进行预测")
            print("3. 退出")
            mode = input("请选择预测模式 (1/2/3): ")

            if mode == '3': break
            
            elif mode == '1':
                idx = int(input("输入测试样本索引 (0-9999): "))
                image = x_test[idx]
                true_label = np.argmax(y_test[idx])
                predicted_class, confidence = predict_single_image(model, image, model_type)
                print(f"真实标签: {true_label}, 预测结果: {predicted_class}, 置信度: {confidence:.4f}")

            elif mode == '2':
                image_paths = select_images_with_dialog()
                if not image_paths:
                    print("没有选择任何文件。")
                    continue
                print(f"\n已选择 {len(image_paths)} 张图片，开始逐一预测...")
                for image_path in image_paths:
                    predict_custom_image(model, image_path, model_type)
                print("\n所有选中的图片都已预测完毕。")

            else:
                print("无效选择！")
        except (ValueError, IndexError):
            print("输入无效，请输入正确的数字或索引。")
        except KeyboardInterrupt:
            print("\n退出预测。")
            break

if __name__ == "__main__":
    while True:
        print("\n请选择要使用的模型:")
        print("1. 全连接神经网络 (FCNN)")
        print("2. 卷积神经网络 (CNN)")
        choice = input("请输入选项 (1 或 2): ")
        if choice in ['1', '2']:
            model_type_to_use = 'fcnn' if choice == '1' else 'cnn'
            break
        else:
            print("无效输入，请重新输入。")

    model = load_trained_model(model_type=model_type_to_use)

    if model:
        interactive_prediction(model, model_type=model_type_to_use)