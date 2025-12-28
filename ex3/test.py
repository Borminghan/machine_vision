import os
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image, ImageDraw, ImageFont
import numpy as np
import cv2

# 路径配置
MODEL_PATH = "ex3/crnn_mnist.pt"   
IMG_PATH = "ex3/id.jpg"      
OUT_PATH = "pred_result.png"
DEBUG_DIR = "debug_images"  

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class CRNN(nn.Module):
    def __init__(self, num_classes=10):
        super(CRNN, self).__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, 3, 1, 1), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, 3, 1, 1), nn.ReLU(), nn.MaxPool2d(2, 2)
        )
        self.rnn = nn.LSTM(64 * 7, 128, num_layers=2, bidirectional=True, batch_first=True)
        self.fc = nn.Linear(256, num_classes + 1)  # 额外的 blank 类别

    def forward(self, x, original_widths=None):
        conv_out = self.cnn(x)  # (B, 64, H/4, W/4)
        b, c, h, w = conv_out.size()

        if original_widths is not None:
            output_lengths = torch.tensor([max(1, ow // 4) for ow in original_widths], dtype=torch.long)
        else:
            output_lengths = torch.full((b,), w, dtype=torch.long)

        conv_out = conv_out.permute(0, 3, 1, 2).contiguous()
        conv_out = conv_out.view(b, w, c * h)

        rnn_out, _ = self.rnn(conv_out)
        out = self.fc(rnn_out)  # (B, W, num_classes+1)
        return out.permute(1, 0, 2), output_lengths  # (T, B, C), lengths


def decode_ctc(preds, output_lengths=None, blank_id=10):
    """
    CTC贪心解码
    preds: (T, B, C) logits
    output_lengths: 有效时间步长度的张量
    返回: 长度为 B 的字符串列表
    """
    preds_argmax = preds.argmax(2).permute(1, 0).cpu().numpy()  # (B, T)
    results = []
    if output_lengths is None:
        output_lengths = [preds_argmax.shape[1]] * preds_argmax.shape[0]
    else:
        output_lengths = output_lengths.cpu().numpy()

    for seq, length in zip(preds_argmax, output_lengths):
        seq_out = []
        prev = -1
        for p in seq[:length]:
            if p != prev and p != blank_id:
                seq_out.append(str(int(p)))
            prev = p
        results.append("".join(seq_out))
    return results


def resize_digit_to_28x28(digit_img):
    """
    将单个数字图像调整为28x28，保持宽高比，并居中放置
    模仿MNIST数据集的格式：数字大小约为20x20，居中放置在28x28画布上
    
    参数:
        digit_img: 单个数字的二值图像（numpy数组，黑底白字）
    
    返回:
        28x28的数字图像
    """
    h, w = digit_img.shape
    
    if h == 0 or w == 0:
        return np.zeros((28, 28), dtype=np.uint8)
    
    # 计算缩放比例，保持宽高比，使最大边为20（留出边距，模仿MNIST）
    target_size = 20
    scale = target_size / max(h, w)
    new_h = max(1, int(h * scale))
    new_w = max(1, int(w * scale))
    
    # 缩放
    resized = cv2.resize(digit_img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    
    # 创建28x28的黑色背景
    canvas = np.zeros((28, 28), dtype=np.uint8)
    
    # 计算居中位置
    y_offset = (28 - new_h) // 2
    x_offset = (28 - new_w) // 2
    
    # 将数字放置在中心
    canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized
    
    return canvas


def segment_digits(binary_img, min_area_ratio=0.001):
    """
    从二值图像中分割出各个数字
    
    参数:
        binary_img: 二值图像（黑底白字）
        min_area_ratio: 最小面积比例阈值，用于过滤噪声
    
    返回:
        digit_images: 分割出的数字图像列表（按从左到右排序）
    """
    img_h, img_w = binary_img.shape
    min_area = img_h * img_w * min_area_ratio
    
    # 找到数字的轮廓
    contours, _ = cv2.findContours(binary_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if len(contours) == 0:
        return []
    
    # 获取每个数字的边界框
    bounding_boxes = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = w * h
        # 过滤掉太小的噪声区域
        if area > min_area and w > 3 and h > 5:
            bounding_boxes.append((x, y, w, h))
    
    # 按x坐标排序（从左到右）
    bounding_boxes.sort(key=lambda b: b[0])
    
    # 合并可能重叠的边界框（处理数字连接的情况）
    merged_boxes = merge_overlapping_boxes(bounding_boxes)
    
    # 分割每个数字
    digit_images = []
    for (x, y, w, h) in merged_boxes:
        # 稍微扩展边界
        pad = 2
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(img_w, x + w + pad)
        y2 = min(img_h, y + h + pad)
        
        digit = binary_img[y1:y2, x1:x2]
        digit_images.append(digit)
    
    return digit_images


def merge_overlapping_boxes(boxes, overlap_threshold=0.5):
    """
    合并水平方向上重叠的边界框
    """
    if len(boxes) <= 1:
        return boxes
    
    merged = [boxes[0]]
    
    for box in boxes[1:]:
        x, y, w, h = box
        last_x, last_y, last_w, last_h = merged[-1]
        
        # 检查是否重叠
        overlap = min(last_x + last_w, x + w) - max(last_x, x)
        min_width = min(last_w, w)
        
        if overlap > min_width * overlap_threshold:
            # 合并边界框
            new_x = min(last_x, x)
            new_y = min(last_y, y)
            new_x2 = max(last_x + last_w, x + w)
            new_y2 = max(last_y + last_h, y + h)
            merged[-1] = (new_x, new_y, new_x2 - new_x, new_y2 - new_y)
        else:
            merged.append(box)
    
    return merged


def preprocess_image(img_path, target_h=28, debug=False):
    """
    图像预处理流程：
    1. 读取图像并转为灰度
    2. 二值化（使用自适应阈值或大津法）
    3. 黑白翻转（使其与MNIST一致：黑底白字）
    4. 分割数字
    5. 调整每个数字为28x28
    6. 水平拼接
    
    参数:
        img_path: 图像路径
        target_h: 目标高度（默认28，与MNIST一致）
        debug: 是否保存中间结果用于调试
    
    返回:
        original_img: 原始图像（PIL格式）
        processed_pil: 处理后的PIL图像
        tensor: 模型输入张量 (1, 1, H, W)
        width: 处理后图像的宽度
    """
    # 创建调试目录
    if debug:
        os.makedirs(DEBUG_DIR, exist_ok=True)
    
    # 读取图像
    img = cv2.imread(img_path)
    if img is None:
        raise ValueError(f"无法读取图像: {img_path}")
    
    original_img = Image.open(img_path).convert("RGB")
    
    # 转为灰度图
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    if debug:
        cv2.imwrite(os.path.join(DEBUG_DIR, "1_gray.png"), gray)
    
    # 高斯模糊去噪
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    
    # 二值化 - 使用大津法自动确定阈值
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    if debug:
        cv2.imwrite(os.path.join(DEBUG_DIR, "2_binary_before_invert.png"), binary)
    
    # 判断是否需要黑白翻转
    # MNIST是黑底白字，如果当前图像是白底黑字（边缘白色像素多），则需要翻转
    # 检查边缘区域的颜色
    border_pixels = np.concatenate([
        binary[0, :],           # 顶部边缘
        binary[-1, :],          # 底部边缘
        binary[:, 0],           # 左侧边缘
        binary[:, -1]           # 右侧边缘
    ])
    white_border = np.sum(border_pixels == 255)
    black_border = np.sum(border_pixels == 0)
    
    if white_border > black_border:
        # 白底黑字，需要翻转为黑底白字
        binary = 255 - binary
        print("检测到白底黑字，已进行颜色翻转")
    else:
        print("检测到黑底白字，无需翻转")
    
    if debug:
        cv2.imwrite(os.path.join(DEBUG_DIR, "3_binary_after_invert.png"), binary)
    
    # 形态学操作：去除小噪点
    kernel = np.ones((2, 2), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    
    # 可选：轻微膨胀使数字笔画更粗
    kernel_dilate = np.ones((2, 2), np.uint8)
    binary = cv2.dilate(binary, kernel_dilate, iterations=1)
    
    if debug:
        cv2.imwrite(os.path.join(DEBUG_DIR, "4_morphology.png"), binary)
    
    # 分割数字
    digit_images = segment_digits(binary)
    
    if len(digit_images) == 0:
        raise ValueError("未检测到有效数字，请检查图像质量")
    
    print(f"检测到 {len(digit_images)} 个数字")
    
    # 调整每个数字为28x28并保存调试图像
    resized_digits = []
    for idx, digit in enumerate(digit_images):
        digit_28x28 = resize_digit_to_28x28(digit)
        resized_digits.append(digit_28x28)
        
        if debug:
            cv2.imwrite(os.path.join(DEBUG_DIR, f"5_digit_{idx}.png"), digit)
            cv2.imwrite(os.path.join(DEBUG_DIR, f"6_digit_{idx}_28x28.png"), digit_28x28)
    
    # 水平拼接所有数字
    combined = np.hstack(resized_digits)
    
    if debug:
        cv2.imwrite(os.path.join(DEBUG_DIR, "7_combined.png"), combined)
    
    print(f"拼接后图像尺寸: {combined.shape}")
    
    # 转换为PIL图像
    processed_pil = Image.fromarray(combined)
    
    # 准备模型输入（使用与训练相同的归一化参数）
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    tensor = transform(processed_pil).unsqueeze(0)  # (1, 1, H, W)
    
    return original_img, processed_pil, tensor, combined.shape[1]


def save_result_image(original_img, processed_img, pred_text, out_path):
    """
    保存结果图像：上方显示原图，中间显示处理后的图像，下方显示预测结果
    """
    orig_w, orig_h = original_img.size
    proc_w, proc_h = processed_img.size
    
    # 计算画布大小
    max_w = max(orig_w, proc_w)
    band_h = 40  # 文字区域高度
    gap = 10     # 图像间距
    
    total_h = orig_h + gap + proc_h + band_h
    
    # 创建画布
    canvas = Image.new("RGB", (max_w, total_h), color=(255, 255, 255))
    
    # 粘贴原图（居中）
    orig_x = (max_w - orig_w) // 2
    canvas.paste(original_img, (orig_x, 0))
    
    # 粘贴处理后的图像（居中，转为RGB）
    processed_rgb = Image.merge("RGB", [processed_img, processed_img, processed_img])
    proc_x = (max_w - proc_w) // 2
    canvas.paste(processed_rgb, (proc_x, orig_h + gap))
    
    # 绘制分割线
    draw = ImageDraw.Draw(canvas)
    draw.line([(0, orig_h + gap // 2), (max_w, orig_h + gap // 2)], fill=(200, 200, 200), width=1)
    
    # 写入预测文字
    try:
        # 尝试加载更大的字体
        font = ImageFont.truetype("arial.ttf", 20)
    except:
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 20)
        except:
            font = ImageFont.load_default()
    
    text = f"Prediction: {pred_text}"
    
    # 计算文字位置
    if hasattr(draw, "textbbox"):
        bbox = draw.textbbox((0, 0), text, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
    else:
        tw, th = draw.textsize(text, font=font)
    
    text_x = max(0, (max_w - tw) // 2)
    text_y = orig_h + gap + proc_h + (band_h - th) // 2
    
    # 使用红色文字突出显示预测结果
    draw.text((text_x, text_y), text, fill=(255, 0, 0), font=font)
    
    canvas.save(out_path)
    print(f"结果已保存到: {out_path}")



def main():
    
    # 加载模型
    print(f"\n[1] 加载模型: {MODEL_PATH}")
    model = CRNN().to(device)
    try:
        state = torch.load(MODEL_PATH, map_location=device)
        model.load_state_dict(state)
        model.eval()
        print("    模型加载成功！")
    except Exception as e:
        print(f"    模型加载失败: {e}")
        return

    # 读取并预处理图片
    print(f"\n[2] 处理图像: {IMG_PATH}")
    try:
        original_img, processed_img, input_tensor, orig_w = preprocess_image(
            IMG_PATH, 
            debug=True  # 设为True可以保存中间处理结果
        )
        print(f"    处理后图像尺寸: 28 x {orig_w}")
    except Exception as e:
        print(f"    图像预处理失败: {e}")
        return
    
    input_tensor = input_tensor.to(device)

    # 前向预测并解码
    print(f"\n[3] 模型预测...")
    with torch.no_grad():
        logits, out_lens = model(input_tensor, [orig_w])
    pred_text = decode_ctc(logits, out_lens)[0]

    # 保存结果
    print(f"\n[4] 保存结果...")
    save_result_image(original_img, processed_img, pred_text, OUT_PATH)
    

    print(f"预测结果: {pred_text}")

if __name__ == "__main__":
    main()