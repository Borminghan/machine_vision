from ultralytics import YOLO
import os
import json
from datetime import datetime

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

def predict_image(image_path, model_path='/root/ultralytics/runs/detect/bicycle/best.pt', output_dir='output'):

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # 加载模型
    model = YOLO(model_path)
    
    results = model.predict(
        source=image_path,
        imgsz=640,
        conf=0.25,          # 置信度阈值
        save=True,          # 保存检测结果图像
        project=output_dir, # 输出目录
        name='detect'       # 子目录名称
    )
    
    # 处理检测结果，构建JSON数据
    detection_results = []
    
    for result in results:
        boxes = result.boxes
        for i, box in enumerate(boxes):
            # 获取检测信息
            class_id = int(box.cls.cpu().numpy()[0])
            detection = {
                'id': i,
                'class_id': class_id,
                'class_name': result.names[class_id],
                'confidence': round(float(box.conf.cpu().numpy()[0]), 4),
            }
            detection_results.append(detection)
    
    # 构建完整的JSON输出
    output_json = {
        'image_path': image_path,
        'detection_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'image_size': {
            'width': results[0].orig_shape[1],
            'height': results[0].orig_shape[0]
        },
        'num_detections': len(detection_results),
        'detections': detection_results
    }
    
    # 保存JSON文件
    json_filename = os.path.splitext(os.path.basename(image_path))[0] + '_result.json'
    json_path = os.path.join(output_dir, json_filename)
    
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(output_json, f, ensure_ascii=False, indent=4)
    
    print(f"JSON结果保存在: {json_path}")
    
    return output_json


if __name__ == '__main__':

    image_path = 'bicycle.jpg'  # 图像路径
    
    result = predict_image(
        image_path=image_path,
        model_path='/root/ultralytics/runs/detect/bicycle/best.pt',
        output_dir='output'
    )
