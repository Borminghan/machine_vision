from ultralytics import YOLO
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
if __name__ == '__main__': 

    model = YOLO("yolo11.yaml")
    results=model.train(data='bicycle.yaml', epochs=200,imgsz=640,patience=50,name="bicycle")
