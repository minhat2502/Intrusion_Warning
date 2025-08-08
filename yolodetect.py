import cv2
import numpy as np
from shapely.geometry import Point
from shapely.geometry.polygon import Polygon
import os
import datetime
import threading
import pygame
from telegram_utils import send_telegram

# Dùng để xác định người có xâm phạm khu vực cảnh báo không
def isInside(points, centroid):
    polygon = Polygon(points)
    centroid = Point(centroid)
    return polygon.contains(centroid)

class YoloDetect():
    def __init__(self, detect_class="person", frame_width=960, frame_height=540):
        # Khởi tạo pygame mixer để phát âm thanh
        pygame.mixer.init()

        # Base path đến thư mục chứa file yolodetect.py
        base_path = os.path.dirname(os.path.abspath(__file__))

        # Đường dẫn tuyệt đối đến các file
        self.classnames_file = os.path.join(base_path, "model", "coco-classes.txt")
        self.weights_file = os.path.join(base_path, "model", "yolov4.weights")
        self.config_file = os.path.join(base_path, "model", "yolov4.cfg")

        self.conf_threshold = 0.8
        self.nms_threshold = 0.5
        self.detect_class = detect_class
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.scale = 1 / 255

        # Load model
        self.model = cv2.dnn.readNet(self.weights_file, self.config_file)

        self.classes = None
        self.output_layers = None
        self.read_class_file()
        self.get_output_layers()
        self.last_alert = None
        self.alert_telegram_each = 15  # seconds
        self.stop_alert = False  # Flag để dừng cảnh báo khi bấm Q

    def read_class_file(self):
        with open(self.classnames_file, 'r') as f:
            self.classes = [line.strip() for line in f.readlines()]

    def get_output_layers(self):
        layer_names = self.model.getLayerNames()
        self.output_layers = [layer_names[i - 1] for i in self.model.getUnconnectedOutLayers()]

    # Vẽ bounding box quanh object.
    def draw_prediction(self, img, class_id, x, y, x_plus_w, y_plus_h, points):
        label = str(self.classes[class_id])
        color = (0, 255, 0)
        cv2.rectangle(img, (x, y), (x_plus_w, y_plus_h), color, 2)
        cv2.putText(img, label, (x - 10, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        # Tính toán tâm của object.
        centroid = ((x + x_plus_w) // 2, (y + y_plus_h) // 2)
        cv2.circle(img, centroid, 5, (color), -1)

        # Kiểm tra xem tâm có nằm trong vùng đa giác không.
        if isInside(points, centroid):
            img = self.alert(img)

        return isInside(points, centroid)

    def alert(self, img):
        if not self.stop_alert:
            cv2.putText(img, "ALARM!!!!", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

            if (self.last_alert is None) or ((datetime.datetime.utcnow() - self.last_alert).total_seconds() > self.alert_telegram_each):
                self.last_alert = datetime.datetime.utcnow()
                cv2.imwrite("alert.png", cv2.resize(img, (1920, 1080)))
                thread = threading.Thread(target=send_telegram)
                thread.start()

            # Play sound
            self.play_alert_sound()

        return img

    def play_alert_sound(self):
        try:
            pygame.mixer.music.load("alert_sound.mp3")
            pygame.mixer.music.play()
        except Exception as e:
            print(f"Error playing sound: {e}")

    def detect(self, frame, points):
        blob = cv2.dnn.blobFromImage(frame, self.scale, (896, 896), (0, 0, 0), True, crop=False)
        self.model.setInput(blob)
        outs = self.model.forward(self.output_layers)

        class_ids = []
        confidences = []
        boxes = []

        for out in outs:
            for detection in out:
                scores = detection[5:]
                class_id = np.argmax(scores)
                confidence = scores[class_id]
                if (confidence >= self.conf_threshold) and (self.classes[class_id] == self.detect_class):
                    center_x = int(detection[0] * self.frame_width)
                    center_y = int(detection[1] * self.frame_height)
                    w = int(detection[2] * self.frame_width)
                    h = int(detection[3] * self.frame_height)
                    x = center_x - w / 2
                    y = center_y - h / 2
                    class_ids.append(class_id)
                    confidences.append(float(confidence))
                    boxes.append([x, y, w, h])

        indices = cv2.dnn.NMSBoxes(boxes, confidences, self.conf_threshold, self.nms_threshold)

        for i in indices:
            box = boxes[i]
            x = box[0]
            y = box[1]
            w = box[2]
            h = box[3]
            self.draw_prediction(frame, class_ids[i], round(x), round(y), round(x + w), round(y + h), points)

        return frame

    def stop_alerting(self):
        self.stop_alert = True  # Dừng cảnh báo khi bấm Q
        pygame.mixer.music.stop()
