import cv2
import numpy as np
from datetime import datetime
from yolodetect import YoloDetect

# src_video = "video_test/video3.mp4"

# vẽ các điểm
def handle_left_click(event, x, y, flags, points):
    if event == cv2.EVENT_LBUTTONDOWN:
        points.append([x, y])

# nối các điểm thành đa giác
def draw_polygon(frame, points):
    for point in points:
        frame = cv2.circle(frame, (point[0], point[1]), 5, (0, 0, 255), -1)
    #Dùng cv2.polylines để nối các điểm lại với nhau, tạo thành một đa giác.
    frame = cv2.polylines(frame, [np.int32(points)],
                          False, (255, 0, 0), thickness=2)
    return frame


def intrusion_warning(path_video, path_save_folder):
    # Chua cac diem nguoi dung chon de tao da giac
    points = []
    # new model Yolo / khoi tao
    model = YoloDetect()
    # kiem tra doi tuong co trong khung hinh hay k
    detect = False 
    cap = cv2.VideoCapture(path_video)
    # datetime object containing current date and time
    now = datetime.now()
    now_str = now.strftime("%Y-%m-%d_%H-%M-%S")
    result = cv2.VideoWriter(path_save_folder + "/" + now_str + "_video_result.mp4",
                         cv2.VideoWriter_fourcc(*'mp4v'),
                         50, (960, 540))

    # Check if camera opened successfully
    if (cap.isOpened()==False):
        print("Error opening video stream or file")

    while (cap.isOpened()):
        ret, frame = cap.read()
        if ret == True:

            # Ve ploygon
            frame = cv2.resize(frame, (960, 540))
            frame = draw_polygon(frame, points)

            if detect:
                frame = model.detect(frame=frame, points=points)

            key = cv2.waitKey(1)
            if key == ord('q'):
                model.stop_alerting()
                break
            elif key == ord('d'):
                points.append(points[0])
                detect = True

            # Hien anh ra man hinh
            result.write(frame)
            cv2.imshow("Intrusion Warning", frame)
            cv2.setMouseCallback(
                'Intrusion Warning',
                handle_left_click,
                points)
        else:
            break

    cap.release()
    result.release()
    cv2.destroyAllWindows()
