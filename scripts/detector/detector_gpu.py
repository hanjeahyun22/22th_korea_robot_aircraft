#!/usr/bin/env python

import rospy
import cv2
import numpy as np
from threading import Thread, Event
from sensor_msgs.msg import Image
from cv_bridge import CvBridge, CvBridgeError
from pnuav.srv import detectorStart, detectorStartResponse
from pnuav.srv import detectorStop, detectorStopResponse

# 색상 및 밝기 차이 임계값 가중치 설정
color_threshold_weight = 0.6
bright_threshold_weight = 1.5

# 최소 및 최대 감지 크기 설정
video_area = 1920 * 1080
area_min = 2250
area_max = video_area * 0.25

# 이미지 저장 경로
img_1_directory = '/home/hanjeahyun/catkin_ws/src/pnuav/Detector_Image/4'
img_2_directory = '/home/hanjeahyun/catkin_ws/src/pnuav/Detector_Image/5'
img_3_directory = '/home/hanjeahyun/catkin_ws/src/pnuav/Detector_Image/6'

object_count = 0
Canny_captured_objects = []
Binary_captured_objects = []

process = None
stop_event = None
out = None
end = None

bridge = CvBridge()

def save_object(frame, img_directory):  # 감지된 물체 저장
    global object_count
    filename = f'{img_directory}/detected_object_{object_count}.jpg'
    cv2.imwrite(filename, frame)
    object_count += 1

def is_new_object(new_box, captured_objects, threshold=20):
    for box in captured_objects:
        if abs(box[0] - new_box[0]) < threshold and abs(box[1] - new_box[1]) < threshold:
            return False
    return True

def detector_working(data):  # 메인 알고리즘
    global video_area, area_max, area_min, object_count, color_threshold_weight, bright_threshold_weight, out, end
    global img_1_directory, img_2_directory, img_3_directory

    if out is None:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter('/home/hanjeahyun/catkin_ws/src/pnuav/Detector_Image/7/output.mp4', fourcc, 30.0, (1920, 1080))

    try:
        frame = bridge.imgmsg_to_cv2(data, 'bgr8')
        out.write(frame)

        # GPU로 이미지를 업로드
        frame_gpu = cv2.cuda_GpuMat()
        frame_gpu.upload(frame)

        # HSV 변환 및 Gaussian Blur (GPU)
        hsv_gpu = cv2.cuda.cvtColor(frame_gpu, cv2.COLOR_BGR2HSV)
        gaussian_filter_hsv = cv2.cuda.createGaussianFilter(hsv_gpu.type(), hsv_gpu.type(), (5, 5), 0)
        hsv_blur_gpu = gaussian_filter_hsv.apply(hsv_gpu)

        # Grayscale 변환 및 Gaussian Blur (GPU)
        gray_gpu = cv2.cuda.cvtColor(frame_gpu, cv2.COLOR_BGR2GRAY)
        gaussian_filter_gray = cv2.cuda.createGaussianFilter(gray_gpu.type(), gray_gpu.type(), (5, 5), 0)
        gray_blur_gpu = gaussian_filter_gray.apply(gray_gpu)

        # 히스토그램 평활화 (GPU)
        gray_eql_gpu = cv2.cuda.equalizeHist(gray_blur_gpu)

        # HSV에서 hue 값 추출 (CPU로 변환 후 작업)
        hsv_blur = hsv_blur_gpu.download()  # GPU에서 CPU로 다운로드
        h = hsv_blur[:, :, 0]  # NumPy 배열에서 인덱싱

        # 통계 연산 (CPU)
        mean_h = np.mean(h)
        diff = np.abs(h - mean_h)
        std_color = np.std(h)

        binary_color = np.zeros_like(diff, dtype=np.uint8)
        binary_color[diff > color_threshold_weight * std_color] = 255

        # 밝기 및 임계값 계산 (CPU)
        gray_eql = gray_eql_gpu.download()  # GPU에서 CPU로 다운로드 후 연산
        mean_bright = np.mean(gray_eql)
        std_bright = np.std(gray_eql)
        threshold_dark = mean_bright - (bright_threshold_weight * std_bright)
        threshold_bright = mean_bright + (bright_threshold_weight * std_bright)

        # 임계값 연산 (GPU)
        _, binary_bright_gpu = cv2.cuda.threshold(gray_blur_gpu, threshold_bright, 255, cv2.THRESH_BINARY)
        _, binary_dark_gpu = cv2.cuda.threshold(gray_blur_gpu, threshold_dark, 255, cv2.THRESH_BINARY_INV)

        # 비트 연산 (GPU)
        binary_gpu = cv2.cuda.bitwise_or(binary_bright_gpu, binary_dark_gpu)

        # CPU로 다운로드
        binary = binary_gpu.download()

        mask = cv2.bitwise_and(binary, binary_color)

        # Canny 연산 (GPU)
        canny_detector = cv2.cuda.createCannyEdgeDetector(150, 250)
        canny_gpu = canny_detector.detect(gray_gpu)
        canny = canny_gpu.download()  # GPU에서 연산 후 CPU로 다운로드

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours_canny, _ = cv2.findContours(canny, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        frame2 = frame.copy()

        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            area = w * h
            box = x, y, w, h

            if area_min < area < area_max:
                roi = frame2[y:y + h, x:x + w]
                cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)

                if is_new_object(box, Binary_captured_objects):
                    Binary_captured_objects.append(box)
                    save_object(frame2, img_2_directory)

        for contour_canny in contours_canny:
            epsilon = 0.1 * cv2.arcLength(contour_canny, True)
            approx = cv2.approxPolyDP(contour_canny, epsilon, True)

            if 3 < len(approx) < 50:
                x, y, w, h = cv2.boundingRect(contour_canny)
                area = w * h
                box = x, y, w, h

                if area_min < area < area_max:
                    roi = frame2[y:y + h, x:x + w]
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 2)

                    if is_new_object(box, Canny_captured_objects):
                        Canny_captured_objects.append(box)
                        save_object(frame2, img_2_directory)

        show = cv2.resize(frame, (200, 150))
        cv2.imshow("Detected objects", show)
        cv2.waitKey(1)

        if end is not None:
            out.release()

    except CvBridgeError as e:
        rospy.logerr(f"CvBridge error: {e}")
        return

def detector_start(stop_event):
    global sub, out, end

    sub = rospy.Subscriber('/downward_cam/image_raw', Image, detector_working)

    while not stop_event.is_set():
        rospy.sleep(0.1)

    end = 1
    sub.unregister()
    end = None
    out = None
    cv2.destroyAllWindows()
    rospy.loginfo("Shutting down...")

def start_service(req):
    global process, stop_event

    if process is None:
        rospy.loginfo("Start service received")
        stop_event = Event()
        process = Thread(target=detector_start, args=(stop_event,))
        process.start()
        rospy.loginfo("Starting detector...")
        return detectorStartResponse(success=True)
    else:
        rospy.loginfo("Start error")
        return detectorStartResponse(success=False)

def stop_service(req):
    global process, stop_event

    if process is not None:
        rospy.loginfo("Stop service received")
        stop_event.set()
        process.join()
        process = None
        stop_event = None
        return detectorStopResponse(success=True)
    else:
        rospy.loginfo("Stop error")
        return detectorStopResponse(success=False)

def detector_service_server():
    rospy.init_node('detector', anonymous=False)
    rospy.Service('detector_start', detectorStart, start_service)
    rospy.Service('detector_stop', detectorStop, stop_service)
    rospy.loginfo("detector_service is ready.")
    rospy.spin()

if __name__ == "__main__":
    detector_service_server()


