#!/usr/bin/env python

import rospy
import cv2
import numpy as np
from threading import Thread, Event
from sensor_msgs.msg import Image
from cv_bridge import CvBridge, CvBridgeError
from pnuav.srv import detectorStart, detectorStartResponse ################### 서비스 경로 ###################
from pnuav.srv import detectorStop, detectorStopResponse

# 색상 및 밝기 차이 임계값 가중치 설정
color_threshold_weight = 0.6 ################### 가중치 ###################
bright_threshold_weight = 1.5

# 최소 및 최대 감지 크기 설정
video_area = 1920 * 1080 ################### 카메라 스펙 ###################
area_min = 2250
area_max = video_area * 0.25

# 이미지 저장 경로
img_1_directory = '/home/hanjeahyun/catkin_ws/src/pnuav/Detector_Image/1' ################### 저장 경로 ###################
img_2_directory = '/home/hanjeahyun/catkin_ws/src/pnuav/Detector_Image/2'
img_3_directory = '/home/hanjeahyun/catkin_ws/src/pnuav/Detector_Image/3'

object_count = 0
Canny_captured_objects = []
Binary_captured_objects = []

process = None
stop_event = None
out = None
end = None

bridge = CvBridge()

def save_object(frame, img_directory): # 감지된 물체 저장
    global object_count
    
    filename = f'{img_directory}/detected_object_{object_count}.jpg'
    cv2.imwrite(filename, frame)
    object_count += 1
    
def is_new_object(new_box, captured_objects, threshold=20): ################### 중복 판별 threshold ###################
    for box in captured_objects:
        if abs(box[0] - new_box[0]) < threshold and abs(box[1] - new_box[1]) < threshold:
            return False
    return True

def detector_working(data): # 메인 알고리즘
    global video_area, area_max, area_min, object_count, color_threshold_weight, bright_threshold_weight, out, end
    global img_1_directory, img_2_directory, img_3_directory

    if out is None:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v') ################### 영상 저장 여부 확인 ###################
        out = cv2.VideoWriter('/home/hanjeahyun/catkin_ws/src/pnuav/Detector_Image/output.mp4', fourcc, 30.0, (1920, 1080)) ################### 저장경로 및 화질 설정 ###################
    
    try:   
        frame = bridge.imgmsg_to_cv2(data,'bgr8')
        frame2 = frame.copy()
        out.write(frame) ################### 영상 저장 여부 확인 ###################
        
        hsv_raw = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        hsv = cv2.GaussianBlur(hsv_raw, (5, 5), 0)
        gray_raw = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray_raw, (5, 5), 0)
        gray_eql = cv2.equalizeHist(gray)
        
        h = hsv[:, :, 0]
        mean_h = np.mean(h)
        diff = np.abs(h - mean_h)
        std_color = np.std(h)
    
        binary_color = np.zeros_like(diff, dtype=np.uint8)
        binary_color[diff > color_threshold_weight * std_color] = 255
        
        mean_bright = np.mean(gray_eql)
        std_bright = np.std(gray_eql)
        threshold_dark = mean_bright - (bright_threshold_weight * std_bright)
        threshold_bright = mean_bright + (bright_threshold_weight * std_bright)
        
        _, binary_bright = cv2.threshold(gray, threshold_bright, 255, cv2.THRESH_BINARY)
        _, binary_dark = cv2.threshold(gray, threshold_dark, 255, cv2.THRESH_BINARY_INV)
        binary = cv2.bitwise_or(binary_bright, binary_dark)

        mask = cv2.bitwise_and(binary, binary_color)

        Canny = cv2.Canny(gray, 150, 250) ################### Canny 가중치 ###################
        #kernel = np.ones((3, 3), np.uint8)
        #dilated = cv2.dilate(Canny, kernel, iterations=1)
        #eroded = cv2.erode(dilated, kernel, iterations=1) # Canny 단순화 옵션 현재 비활성화
        
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours_canny, _ = cv2.findContours(Canny, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            area = w * h
            box = x, y, w, h
            
            if area > area_min and area < area_max:
                roi = frame2[y:y+h, x:x+w]
                cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2) # 색조 및 명도 기반: 파란색 바운딩박스 
                
                if is_new_object(box, Binary_captured_objects):
                    Binary_captured_objects.append(box)
                    #save_object(frame, img_1_directory) ################### 저장 여부 확인 ###################
                    save_object(frame2, img_2_directory)
                    #save_object(roi, img_3_directory)
         
        for contour_canny in contours_canny:
            epsilon = 0.1 * cv2.arcLength(contour_canny, True) ################### Canny 외곽선 판별 파라미터 ###################
            approx = cv2.approxPolyDP(contour_canny, epsilon, True)
            
            if len(approx) > 3 and len(approx) < 50:
                x, y, w, h = cv2.boundingRect(contour_canny)
                area = w * h
                box = x, y, w, h
                
                if area > area_min and area < area_max:
                    roi = frame2[y:y+h, x:x+w]
                    cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 0, 255), 2) # Canny 알고리즘: 빨간색 바운딩박스 
                    
                    if is_new_object(box, Canny_captured_objects):
                        Canny_captured_objects.append(box)
                        #save_object(frame, img_1_directory) ################### 저장 여부 확인 ###################
                        save_object(frame2, img_2_directory)
                        #save_object(roi, img_3_directory)

        show = cv2.resize(frame, (200, 150))
        cv2.imshow("Detected objects", show) ################### resized image ###################
        cv2.waitKey(1)

        if end is not None: ################### 영상 저장 여부 확인 ###################
            out.release()
         
    except CvBridgeError as e:
        rospy.logerr(f"CvBridge error: {e}")
        return

def detector_start(stop_event):
    global sub, out, end
    
    sub = rospy.Subscriber('/downward_cam/image_raw', Image, detector_working) ################### 토픽 명칭 확인 ###################
    #sub = rospy.Subscriber('/cam_b/image_raw', Image, detector_working)    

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
