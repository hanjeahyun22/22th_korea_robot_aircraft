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
