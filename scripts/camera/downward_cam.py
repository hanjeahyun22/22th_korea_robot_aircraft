#!/usr/bin/env python

import cv2
import rospy
from sensor_msgs.msg import Image
from cv_bridge import CvBridge, CvBridgeError

def main():
    rospy.init_node('downward_cam_node', anonymous=True)
    image_pub = rospy.Publisher('/downward_cam/image_raw', Image, queue_size=10) # 노드 명칭 및 토픽 명칭 주의
    bridge = CvBridge()
    
    cap = cv2.VideoCapture(0, cv2.CAP_V4L2) ################### 카메라 번호 확인 ###################

    if not cap.isOpened(): # 카메라 작동 여부 확인 
        rospy.logerr("하방 카메라가 작동하지 않습니다.")
        return

    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG')) ################### 동영상 세팅 확인 ###################
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080) # FHD 1080P
    cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)  # 자동 초점 비활성화
    cap.set(cv2.CAP_PROP_FOCUS, 0)  # 수동 초점 설정, 숫자 커질수록 근거리, 0: 무한대초점
    cap.set(cv2.CAP_PROP_AUTO_WB, 0) # 자동 화이트밸런스 비활성화
    cap.set(cv2.CAP_PROP_WB_TEMPERATURE, 5200) # 수동 화이트밸런스 설정, 색온도 5200: 태양광
    cap.set(cv2.CAP_PROP_FPS, 30) # fps설정, 필요시 활성화
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    rate = rospy.Rate(int(fps)) # rostopic 발행 주기 설정, fps와 일치
    rospy.loginfo("하방 카메라 작동...")
    
    while not rospy.is_shutdown():
        ret, frame = cap.read()
        
        if not ret:
            rospy.logwarn("하방 카메라 프레임을 인식할 수 없습니다.")
            continue
        
        try:
            ros_image = bridge.cv2_to_imgmsg(frame, "bgr8") # OpenCV 이미지를 ROS 메시지로 변환
            image_pub.publish(ros_image) # 이미지 토픽 발행
            
        except CvBridgeError as e:
            rospy.logerr(f"CvBridgeError: {e}")
        
        rate.sleep()
    
    rospy.loginfo("하방 카메라 종료...")
    cap.release()

if __name__ == '__main__':
    main()
