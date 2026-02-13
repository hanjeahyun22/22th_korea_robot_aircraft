#!/usr/bin/env python

import cv2
import rospy
from sensor_msgs.msg import Image
from cv_bridge import CvBridge, CvBridgeError

bridge = CvBridge()

def callback1(data):
    global bridge
    try:
        # ROS 이미지 메시지를 OpenCV 이미지로 변환
        cv_image = bridge.imgmsg_to_cv2(data, "bgr8")
    except CvBridgeError as e:
        rospy.logerr(f"CvBridgeError: {e}")
        return

    # OpenCV 윈도우에 이미지 표시
    cv2.imshow("Front Camera", cv_image)
    cv2.waitKey(1)  # 1ms 대기, 키 입력 대기 (윈도우 업데이트)

def callback2(data):
    global bridge
    try:
        # ROS 이미지 메시지를 OpenCV 이미지로 변환
        cv_image = bridge.imgmsg_to_cv2(data, "bgr8")
    except CvBridgeError as e:
        rospy.logerr(f"CvBridgeError: {e}")
        return

    # OpenCV 윈도우에 이미지 표시
    cv_image = cv2.resize(cv_image, (640, 360))
    cv2.imshow("Downward Camera", cv_image)
    cv2.waitKey(1)  # 1ms 대기, 키 입력 대기 (윈도우 업데이트)

def main():
    # ROS 노드 초기화
    rospy.init_node('image_subscriber_node', anonymous=True)

    # 이미지 토픽 구독
    rospy.Subscriber('/front_cam/image_raw', Image, callback1)
    rospy.Subscriber('/downward_cam/image_raw', Image, callback2)

    # ROS 이벤트 루프 실행
    rospy.spin()

    # OpenCV 윈도우 종료
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
