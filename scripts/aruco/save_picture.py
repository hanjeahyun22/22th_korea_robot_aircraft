#!/usr/bin/env python
import rospy
from sensor_msgs.msg import Image
from cv_bridge import CvBridge, CvBridgeError
import cv2
import time

class ImageSaver:
    def __init__(self):
        self.bridge = CvBridge()
        self.image_sub = rospy.Subscriber("/downward_cam/image_raw", Image, self.callback)
        self.image = None

    def callback(self, data):
        try:
            self.image = self.bridge.imgmsg_to_cv2(data, "bgr8")
        except CvBridgeError as e:
            rospy.logerr("CvBridge Error: {0}".format(e))

    def show_and_save_image(self):
        while not rospy.is_shutdown():
            if self.image is not None:
                self.resized_image = cv2.resize(self.image,(720,480))
                cv2.imshow("Image Window", self.resized_image)
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):

                    timestamp = time.strftime("%Y%m%d-%H%M%S")
                    filename = f"/home/hanjeahyun/catkin_ws/src/pnuav/Aruco_Vidieo/saved_image_{timestamp}.jpg"
                    cv2.imwrite(filename, self.image)
                    print(f"Image saved as {filename}")
                    break

        cv2.destroyAllWindows()

if __name__ == '__main__':
    rospy.init_node('image_saver', anonymous=True)
    image_saver = ImageSaver()
    image_saver.show_and_save_image()
