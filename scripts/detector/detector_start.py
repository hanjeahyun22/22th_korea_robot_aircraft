#!/usr/bin/env python

import rospy
from pnuav.srv import detectorStart

def start_service_client():
    rospy.wait_for_service('detector_start')
    try:
        rospy.loginfo("Calling start service")
        start_service = rospy.ServiceProxy('detector_start', detectorStart)
        resp = start_service()
        rospy.loginfo(f"Service response: {resp.success}")
        return resp.success
    except rospy.ServiceException as e:
        rospy.logerr(f"Service call failed: {e}")

if __name__ == "__main__":
    rospy.init_node('detector_start_client')
    result = start_service_client()
    if result:
        rospy.loginfo("Service started successfully.")
    else:
        rospy.loginfo("Failed to start service.")
