#!/usr/bin/env python

import rospy
from pnuav.srv import detectorStop

def stop_service_client():
    rospy.wait_for_service('detector_stop')
    try:
        rospy.loginfo("Calling stop service")
        stop_service = rospy.ServiceProxy('detector_stop', detectorStop)
        resp = stop_service()
        rospy.loginfo(f"Service response: {resp.success}")
        return resp.success
    except rospy.ServiceException as e:
        rospy.logerr(f"Service call failed: {e}")

if __name__ == "__main__":
    rospy.init_node('detector_stop_client')
    result = stop_service_client()
    if result:
        rospy.loginfo("Service stopped successfully.")
    else:
        rospy.loginfo("Failed to stop service.")
