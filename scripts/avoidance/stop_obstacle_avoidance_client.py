#!/usr/bin/env python

import rospy
from pnuav.srv import StopAvoidObstacles

def stop_service_client():
    rospy.wait_for_service('stop_obstacle_avoidance_client')
    try:
        rospy.loginfo("Calling stop service")
        stop_service = rospy.ServiceProxy('stop_obstacle_avoidance_client', StopAvoidObstacles)
        resp = stop_service()
        rospy.loginfo(f"Service response: {resp.success}")
        return resp.success
    except rospy.ServiceException as e:
        rospy.logerr(f"Service call failed: {e}")

if __name__ == "__main__":
    rospy.init_node('stop_obstacle_avoidance_client')
    result = stop_service_client()
    if result:
        rospy.loginfo("Service stopped successfully.")
    else:
        rospy.loginfo("Failed to stop service.")
