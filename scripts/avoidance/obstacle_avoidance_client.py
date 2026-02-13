#!/usr/bin/env python

import rospy
from pnuav.srv import AvoidObstacles

def avoid_obstacles_client():
    rospy.wait_for_service('obstacle_avoidance_client')
    try:
        rospy.loginfo("Calling start service")
        avoid_obstacles = rospy.ServiceProxy('obstacle_avoidance_client', AvoidObstacles)
        resp = avoid_obstacles()
        rospy.loginfo(f"Service response: {resp.success}")
        return resp.success
    except rospy.ServiceException as e:
        rospy.logerr(f"Service call failed: {e}")
        return False

if __name__ == "__main__":
    rospy.init_node('obstacle_avoidance_client')
    result = avoid_obstacles_client()
    if result:
        rospy.loginfo("Obstacle avoidance succeeded.")
    else:
        rospy.loginfo("Obstacle avoidance failed.")
