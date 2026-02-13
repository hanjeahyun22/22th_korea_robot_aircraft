#!/usr/bin/env python

import rospy
from mavros_msgs.msg import State
from pnuav.srv import codeShutdown  # 서비스 경로 확인

def shutdown_service():
    rospy.wait_for_service('emergency_code_shutdown')
    shutdown_service = rospy.ServiceProxy('emergency_code_shutdown', codeShutdown)
    shutdown_service()
    
def flightmode(state):
    if state.mode == "QRTL" or state.mode == "RTL":
        rospy.loginfo("QRTL/RTL 모드 감지됨, 코드 종료 서비스 호출")
        shutdown_service()
    
if __name__ == "__main__":
    rospy.init_node('fail_safe')
    rospy.Subscriber("/mavros/state", State, flightmode)
    rospy.loginfo("FAIL SAFE 작동...")
    rospy.spin()