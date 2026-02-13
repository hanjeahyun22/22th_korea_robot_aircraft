#!/usr/bin/env python

from __future__ import print_function
import sys
sys.path.insert(1, '/media/nvidia/sd/darknet/')
import rospy
import cv2
import supervision as sv
import math
import numpy as np
import time
import os

from darknet_images import image_detection
from darknet import load_network

from std_msgs.msg import String
from sensor_msgs.msg import Image
from cv_bridge import CvBridge, CvBridgeError
from geometry_msgs.msg import PoseStamped, TwistStamped
from mavros_msgs.msg import PositionTarget
from pymavlink import mavutil

from pnuav.srv import AvoidObstacles, AvoidObstaclesResponse
from pnuav.srv import StopAvoidObstacles, StopAvoidObstaclesResponse

# MAVLink 연결 초기화
master = mavutil.mavlink_connection('udpin:0.0.0.0:14550')
master.wait_heartbeat()

velocity_cmd = TwistStamped()
pose = PoseStamped()
process = None
sub = None  # Initialize the subscriber variable

cfg = "/media/nvidia/sd/darknet/cfg/yolov4-obj.cfg"
weights = "/media/nvidia/sd/darknet/backup/yolov4-obj_final.weights"
datafile = "/media/nvidia/sd/darknet/build/darknet/x64/data/obj.data"

thresh = 0.3

network, class_names, class_colors = load_network(cfg, datafile,  weights, 1)

### 시작 & 끝 waypoint 좌표 입력 ###
### TAEAN ###
x_start = 18.864789288802
y_start = -94.5479674299171
z_start = 30
x_end = 0
y_end = 0
z_end = 5
### YANGSAN ###
#
#
#
#
#
#
#################################

global vx
global vy
global vz
global yaw
global dt
global V
global timer
vx = 0  # 입력 x축 속도(전방)
vy = 0  # 입력 y축 속도 (좌측)
vz = 0 # 입력 z축 속도(아래방향)
yaw = 0  # 입력 yaw 각도 (CCW)
dt = 0.1  # 시간 간격
V = 0 # 속도 입력
timer = 0 

class ObstacleAvoidance:
    def __init__(self):
        self.bridge = CvBridge()
        self.current_position = PoseStamped()
        rospy.Subscriber('/mavros/local_position/pose', PoseStamped, self.position_callback)
        self.image_sub = rospy.Subscriber("/cam_f/image_raw",Image,self.callback)
        #self.image_sub = rospy.Subscriber("/front_cam/image_raw",Image,self.callback)
        self.velocity_command_pub = rospy.Publisher("/mavros/setpoint_velocity/cmd_vel", TwistStamped, queue_size=10)
        self.local_pos_pub = rospy.Publisher("/mavros/setpoint_position/local", PoseStamped, queue_size=10)
        
    def position_callback(self, data):
        self.current_position = data

    def callback(self, msg):
        try:
            self.cv_image = self.bridge.imgmsg_to_cv2(msg, "bgr8")
            rospy.loginfo("Image received")
            self.yolov8(self.cv_image)
        except CvBridgeError as e:
            rospy.logerr(f"CvBridge Error: {e}")
        cv2.waitKey(3)

    def extract_bbox(self,detections):
        bbox = None
        for detection in detections:
            class_name = detection[0]
            confidence = detection[1]
            bbox = detection[2]
            # x, y, w, h = bbox	
            #bboxes.append({
            #    'class': class_name,
            #    'confidence': confidence,
            #    'x': x,
            #    'y': y,
            #    'width': w,
            #    'height': h
            #})	    
	    #return only bbox
        return bbox

    def yolov8(self, msg):
	    # object detection
        image, detections = image_detection(msg,network,class_names,class_colors,thresh)
        bbox = self.extract_bbox(detections)
        if bbox is not None:
            xc = (bbox[0]+bbox[2])/2
            print(str(bbox[0])+"\t"+str(bbox[1])+"\t"+str(bbox[2])+"\t"+str(bbox[3])) # print bounding box
        else:
            xc = None
        # result frame
        cv2.imshow('Object Detection', image)

        ### 거리 & 각도 계산 ###
        x_rot = x_end - self.current_position.pose.position.x # 끝 waypoint와 현재 위치의 차이
        y_rot = y_end - self.current_position.pose.position.y
        z_rot = z_end - self.current_position.pose.position.z
        distance = math.sqrt(x_rot**2+y_rot**2+z_rot**2)
        D = math.sqrt((x_end - x_start)**2 + (y_end - y_start)**2)
        d = math.sqrt((self.current_position.pose.position.x- x_start)**2 + (self.current_position.pose.position.y- y_start)**2)
        T = z_end - z_start
        t = self.current_position.pose.position.z - z_start
        L = math.sqrt(D**2 + T**2)
        l = math.sqrt(d**2 + t**2)
        z_target = T*l/L - (self.current_position.pose.position.z-z_start) # 목표 z값
        yaw_target = math.atan2(x_rot,y_rot) # 목표 yaw값 (*(-1) + 1.57은 초기 오차 값 보정)
        roll_now, pitch_now, yaw_now = self.euler_from_quaternion(self)
        #####################

        controller = MulticopterController(kp=1.2, ki=0.1, kd=0.01)
        global vx
        global vy
        global vz
        global yaw
        global dt
        global V
        global timer
        
        ### 가속도 설정 ###
        V_del = 5
        yaw_del = 1
        #################

        ### 속도 & 각속도 조절 ###
        vz = -50 * z_target # 입력 z축 속도(아래방향)
        if distance > 10 :
            if xc is not None: # 만약 bbox가 검출 됬을 경우
                if int(xc) < int(self.cv_image.shape[1]/4) or int(xc) > int(self.cv_image.shape[1]*3/4): # bbox가 화면 사이드에 존재
                    print("현재상태 : Detection go ahead")
                    yaw = 0
                    V = V + V_del
                else: # bbox가 중앙에 존재
                    V = V - V_del
                    if V <= 0:
                        if int(xc) < int(self.cv_image.shape[1]/2): # 중앙화면 기준 좌측
                            print("현재상태 : Detection on the side (yawing right)")
                            yaw = yaw - yaw_del  # 입력 yaw 각도 (CCW)
                        elif int(xc) > int(self.cv_image.shape[1]/2): # 중앙화면 기준 우측
                            yaw = yaw + yaw_del  # 입력 yaw 각도 (CCW)
                            print("현재상태 : Detection on the side (yawing left)")
            else: # 만약 bbox가 안 보일 경우
                timer = timer + 1
                if math.degrees(yaw_target - yaw_now) > 10:
                    timer = 0
                    V = V - V_del
                    if V <= 0:
                        yaw = yaw - yaw_del
                        print("현재상태 : No detection (only right yawing)")
                elif math.degrees(yaw_target - yaw_now) < -10:
                    timer = 0
                    V = V - V_del
                    if V <= 0:
                        yaw = yaw + yaw_del
                        print("현재상태 : No detection (only left yawing)")
                else:
                    yaw = -(yaw_target - yaw_now)*200
                    if timer < 300:
                        if timer < 60:
                            yaw = 0
                        print("현재상태 : No detection (wait_",{timer},")")
                    else:
                        # yaw = -(yaw_target - yaw_now)*200
                        yaw = 0
                        V = V + V_del
                        print("현재상태 : No detection (go forward)")
        else:
            print("현재상태 : Close to waypoint")
            V = 150
            yaw = 0
            vx = V * math.cos(yaw_target - yaw_now)
            vy = V * math.sin(yaw_target - yaw_now)
            vz = 0
        ######################

        ### 속도 & 각속도 제한 ###
        V_max = 200
        yaw_max = 30

        if V > V_max:
            V = V_max
        elif V < 0:
            V = 0
        if yaw < - yaw_max:
            yaw = - yaw_max
        elif yaw > yaw_max:
            yaw = yaw_max
        #######################

        ### V를 x성분과 y성분으로 분해 ###
        vx = V * math.cos(yaw_target - yaw_now)
        vy = V * math.sin(yaw_target - yaw_now)
        if xc is not None:
            if int(xc) < int(self.cv_image.shape[1]/4) or int(xc) > int(self.cv_image.shape[1]*3/4):
                vx = V
                vy = 0
        #############################

        ### 상황 출력 ###
        print("시작위치 & 자세: ", "x = ", f"{x_start:.2f}",
            ", y = ", f"{y_start:.2f}",
            ", z = ", f"{z_start:.2f}")
        print("목표위치 & 자세: ", "x = ", f"{x_end:.2f}",
            ", y = ", f"{y_end:.2f}",
            ", z = ", f"{z_end:.2f}",
            ", yaw = ", f"{math.degrees(yaw_target):.2f}")
        print("현재위치 & 자세: ", "x = ", f"{self.current_position.pose.position.x:.2f}",
            ", y = ",f"{self.current_position.pose.position.y:.2f}",
            ", z = ",f"{self.current_position.pose.position.z:.2f}",
            ", yaw = ",f"{math.degrees(yaw_now):.2f}")
        print("현재속도(body 축): ", "Vx = ", f"{vx:.2f}",
            ", Vy = ", f"{vy:.2f}",
            ", Vz = ", f"{vz:.2f}",
            ", yaw = ", f"{-yaw:.2f}")
        print("남은거리 :", f"{distance:.2f}")
        ###############

        #################################
        if distance <= 4:
            rospy.signal_shutdown('Shutdown signal received')
        #################################

        ### 컨트롤러 ###
        rc_values = controller.velocity_yaw_to_rc(vx, vy, vz, yaw, dt)
        self.send_rc_channels(rc_values)
        ##############

        # f.write(str(self.current_position.pose.position.x)+"\t"+str(self.current_position.pose.position.y)+"\n")

    def euler_from_quaternion(self,current_position): # 현재 쿼터시안 to 오일러
        x = self.current_position.pose.orientation.x # 현재 쿼터시안 각
        y = self.current_position.pose.orientation.y
        z = self.current_position.pose.orientation.z
        w = self.current_position.pose.orientation.w
        t0 = +2.0 * (w * x + y * z)
        t1 = +1.0 - 2.0 * (x * x + y * y)
        roll_now = math.atan2(t0, t1)
        
        t2 = +2.0 * (w * y - z * x)
        t2 = +1.0 if t2 > +1.0 else t2
        t2 = -1.0 if t2 < -1.0 else t2
        pitch_now = math.asin(t2)
        
        t3 = +2.0 * (w * z + x * y)
        t4 = +1.0 - 2.0 * (y * y + z * z)
        yaw_now = - math.atan2(t3, t4) + 1.57 # (*(-1) + 1.57은 초기 오차 값 보정)
        if yaw_now > math.pi:
            yaw_now = yaw_now - 2*math.pi
        return roll_now, pitch_now, yaw_now
        
    def quaternion_from_euler(self, roll, pitch, yaw):
        qx = np.sin(roll/2) * np.cos(pitch/2) * np.cos(yaw/2) - np.cos(roll/2) * np.sin(pitch/2) * np.sin(yaw/2)
        qy = np.cos(roll/2) * np.sin(pitch/2) * np.cos(yaw/2) + np.sin(roll/2) * np.cos(pitch/2) * np.sin(yaw/2)
        qz = np.cos(roll/2) * np.cos(pitch/2) * np.sin(yaw/2) - np.sin(roll/2) * np.sin(pitch/2) * np.cos(yaw/2)
        qw = np.cos(roll/2) * np.cos(pitch/2) * np.cos(yaw/2) + np.sin(roll/2) * np.sin(pitch/2) * np.sin(yaw/2)
        return [qx, qy, qz, qw]
    
    def send_rc_channels(self, rc_values):
        rc1, rc2, rc3, rc4 = rc_values  # rc_values를 개별 값으로 분해
        master.mav.rc_channels_override_send(
            master.target_system,
            master.target_component,
            rc1,     # roll
            rc2,     # pitch
            rc3,     # throttle
            rc4,     # yaw     
            0,       # Channel 5 value, 0 means no change
            0,       # Channel 6 value, 0 means no change
            0,       # Channel 7 value, 0 means no change
            0        # Channel 8 value, 0 means no change
        )

class MulticopterController:
    def __init__(self, kp=1.0, ki=0.0, kd=0.0):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.integral = np.zeros(3)
        self.previous_error = np.zeros(3)
    
    def pid_control(self, error, dt, axis):
        self.integral[axis] += error * dt
        derivative = (error - self.previous_error[axis]) / dt
        output = self.kp * error + self.ki * self.integral[axis] + self.kd * derivative
        self.previous_error[axis] = error
        return output
    
    def velocity_yaw_to_rc(self, vx, vy, vz, yaw, dt):
        # 기본적인 물리 파라미터
        max_rc = 2000
        min_rc = 1000
        mid_rc = 1500
        max_velocity = 50  # 최대 속도
        max_yaw_rate = 45  # 최대 yaw 각속도
        
        target_vx = 60
        target_vy = 0
        target_vz = 0
        target_yaw = 0
        
        # 오차 계산
        vx_error = target_vx - vx
        vy_error = target_vy - vy
        vz_error = target_vz - vz
        yaw_error = target_yaw - yaw

        rc_roll = self.pid_control(vy_error, dt, 0) + mid_rc
        rc_pitch = self.pid_control(vx_error, dt, 1) + mid_rc
        rc_throttle = self.pid_control(vz_error, dt, 2) + mid_rc
        rc_yaw = self.pid_control(yaw_error, dt, 2) + mid_rc
        
        # RC 값 계산
        rc_roll = np.clip(rc_roll, min_rc, max_rc)
        if rc_roll > 1500:
            rc_roll = rc_roll * 0.96
        elif rc_roll < 1500:
            rc_roll = rc_roll * 1.04
           
        rc_pitch = np.clip(rc_pitch, min_rc, max_rc)
        if rc_pitch > 1500:
            rc_pitch = rc_pitch * 0.96
        elif rc_pitch < 1500:
            rc_pitch = rc_pitch * 1.04
            
        rc_throttle = np.clip(rc_throttle, min_rc, max_rc)
        if rc_throttle > 1500:
            rc_throttle = rc_throttle * 1.03
        elif rc_throttle < 1500:
            rc_throttle = rc_throttle * 0.97 
        
        rc_yaw = np.clip(rc_yaw, min_rc, max_rc)
        if rc_yaw > 1500:
            rc_yaw = rc_yaw * 1
        elif rc_yaw < 1500:
            rc_yaw = rc_yaw
                   
        return int(rc_roll), int(rc_pitch), int(rc_throttle), int(rc_yaw)

def handle_obstacle_avoidance(req):
    global process,sub
    rospy.loginfo("Received start obstacle avoidance request")
    oa = ObstacleAvoidance()
    if process is None:
        rospy.loginfo("Start obstacle avoidance")
        process = 1
        rospy.loginfo("Setting up subscriber for /cam_f/image_raw")
        sub = rospy.Subscriber("/cam_f/image_raw", Image,oa.callback)
        #sub = rospy.Subscriber("/front_cam/image_raw", Image,oa.callback)
        rospy.loginfo("Subscriber set up")
        return AvoidObstaclesResponse(success=True)
    else:
        rospy.loginfo("Service is already running")
        return AvoidObstaclesResponse(success=False)
    
def stop_handle_obstacle_avoidance(req):
    global process,sub
    rospy.loginfo("Received stop obstacle avoidance request")
    oa = ObstacleAvoidance()
    try:
        rospy.loginfo("Stop obstacle avoidance")
        process.image_sub.unregister()
        process.velocity_command_pub.unregister()
        process.local_pose_pub.unregister()
        process = None
        # if sub:
        #     rospy.loginfo("Unregistering subscriber")
        #     sub.unregister()
        #     sub = None
        #     rospy.loginfo("Subscriber unregistered")
        # else:
        #     rospy.loginfo("Subscriber was already None")
        # rospy.loginfo("Obstacle avoidance stopped")
        return StopAvoidObstaclesResponse(success=True)
    except:
        rospy.loginfo("Service is not running") 
        return StopAvoidObstaclesResponse(success=False)

def obstacle_avoidance_server():
    rospy.init_node('obstacle_avoidance_server', anonymous=False)
    rospy.Service('obstacle_avoidance_client', AvoidObstacles, handle_obstacle_avoidance)
    rospy.Service('stop_obstacle_avoidance_client', StopAvoidObstacles, stop_handle_obstacle_avoidance)
    rospy.loginfo("Ready to avoid obstacles.")
    rospy.spin()

if __name__ == "__main__":
    obstacle_avoidance_server()
