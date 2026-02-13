#! /usr/bin/env python3
import numpy as np
import math, time, argparse, sys, rospy, tf, cv2
import cv2.aruco as aruco

from cv_bridge import CvBridge, CvBridgeError
from sensor_msgs.msg import Image, NavSatFix, Imu
from mavros_msgs.msg import HomePosition, WaypointList, OverrideRCIn, WaypointReached
from mavros_msgs.srv import SetMode, SetModeRequest
from geometry_msgs.msg import PoseStamped, TwistStamped

from matplotlib import pyplot as plt
from kalmanfilter import Aruco_Res, euler_from_quaternion
from vel_cmd_rc import*

import rospy

from threading import Thread
from pnuav.srv import arucoStart, arucoStartResponse
process = None

kalmanfilter=Aruco_Res()

###########################################
#------------- Coordinate-----------------#
###########################################

# Copter coordinate : BODY_NED (Define in the apm.config)
# Marker coordinate : center of image frame (Defined by calculating the marker pose data)

###########################################
#---------------- Define -----------------#
###########################################

##########################-- ROS --##########################
#--- Publisher
#image_pub = rospy.Publisher("/Vzense/color/image_raw", Image, queue_size=10) # alxdp Eh dlTdmaq

image_pub = rospy.Publisher("/cam_b/image_raw", Image, queue_size=10)
#image_pub = rospy.Publisher("/downward_cam/image_raw", Image, queue_size=10)
velocity_command_pub = rospy.Publisher("/mavros/setpoint_velocity/cmd_vel", TwistStamped, queue_size=10)
loiter_position_pub = rospy.Publisher("/mavros/setpoint_position/local", PoseStamped, queue_size=10)
rcin_pub = rospy.Publisher("/mavros/rc/override", OverrideRCIn, queue_size=10)

br_ = tf.TransformBroadcaster()
velocity_cmd = TwistStamped()
bridge = CvBridge()
loiter_position = PoseStamped()

# pid controller for qaud
controller = MulticopterController(kp=1.2, ki=0.1, kd=0.01)

# # added by lsh (42~46)
# RCOver_start = OverrideRCIn()
# RCOver_end = OverrideRCIn()
# RCOver_start.channels = [65535, 65535, 65535, 65535, 65535, 65535, 65535, 65535,
#                         1300,0,0,0,0,0,0,0,0,0]
# RCOver_end.channels = [65535, 65535, 65535, 65535, 65535, 65535, 65535, 65535,
#                       0,0,0,0,0,0,0,0,0,0]

#--- Service
set_mode_client = rospy.ServiceProxy("/mavros/set_mode", SetMode)

##########################-- ArUco Marker --##########################
#--- Variables
font = cv2.FONT_HERSHEY_PLAIN
global trig
global V_x_cmd
global V_y_cmd
global W_z_cmd

V_x_cmd_storage=[]
V_y_cmd_storage=[]
W_z_cmd_storage=[]

kalman_x_graph=[]
kalman_y_graph=[]
kalman_z_graph=[]
kalman_yaw_graph=[]
V_x_graph=[]
V_y_graph=[]
W_yaw_graph=[]
time_graph=[]
data=[]

mission_reached = None

#--- Marker size
marker_size_large = 1.0 # [m]
marker_size_small = 0.1  # [m]

#--- Get the camera parameters
camera_matrix = np.array([[500, 0, 320],
                          [0, 500, 240],
                          [0, 0, 1]])
camera_distortion = np.array([0.06675573,  0.39401902,  0.00141517, -0.00308007, -0.3703579])

#--- Get the camera parameters for real camera
#camera_matrix = np.array([[1534.68256, 0, 991.094376],
#                          [0, 1535.56791, 522.911973],
#                          [0, 0, 1]])
#camera_distortion = np.array([0.0778671331,  0.47993113,  -0.00249886247, 0.00213948649, -3.01228444])

#--- ArUco Dictionary & parameter
aruco_dict_extra = aruco.getPredefinedDictionary(aruco.DICT_4X4_1000)
aruco_dict_large = aruco.getPredefinedDictionary(aruco.DICT_5X5_1000)
aruco_dict_center = aruco.getPredefinedDictionary(aruco.DICT_6X6_1000)
parameters  = aruco.DetectorParameters()

##########################-- Rotation matrix --##########################
R_flip  = np.zeros((3,3), dtype=np.float32)
R_flip[0,0] = 1.0
R_flip[1,1] = -1.0
R_flip[2,2] = -1.0

##########################-- Draw graph --##########################
fig = plt.figure(figsize=(8,6))

##########################-- Video writer --##########################
out = cv2.VideoWriter('output.avi', cv2.VideoWriter_fourcc(*'DIVX'), 30.0, (640,360))


###########################################
#--------------- Function ----------------#
###########################################

##########################-- ArUco marker Function --##########################
#-- check the rotation matrix, singularity
def isRotationMatrix(R):
    Rt = np.transpose(R)
    shouldBeIdentity = np.dot(Rt, R)
    I = np.identity(3, dtype=R.dtype)
    n = np.linalg.norm(I - shouldBeIdentity)
    return n < 1e-6

#-- Calculates rotation matrix to euler angles
def rotationMatrixToEulerAngles(R):
    assert (isRotationMatrix(R))
    sy = math.sqrt(R[0, 0] * R[0, 0] + R[1, 0] * R[1, 0])
    singular = sy < 1e-6
    if not singular:
        x = math.atan2(R[2, 1], R[2, 2])
        y = math.atan2(-R[2, 0], sy)
        z = math.atan2(R[1, 0], R[0, 0])
    else:
        x = math.atan2(-R[1, 2], R[1, 1])
        y = math.atan2(-R[2, 0], sy)
        z = 0
    return np.array([x, y, z])

#-- Euler to quaternion
def euler_to_quaternion(roll, pitch, yaw):
    cy = math.cos(yaw * 0.5)
    sy = math.sin(yaw * 0.5)
    cp = math.cos(pitch * 0.5)
    sp = math.sin(pitch * 0.5)
    cr = math.cos(roll * 0.5)
    sr = math.sin(roll * 0.5)

    q = [0] * 4
    q[0] = cy * cp * cr + sy * sp * sr # w
    q[1] = cy * cp * sr - sy * sp * cr # x
    q[2] = sy * cp * sr + cy * sp * cr # y
    q[3] = sy * cp * cr - cy * sp * sr # z
    return q

##########################-- ROS Function --##########################
#-- Image callback : show image frame
def ImageCallback(data):
    try:
        global frame
        frame = bridge.imgmsg_to_cv2(data, "bgr8")
        # print(np.shape(framea))

    except CvBridgeError as e:
        print(e)
image_sub = rospy.Subscriber("/cam_b/image_raw", Image, ImageCallback, queue_size=10) #-- image subscriber
#image_sub = rospy.Subscriber("/downward_cam/image_raw", Image, ImageCallback, queue_size=10)

#-- Get Initial(Home) position
def HomeCallback(msg) :
    global Home_position_latitude, Home_position_longitude
    Home_position_latitude = round(msg.geo.latitude, 5)
    Home_position_longitude = round(msg.geo.longitude, 5)
home_sub = rospy.Subscriber("/mavros/home_position/home", HomePosition, HomeCallback)

#-- Copter's Global Position (lat, lon)
def GlobalPositionCallback(msg) :
    global Position_latitude, Position_longitude
    Position_latitude = round(msg.latitude, 5)
    Position_longitude = round(msg.longitude, 5)
global_position_sub = rospy.Subscriber("/mavros/global_position/global", NavSatFix, GlobalPositionCallback, queue_size=10)

def Waypoints_callback(msg) :
    global wp_nows
    wp_nows = msg.current_seq
waypoints_sub = rospy.Subscriber("/mavros/mission/waypoints", WaypointList, Waypoints_callback)
# take-off command : current_seq : 1
# reached take-off altitude : current_seq : 2
# reached Waypoint 1 : current_seq : 3
# reached Waypoint 2 : current_seq : 4 (FinalWaypoint)

#-- Imu data
def Imudata_callback(msg) :
    global Pixhawk_time_secs, Pixhawk_time_nsecs
    Pixhawk_time_secs = msg.header.stamp.secs
    Pixhawk_time_nsecs = msg.header.stamp.nsecs
imu_sub = rospy.Subscriber("/mavros/imu/data", Imu, Imudata_callback, queue_size=10)

def set_mode(mode):
    rospy.wait_for_service('/mavros/set_mode')
    try:
        set_mode_client = rospy.ServiceProxy('/mavros/set_mode', SetMode)
        set_mode_client(0, mode)
    except rospy.ServiceException as e:
        rospy.logerr("Set mode failed: %s" % e)

def global_pose_cb(msg):
    global current_gps
    current_gps = msg  # 현재 GPS 위치 업데이트
rospy.Subscriber('/mavros/global_position/global', NavSatFix, global_pose_cb)

##########################-- Main Function --##########################
def Image_converter():
    global mission_reached, frame

    # initialize
    epoch =0
    trig = 0
    descend_trig = 0
    markerless_trig = 0
    small_descend_trig = 0
    landing_procedure_trig = 0
    codeoff_trig = 0

    cnt_large =0

    spray_start_waypoint = 0
    spray_end_waypoint = 0

    previous_altitude = None
    last_change_time = time.time()

    P_x_gain=0.3
    P_y_gain=0.3
    Prevent_peak_large = 0.5
    Prevent_peak_small = 0.05
    Saturation_linear_large = 0.5
    Saturation_angular_large = 0.5
    Saturation_linear_small = 0.05
    Saturation_angular_small = 0.18
    P_heading_gain=0.4

    theta = 0
    circling_radius = 0

    V_x_cmd_storage.append(0)
    V_y_cmd_storage.append(0)
    W_z_cmd_storage.append(0)
    wp_nows = 0 # for total simulation = 25   

    while True : 
        
        # mode QLOITER, RC input
        if wp_nows == 0 and trig == 0:
            print("[WP] waypoint : 0")
            trig = 1

            set_mode("QLOITER")
            print("QLOITER MODE")
           
            # send RC input command for initialize
            dt = 0.1
            send_rc_channels([0,0,1500,0])
            continue
        
        # CAM on
        elif wp_nows == 0 and trig == 1:
            print("[CAM] Cam ON!")
            # rcin_pub.publish(RCOver_end)
            t = rospy.Time.from_sec(time.time())
            seconds= t.to_sec()
            rate = rospy.Rate(15)
            landing_vel = 15

            while True:        
            
                # no need for simple code
                current_altitude = current_gps.altitude

                if previous_altitude is None:
                    previous_altitude = current_altitude
                    last_change_time = time.time()

                if abs(current_altitude - previous_altitude) > 0.1:
                    last_change_time = time.time()  # 고도가 변했을 때 시간 갱신
                    previous_altitude = current_altitude

                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                #-- lists of ids and the corners belonging to each id
                corners_large, ids_large, rejectedImgPoints_large = aruco.detectMarkers(gray, aruco_dict_large, parameters=parameters)
                corners_center, ids_center, rejectedImgPoints_center = aruco.detectMarkers(gray, aruco_dict_center, parameters=parameters)
                corners_extra, ids_extra, rejectedImgPoints_extra = aruco.detectMarkers(gray, aruco_dict_extra, parameters=parameters)
                
                # if copter reached home and cam image sended from MC
                if gray is not None and trig == 1 :
                    print("precision landing start")
                    trig = 2
                    markerless_trig = 1
                    fourcc = cv2.VideoWriter_fourcc(*'XVID')
                    out = cv2.VideoWriter('/home/hanjeahyun/catkin_ws/src/pnuav/Aruco_Vidieo/landing_result.avi', fourcc, 20.0, (640, 360))

                # no marker detected
                if np.all(ids_large == None) and np.all(ids_center == None) and landing_procedure_trig == 0:
                    
                    print("NO LARGE MARKER,FINDING MARKER FOR LANDING")
                    dt = 0.1
                    rc_values = controller.velocity_yaw_to_rc(0, 0, -20, 0, dt)
                    send_rc_channels(rc_values)
                    # print(str(V_x_cmd)+"\t"+str(V_y_cmd)+"\t"+str(W_z_cmd))

                # large marker detected first time
                if np.all(ids_large != None) and markerless_trig == 1:
                    dt = 1
                    rc_values = controller.velocity_yaw_to_rc(0, 0, -20, 0, dt)
                    send_rc_channels(rc_values)
                    markerless_trig = 0
                    
                # large marker detected
                if np.all(ids_large != None) and np.all(ids_center == None):
                    print("Large MARER DETECTED")

                    cnt_large += 1
                    epoch += 1
                    rvec_large, tvec_large, _ = aruco.estimatePoseSingleMarkers(corners_large, marker_size_large, camera_matrix, camera_distortion)
                    #-- aruco.drawAxis(frame, camera_matrix, camera_distortion, rvec_large, tvec_large, marker_size_large*0.6)
                    #-- Obtain the rotation matrix tag->camera
                    R_ct_large = np.matrix(cv2.Rodrigues(rvec_large[0])[0])
                    R_tc_large = R_ct_large.transpose()
                    RotationMatrix_large = np.matmul(R_flip, R_tc_large)            

                    #-- Get the attitude in terms of euler (Needs to be flipped first)
                    roll_marker_large, pitch_marker_large, yaw_marker_large = rotationMatrixToEulerAngles(RotationMatrix_large)

                    #-- vision_pose : transform from marker coordinate to local coordinate
                    q1 = euler_to_quaternion(roll_marker_large, pitch_marker_large, yaw_marker_large)
                    br_.sendTransform([tvec_large[0][0][0],tvec_large[0][0][1],tvec_large[0][0][2]], q1, rospy.Time.now(),"base_link", "aruco")

                    #-- Kalman Filter
                    kalmanfilter.Kalman_Filter(epoch, 30.0, tvec_large[0][0][0],tvec_large[0][0][1], tvec_large[0][0][2], q1[1], q1[2], q1[3], q1[0])
                    roll_marker_large, pitch_marker_large, yaw_marker_large_kalman = euler_from_quaternion(kalmanfilter.stat_transform_rotation_x,kalmanfilter.stat_transform_rotation_y, kalmanfilter.stat_transform_rotation_z, kalmanfilter.stat_transform_rotation_w)

                    #-- Print the large marker position
                    position_marker_large = "Large MARKER x={} y={} z={} yaw={}".format(kalmanfilter.stat_transform_translation_x,kalmanfilter.stat_transform_translation_y,kalmanfilter.stat_transform_translation_z, yaw_marker_large_kalman)
                    cv2.putText(frame, position_marker_large, (0, 100), font, 1, (0, 0, 255), 2, cv2.LINE_AA)

                    #-- X_err
                    X_err = kalmanfilter.stat_transform_translation_y # image frame y-axis
                    V_x_cmd_saturation = -X_err * P_x_gain
                    V_x_cmd_storage.append(V_x_cmd_saturation)
                    del_V_x_cmd = abs(V_x_cmd_storage[cnt_large]-V_x_cmd_storage[cnt_large-1])

                    #-- Prevent Marker's peak data
                    if del_V_x_cmd > Prevent_peak_large :
                        V_x_cmd_saturation = V_x_cmd_storage[cnt_large-1]

                    #-- Saturation
                    if V_x_cmd_saturation > Saturation_linear_large :
                        V_x_cmd = Saturation_linear_large
                    elif V_x_cmd_saturation < -1*Saturation_linear_large:
                        V_x_cmd = -1*Saturation_linear_large
                    else :
                        V_x_cmd = V_x_cmd_saturation

                    #-- Y_err
                    Y_err = kalmanfilter.stat_transform_translation_x # image frame x-axis
                    V_y_cmd_saturation = -Y_err * P_y_gain
                    V_y_cmd_storage.append(V_y_cmd_saturation)
                    del_V_y_cmd = abs(V_y_cmd_storage[cnt_large]-V_y_cmd_storage[cnt_large-1])

                    #-- Prevent Marker's peak data
                    if del_V_y_cmd > Prevent_peak_large :
                        V_y_cmd_saturation = V_y_cmd_storage[cnt_large-1]

                    #-- Saturation
                    if V_y_cmd_saturation > Saturation_linear_large :
                        V_y_cmd = Saturation_linear_large
                    elif V_y_cmd_saturation < -1*Saturation_linear_large:
                        V_y_cmd = -1*Saturation_linear_large
                    else :
                        V_y_cmd = V_y_cmd_saturation

                    #-- Heading_err
                    Heading_err = yaw_marker_large_kalman
                    W_z_cmd_saturation = Heading_err * P_heading_gain
                    W_z_cmd_storage.append(W_z_cmd_saturation)
                    del_W_z_cmd = abs(W_z_cmd_storage[cnt_large]-W_z_cmd_storage[cnt_large-1])

                    #-- Prevent from Marker's peak data
                    if del_W_z_cmd > Prevent_peak_large : 
                        W_z_cmd_saturation = W_z_cmd_storage[cnt_large-1]

                    #-- Saturation
                    if W_z_cmd_saturation > Saturation_angular_large : 
                        W_z_cmd = Saturation_angular_large
                    elif W_z_cmd_saturation < -1*Saturation_angular_large: 
                        W_z_cmd = -1*Saturation_angular_large
                    else :
                        W_z_cmd = W_z_cmd_saturation
                    
                    data = [rospy.Time.from_sec(time.time()).to_sec()-seconds, kalmanfilter.stat_transform_translation_x, kalmanfilter.stat_transform_translation_y, kalmanfilter.stat_transform_translation_z, yaw_marker_large_kalman, -1*V_x_cmd, -1*V_y_cmd, W_z_cmd]
                    time_graph.append(data[0])
                    kalman_x_graph.append(data[1])
                    kalman_y_graph.append(data[2])
                    kalman_z_graph.append(data[3])
                    kalman_yaw_graph.append(data[4])
                    V_x_graph.append(data[5])
                    V_y_graph.append(data[6])
                    W_yaw_graph.append(data[7])
                    
                    # velocity_cmd.header.stamp.secs = Pixhawk_time_secs
                    # velocity_cmd.header.stamp.nsecs = Pixhawk_time_nsecs
                    velocity_cmd.twist.linear.x = V_x_cmd
                    velocity_cmd.twist.linear.y = V_y_cmd
                    velocity_cmd.twist.linear.z = 0.0
                    velocity_cmd.twist.angular.z = W_z_cmd
                    #velocity_command_pub.publish(velocity_cmd)
                    
                    # send RC input command
                    dt = 0.1
                    rc_values = controller.velocity_yaw_to_rc(V_x_cmd*60, V_y_cmd*30, 0, 0, dt)
                    send_rc_channels(rc_values)
                    # print(str(kalmanfilter.stat_transform_translation_x)+"\t"+str(kalmanfilter.stat_transform_translation_y)+"\t"+str(yaw_marker_large_kalman))

                    # if x-direction error < 0.5 and y-direction_error < 0.5 and z-direction_angle_error < 0.09
                    if abs(kalmanfilter.stat_transform_translation_x) < 0.5 and abs(kalmanfilter.stat_transform_translation_y):
                        markerless_trig = 0
                        descend_trig = 1
                        landing_procedure_trig = 1

                    if descend_trig == 1:
                        #-- Send velocity command
                        print("Descend")
                        # velocity_cmd.header.stamp.secs = Pixhawk_time_secs
                        # velocity_cmd.header.stamp.nsecs = Pixhawk_time_nsecs

                        velocity_cmd.twist.linear.x = V_x_cmd
                        velocity_cmd.twist.linear.y = V_y_cmd
                        velocity_cmd.twist.linear.z = -0.3
                        velocity_cmd.twist.angular.z = W_z_cmd
                        #velocity_command_pub.publish(velocity_cmd)

                        dt = 0.1
                        rc_values = controller.velocity_yaw_to_rc(V_x_cmd*60, V_y_cmd*60, landing_vel, 0, dt)
                        send_rc_channels(rc_values)
                        descend_trig = 0
                        trig = 3
                        # print(str(V_x_cmd)+"\t"+str(V_y_cmd)+"\t"+str(W_z_cmd))

                # if large marker not detected and small center marker detected
                if np.all(ids_large == None) and np.all(ids_center != None) and trig == 3:
                    rvec_center, tvec_center, _ = aruco.estimatePoseSingleMarkers(corners_center, marker_size_small, camera_matrix, camera_distortion)
                    #-- Obtain the rotation matrix tag->camera
                    R_ct_center = np.matrix(cv2.Rodrigues(rvec_center[0])[0])
                    R_tc_center = R_ct_center.transpose()
                    RotationMatrix_center = np.matmul(R_flip, R_tc_center)

                    #-- Get the attitude in terms of euler (Needs to be flipped first)
                    roll_marker_center, pitch_marker_center, yaw_marker_center = rotationMatrixToEulerAngles(RotationMatrix_center)

                    q2 = euler_to_quaternion(roll_marker_center, pitch_marker_center, yaw_marker_center)
                    kalmanfilter.Kalman_Filter(3, 30.0, tvec_center[0][0][0],tvec_center[0][0][1], tvec_center[0][0][2], q2[1], q2[2], q2[3], q2[0])
                    roll_marker_center, pitch_marker_center, yaw_marker_center_kalman = euler_from_quaternion(kalmanfilter.stat_transform_rotation_x,kalmanfilter.stat_transform_rotation_y, kalmanfilter.stat_transform_rotation_z, kalmanfilter.stat_transform_rotation_w)

                    #-- Print the small marker position
                    position_marker_center = "Small MARKER x={} y={} z={} yaw={}".format(kalmanfilter.stat_transform_translation_x,kalmanfilter.stat_transform_translation_y,kalmanfilter.stat_transform_translation_z, yaw_marker_center_kalman)
                    cv2.putText(frame, position_marker_center, (0, 150), font, 1, (0, 0, 255), 2, cv2.LINE_AA)

                    #-- X_err
                    X_err = kalmanfilter.stat_transform_translation_y # image frame y-axis
                    V_x_cmd_saturation = -X_err * P_x_gain
                    V_x_cmd_storage.append(V_x_cmd_saturation)
                    del_V_x_cmd = abs(V_x_cmd_storage[cnt_large]-V_x_cmd_storage[cnt_large-1])

                    #-- Prevent Marker's peak data
                    if del_V_x_cmd > Prevent_peak_small :
                        V_x_cmd_saturation = V_x_cmd_storage[cnt_large-1]

                    #-- Saturation
                    if V_x_cmd_saturation > Saturation_linear_small :
                        V_x_cmd = Saturation_linear_small
                    elif V_x_cmd_saturation < -1*Saturation_linear_small:
                        V_x_cmd = -1*Saturation_linear_small
                    else :
                        V_x_cmd = V_x_cmd_saturation

                    #-- Y_err
                    Y_err = kalmanfilter.stat_transform_translation_x # image frame x-axis
                    V_y_cmd_saturation = -Y_err * P_y_gain
                    V_y_cmd_storage.append(V_y_cmd_saturation)
                    del_V_y_cmd = abs(V_y_cmd_storage[cnt_large]-V_y_cmd_storage[cnt_large-1])

                    #-- Prevent Marker's peak data
                    if del_V_y_cmd > Prevent_peak_small :
                        V_y_cmd_saturation = V_y_cmd_storage[cnt_large-1]

                    #-- Saturation
                    if V_y_cmd_saturation > Saturation_linear_small :
                        V_y_cmd = Saturation_linear_small
                    elif V_y_cmd_saturation < -1*Saturation_linear_small:
                        V_y_cmd = -1*Saturation_linear_small
                    else :
                        V_y_cmd = V_y_cmd_saturation

                    #-- Heading_err
                    Heading_err = yaw_marker_center_kalman
                    W_z_cmd_saturation = Heading_err * P_heading_gain
                    W_z_cmd_storage.append(W_z_cmd_saturation)
                    del_W_z_cmd = abs(W_z_cmd_storage[cnt_large]-W_z_cmd_storage[cnt_large-1])

                    #-- Prevent from Marker's peak data
                    if del_W_z_cmd > Prevent_peak_small : 
                        W_z_cmd_saturation = W_z_cmd_storage[cnt_large-1]

                    #-- Saturation
                    if W_z_cmd_saturation > Saturation_angular_small : # 10 deg.
                        W_z_cmd = Saturation_angular_small # 10 deg/s
                    elif W_z_cmd_saturation < -1*Saturation_angular_small: 
                        W_z_cmd = -1*Saturation_angular_small
                    else :
                        W_z_cmd = W_z_cmd_saturation
                    
                    #-- Send velocity command
                    print("Detect small marker")
                    # velocity_cmd.header.stamp.secs = Pixhawk_time_secs
                    # velocity_cmd.header.stamp.nsecs = Pixhawk_time_nsecs
                    velocity_cmd.twist.linear.x = V_x_cmd
                    velocity_cmd.twist.linear.y = V_y_cmd
                    velocity_cmd.twist.linear.z = -0.3
                    velocity_cmd.twist.angular.z = W_z_cmd
                    #velocity_command_pub.publish(velocity_cmd)

                    #-- Send velocity command
                    # print("Descend")
                    # velocity_cmd.header.stamp.secs = Pixhawk_time_secs
                    # velocity_cmd.header.stamp.nsecs = Pixhawk_time_nsecs

                    dt = 0.1
                    rc_values = controller.velocity_yaw_to_rc(V_x_cmd*60, V_y_cmd*60, 0, 0, dt)
                    send_rc_channels(rc_values)

                    # if x-direction error < 0.5 and y-direction_error < 0.5 and z-direction_angle_error < 0.09
                    if abs(kalmanfilter.stat_transform_translation_x) < 0.3 and abs(kalmanfilter.stat_transform_translation_y) < 0.3:
                        small_descend_trig = 1
                        landing_procedure_trig = 2
                    
                    if small_descend_trig == 1 and landing_procedure_trig == 2:
                        dt = 0.1
                        rc_values = controller.velocity_yaw_to_rc(V_x_cmd*60, V_y_cmd*60, landing_vel, 0, dt)
                        send_rc_channels(rc_values)
                        print("Descend")
                        small_descend_trig = 0


                    data = [rospy.Time.from_sec(time.time()).to_sec()-seconds, kalmanfilter.stat_transform_translation_x, kalmanfilter.stat_transform_translation_y, kalmanfilter.stat_transform_translation_z, yaw_marker_center_kalman, -1*V_x_cmd, -1*V_y_cmd, W_z_cmd]
                    time_graph.append(data[0])
                    kalman_x_graph.append(data[1])
                    kalman_y_graph.append(data[2])
                    kalman_z_graph.append(data[3])
                    kalman_yaw_graph.append(data[4])
                    V_x_graph.append(data[5])
                    V_y_graph.append(data[6])
                    W_yaw_graph.append(data[7])

                # if large, small center marker not detected
                if np.all(ids_large == None) and np.all(ids_center == None) and np.all(ids_extra != None) and trig ==2 and landing_procedure_trig == 2:
                    if ids_extra.size == 1 :
                        if ids_extra[0] == 1: # upper right
                            print("ID : 1")
                            rvec_extra, tvec_extra, _ = aruco.estimatePoseSingleMarkers(corners_extra, marker_size_small, camera_matrix, camera_distortion)

                            #-- Obtain the rotation matrix tag->camera
                            R_ct_extra = np.matrix(cv2.Rodrigues(rvec_extra[0])[0])
                            R_tc_extra = R_ct_extra.transpose()
                            RotationMatrix_extra = np.matmul(R_flip, R_tc_extra)

                            #-- Get the attitude in terms of euler (Needs to be flipped first)
                            roll_marker_extra, pitch_marker_extra, yaw_marker_extra = rotationMatrixToEulerAngles(RotationMatrix_extra)

                            q3 = euler_to_quaternion(roll_marker_extra, pitch_marker_extra, yaw_marker_extra)
                            kalmanfilter.Kalman_Filter(3, 30.0, tvec_extra[0][0][0], tvec_extra[0][0][1], tvec_extra[0][0][2], q3[1], q3[2], q3[3], q3[0])
                            roll_marker_extra, pitch_marker_extra, yaw_marker_extra_kalman = euler_from_quaternion(kalmanfilter.stat_transform_rotation_x,kalmanfilter.stat_transform_rotation_y, kalmanfilter.stat_transform_rotation_z, kalmanfilter.stat_transform_rotation_w)

                            #-- Print the large marker position
                            position_marker_extra = "Extra MARKER x={} y={} z={} yaw={}".format(kalmanfilter.stat_transform_translation_x, kalmanfilter.stat_transform_translation_y, kalmanfilter.stat_transform_translation_z, yaw_marker_extra_kalman)
                            cv2.putText(frame, position_marker_extra, (0, 200), font, 1, (0, 0, 255), 2, cv2.LINE_AA)

                            #-- X_err
                            X_err = kalmanfilter.stat_transform_translation_y # image frame y-axis
                            V_x_cmd_saturation = -X_err * P_x_gain
                            V_x_cmd_storage.append(V_x_cmd_saturation)
                            del_V_x_cmd = abs(V_x_cmd_storage[cnt_large]-V_x_cmd_storage[cnt_large-1])

                            #-- Prevent Marker's peak data
                            if del_V_x_cmd > Prevent_peak_small :
                                V_x_cmd_saturation = V_x_cmd_storage[cnt_large-1]

                            #-- Saturation
                            if V_x_cmd_saturation > Saturation_linear_small :
                                V_x_cmd = Saturation_linear_small
                            elif V_x_cmd_saturation < -1*Saturation_linear_small:
                                V_x_cmd = -1*Saturation_linear_small
                            else :
                                V_x_cmd = V_x_cmd_saturation

                            #-- Y_err
                            Y_err = kalmanfilter.stat_transform_translation_x # image frame x-axis
                            V_y_cmd_saturation = -Y_err * P_y_gain
                            V_y_cmd_storage.append(V_y_cmd_saturation)
                            del_V_y_cmd = abs(V_y_cmd_storage[cnt_large]-V_y_cmd_storage[cnt_large-1])

                            #-- Prevent Marker's peak data
                            if del_V_y_cmd > Prevent_peak_small :
                                V_y_cmd_saturation = V_y_cmd_storage[cnt_large-1]

                            #-- Saturation
                            if V_y_cmd_saturation > Saturation_linear_small :
                                V_y_cmd = Saturation_linear_small
                            elif V_y_cmd_saturation < -1*Saturation_linear_small:
                                V_y_cmd = -1*Saturation_linear_small
                            else :
                                V_y_cmd = V_y_cmd_saturation

                            #-- Heading_err
                            Heading_err = yaw_marker_extra_kalman
                            W_z_cmd_saturation = Heading_err * P_heading_gain
                            W_z_cmd_storage.append(W_z_cmd_saturation)
                            del_W_z_cmd = abs(W_z_cmd_storage[cnt_large]-W_z_cmd_storage[cnt_large-1])

                            #-- Prevent from Marker's peak data
                            if del_W_z_cmd > Prevent_peak_small : 
                                W_z_cmd_saturation = W_z_cmd_storage[cnt_large-1]

                            #-- Saturation
                            if W_z_cmd_saturation > Saturation_angular_small : # 10 deg.
                                W_z_cmd = Saturation_angular_small # 10 deg/s
                            elif W_z_cmd_saturation < -1*Saturation_angular_small: 
                                W_z_cmd = -1*Saturation_angular_small
                            else :
                                W_z_cmd = W_z_cmd_saturation
                            
                            #-- Send velocity command
                            # velocity_cmd.header.stamp.secs = Pixhawk_time_secs
                            # velocity_cmd.header.stamp.nsecs = Pixhawk_time_nsecs
                            velocity_cmd.twist.linear.x = V_x_cmd
                            velocity_cmd.twist.linear.y = V_y_cmd
                            velocity_cmd.twist.linear.z = -0.3
                            velocity_cmd.twist.angular.z = W_z_cmd
                            velocity_command_pub.publish(velocity_cmd)

                                                # send RC input command
                            dt = 0.1
                            rc_values = controller.velocity_yaw_to_rc(0, 0, landing_vel, 0, dt)
                            send_rc_channels(rc_values)
                            # print(str(V_x_cmd)+"\t"+str(V_y_cmd)+"\t"+str(W_z_cmd))

                            data = [rospy.Time.from_sec(time.time()).to_sec()-seconds, kalmanfilter.stat_transform_translation_x, kalmanfilter.stat_transform_translation_y, kalmanfilter.stat_transform_translation_z, yaw_marker_extra_kalman, -1*V_x_cmd, -1*V_y_cmd, W_z_cmd]
                            time_graph.append(data[0])
                            kalman_x_graph.append(data[1])
                            kalman_y_graph.append(data[2])
                            kalman_z_graph.append(data[3])
                            kalman_yaw_graph.append(data[4])
                            V_x_graph.append(data[5])
                            V_y_graph.append(data[6])
                            W_yaw_graph.append(data[7])

                        elif ids_extra[0] == 2: # down right
                            print("ID : 2")
                            rvec_extra, tvec_extra, _ = aruco.estimatePoseSingleMarkers(corners_extra, marker_size_small, camera_matrix, camera_distortion)

                            #-- Obtain the rotation matrix tag->camera
                            R_ct_extra = np.matrix(cv2.Rodrigues(rvec_extra[0])[0])
                            R_tc_extra = R_ct_extra.transpose()
                            RotationMatrix_extra = np.matmul(R_flip, R_tc_extra)

                            #-- Get the attitude in terms of euler (Needs to be flipped first)
                            roll_marker_extra, pitch_marker_extra, yaw_marker_extra = rotationMatrixToEulerAngles(RotationMatrix_extra)

                            q3 = euler_to_quaternion(roll_marker_extra, pitch_marker_extra, yaw_marker_extra)
                            kalmanfilter.Kalman_Filter(3, 30.0, tvec_extra[0][0][0], tvec_extra[0][0][1], tvec_extra[0][0][2], q3[1], q3[2], q3[3], q3[0])
                            roll_marker_extra, pitch_marker_extra, yaw_marker_extra_kalman = euler_from_quaternion(kalmanfilter.stat_transform_rotation_x,kalmanfilter.stat_transform_rotation_y, kalmanfilter.stat_transform_rotation_z, kalmanfilter.stat_transform_rotation_w)

                            #-- Print the large marker position
                            position_marker_extra = "Extra MARKER x={} y={} z={} yaw={}".format(kalmanfilter.stat_transform_translation_x, kalmanfilter.stat_transform_translation_y, kalmanfilter.stat_transform_translation_z, yaw_marker_extra_kalman)
                            cv2.putText(frame, position_marker_extra, (0, 200), font, 1, (0, 0, 255), 2, cv2.LINE_AA)

                            #-- X_err
                            X_err = kalmanfilter.stat_transform_translation_y # image frame y-axis
                            V_x_cmd_saturation = -X_err * P_x_gain
                            V_x_cmd_storage.append(V_x_cmd_saturation)
                            del_V_x_cmd = abs(V_x_cmd_storage[cnt_large]-V_x_cmd_storage[cnt_large-1])

                            #-- Prevent Marker's peak data
                            if del_V_x_cmd > Prevent_peak_small :
                                V_x_cmd_saturation = V_x_cmd_storage[cnt_large-1]

                            #-- Saturation
                            if V_x_cmd_saturation > Saturation_linear_small :
                                V_x_cmd = Saturation_linear_small
                            elif V_x_cmd_saturation < -1*Saturation_linear_small:
                                V_x_cmd = -1*Saturation_linear_small
                            else :
                                V_x_cmd = V_x_cmd_saturation

                            #-- Y_err
                            Y_err = kalmanfilter.stat_transform_translation_x # image frame x-axis
                            V_y_cmd_saturation = -Y_err * P_y_gain
                            V_y_cmd_storage.append(V_y_cmd_saturation)
                            del_V_y_cmd = abs(V_y_cmd_storage[cnt_large]-V_y_cmd_storage[cnt_large-1])

                            #-- Prevent Marker's peak data
                            if del_V_y_cmd > Prevent_peak_small :
                                V_y_cmd_saturation = V_y_cmd_storage[cnt_large-1]

                            #-- Saturation
                            if V_y_cmd_saturation > Saturation_linear_small :
                                V_y_cmd = Saturation_linear_small
                            elif V_y_cmd_saturation < -1*Saturation_linear_small:
                                V_y_cmd = -1*Saturation_linear_small
                            else :
                                V_y_cmd = V_y_cmd_saturation

                            #-- Heading_err
                            Heading_err = yaw_marker_extra_kalman
                            W_z_cmd_saturation = Heading_err * P_heading_gain
                            W_z_cmd_storage.append(W_z_cmd_saturation)
                            del_W_z_cmd = abs(W_z_cmd_storage[cnt_large]-W_z_cmd_storage[cnt_large-1])

                            #-- Prevent from Marker's peak data
                            if del_W_z_cmd > Prevent_peak_small : 
                                W_z_cmd_saturation = W_z_cmd_storage[cnt_large-1]

                            #-- Saturation
                            if W_z_cmd_saturation > Saturation_angular_small : # 10 deg.
                                W_z_cmd = Saturation_angular_small # 10 deg/s
                            elif W_z_cmd_saturation < -1*Saturation_angular_small: 
                                W_z_cmd = -1*Saturation_angular_small
                            else :
                                W_z_cmd = W_z_cmd_saturation
                            
                            #-- Send velocity command
                            # velocity_cmd.header.stamp.secs = Pixhawk_time_secs
                            # velocity_cmd.header.stamp.nsecs = Pixhawk_time_nsecs
                            velocity_cmd.twist.linear.x = V_x_cmd
                            velocity_cmd.twist.linear.y = V_y_cmd
                            velocity_cmd.twist.linear.z = -0.3
                            velocity_cmd.twist.angular.z = W_z_cmd
                            velocity_command_pub.publish(velocity_cmd)

                            # send RC input command
                            dt = 0.1
                            rc_values = controller.velocity_yaw_to_rc(0, 0, landing_vel, 0, dt)
                            send_rc_channels(rc_values)
                            # print(str(V_x_cmd)+"\t"+str(V_y_cmd)+"\t"+str(W_z_cmd))

                            data = [rospy.Time.from_sec(time.time()).to_sec()-seconds, kalmanfilter.stat_transform_translation_x, kalmanfilter.stat_transform_translation_y, kalmanfilter.stat_transform_translation_z, yaw_marker_extra_kalman, -1*V_x_cmd, -1*V_y_cmd, W_z_cmd]
                            time_graph.append(data[0])
                            kalman_x_graph.append(data[1])
                            kalman_y_graph.append(data[2])
                            kalman_z_graph.append(data[3])
                            kalman_yaw_graph.append(data[4])
                            V_x_graph.append(data[5])
                            V_y_graph.append(data[6])
                            W_yaw_graph.append(data[7])

                        elif ids_extra[0] == 3: # down left
                            print("ID : 3")
                            rvec_extra, tvec_extra, _ = aruco.estimatePoseSingleMarkers(corners_extra, marker_size_small, camera_matrix, camera_distortion)

                            #-- Obtain the rotation matrix tag->camera
                            R_ct_extra = np.matrix(cv2.Rodrigues(rvec_extra[0])[0])
                            R_tc_extra = R_ct_extra.transpose()
                            RotationMatrix_extra = np.matmul(R_flip, R_tc_extra)

                            #-- Get the attitude in terms of euler (Needs to be flipped first)
                            roll_marker_extra, pitch_marker_extra, yaw_marker_extra = rotationMatrixToEulerAngles(RotationMatrix_extra)

                            q3 = euler_to_quaternion(roll_marker_extra, pitch_marker_extra, yaw_marker_extra)
                            kalmanfilter.Kalman_Filter(3, 30.0, tvec_extra[0][0][0], tvec_extra[0][0][1], tvec_extra[0][0][2], q3[1], q3[2], q3[3], q3[0])
                            roll_marker_extra, pitch_marker_extra, yaw_marker_extra_kalman = euler_from_quaternion(kalmanfilter.stat_transform_rotation_x,kalmanfilter.stat_transform_rotation_y, kalmanfilter.stat_transform_rotation_z, kalmanfilter.stat_transform_rotation_w)

                            #-- Print the large marker position
                            position_marker_extra = "Extra MARKER x={} y={} z={} yaw={}".format(kalmanfilter.stat_transform_translation_x, kalmanfilter.stat_transform_translation_y, kalmanfilter.stat_transform_translation_z, yaw_marker_extra_kalman)
                            cv2.putText(frame, position_marker_extra, (0, 200), font, 1, (0, 0, 255), 2, cv2.LINE_AA)

                            #-- X_err
                            X_err = kalmanfilter.stat_transform_translation_y # image frame y-axis
                            V_x_cmd_saturation = -X_err * P_x_gain
                            V_x_cmd_storage.append(V_x_cmd_saturation)
                            del_V_x_cmd = abs(V_x_cmd_storage[cnt_large]-V_x_cmd_storage[cnt_large-1])

                            #-- Prevent Marker's peak data
                            if del_V_x_cmd > Prevent_peak_small :
                                V_x_cmd_saturation = V_x_cmd_storage[cnt_large-1]

                            #-- Saturation
                            if V_x_cmd_saturation > Saturation_linear_small :
                                V_x_cmd = Saturation_linear_small
                            elif V_x_cmd_saturation < -1*Saturation_linear_small:
                                V_x_cmd = -1*Saturation_linear_small
                            else :
                                V_x_cmd = V_x_cmd_saturation

                            #-- Y_err
                            Y_err = kalmanfilter.stat_transform_translation_x # image frame x-axis
                            V_y_cmd_saturation = -Y_err * P_y_gain
                            V_y_cmd_storage.append(V_y_cmd_saturation)
                            del_V_y_cmd = abs(V_y_cmd_storage[cnt_large]-V_y_cmd_storage[cnt_large-1])

                            #-- Prevent Marker's peak data
                            if del_V_y_cmd > Prevent_peak_small :
                                V_y_cmd_saturation = V_y_cmd_storage[cnt_large-1]

                            #-- Saturation
                            if V_y_cmd_saturation > Saturation_linear_small :
                                V_y_cmd = Saturation_linear_small
                            elif V_y_cmd_saturation < -1*Saturation_linear_small:
                                V_y_cmd = -1*Saturation_linear_small
                            else :
                                V_y_cmd = V_y_cmd_saturation

                            #-- Heading_err
                            Heading_err = yaw_marker_extra_kalman
                            W_z_cmd_saturation = Heading_err * P_heading_gain
                            W_z_cmd_storage.append(W_z_cmd_saturation)
                            del_W_z_cmd = abs(W_z_cmd_storage[cnt_large]-W_z_cmd_storage[cnt_large-1])

                            #-- Prevent from Marker's peak data
                            if del_W_z_cmd > Prevent_peak_small : 
                                W_z_cmd_saturation = W_z_cmd_storage[cnt_large-1]

                            #-- Saturation
                            if W_z_cmd_saturation > Saturation_angular_small : # 10 deg.
                                W_z_cmd = Saturation_angular_small # 10 deg/s
                            elif W_z_cmd_saturation < -1*Saturation_angular_small: 
                                W_z_cmd = -1*Saturation_angular_small
                            else :
                                W_z_cmd = W_z_cmd_saturation
                            
                            #-- Send velocity command
                            # velocity_cmd.header.stamp.secs = Pixhawk_time_secs
                            # velocity_cmd.header.stamp.nsecs = Pixhawk_time_nsecs
                            velocity_cmd.twist.linear.x = V_x_cmd
                            velocity_cmd.twist.linear.y = V_y_cmd
                            velocity_cmd.twist.linear.z = -0.3
                            velocity_cmd.twist.angular.z = W_z_cmd
                            velocity_command_pub.publish(velocity_cmd)

                            # send RC input command
                            dt = 0.1
                            rc_values = controller.velocity_yaw_to_rc(0, 0, landing_vel, 0, dt)
                            send_rc_channels(rc_values)
                            # print(str(V_x_cmd)+"\t"+str(V_y_cmd)+"\t"+str(W_z_cmd))

                            data = [rospy.Time.from_sec(time.time()).to_sec()-seconds, kalmanfilter.stat_transform_translation_x, kalmanfilter.stat_transform_translation_y, kalmanfilter.stat_transform_translation_z, yaw_marker_extra_kalman, -1*V_x_cmd, -1*V_y_cmd, W_z_cmd]
                            time_graph.append(data[0])
                            kalman_x_graph.append(data[1])
                            kalman_y_graph.append(data[2])
                            kalman_z_graph.append(data[3])
                            kalman_yaw_graph.append(data[4])
                            V_x_graph.append(data[5])
                            V_y_graph.append(data[6])
                            W_yaw_graph.append(data[7])

                frame_resize = cv2.resize(frame, (640,360))
                
                #-- show the frame to our screen
                cv2.imshow("Image window", frame_resize)
                cv2.waitKey(1)
                # print(str(time.time() - last_change_time )+"\t"+str(descend_trig)+"\t"+str(last_change_time))
                out.write(frame_resize)

                # if cv2.waitKey(1) & 0xFF == ord('q') :
                if time.time() - last_change_time >= 5 and landing_procedure_trig == 2:
                    print("[Cam] Cam OFF!")
                    trig = 3
                    out.release()
                    cv2.destroyAllWindows()
                    print("Exiting the program.")  # 이 문장이 출력되면 sys.exit()가 호출될 것입니다.
                    sys.exit()  # 프로그램 전체를 종료합니다.
                try:
                    image_pub.publish(bridge.cv2_to_imgmsg(frame, "bgr8"))
                    rate.sleep()

                except CvBridgeError as e:
                    print(e)


##########################-- Draw graph --##########################
def Draw_graph() :
    plt.subplot(3,2,1)
    plt.title("Position X")
    plt.xlabel("Time [sec]")
    plt.ylabel("X [m]")
    plt.plot(time_graph, kalman_x_graph,c='r')
    plt.legend(['X'],loc='upper right')

    plt.subplot(3,2,3)
    plt.title("Position Y")
    plt.xlabel("Time [sec]")
    plt.ylabel("Y [m]")
    plt.plot(time_graph, kalman_y_graph,c='g')
    plt.legend(['Y'],loc='upper right')

    plt.subplot(3,2,5)
    plt.title("Position Z")
    plt.xlabel("Time [sec]")
    plt.ylabel("Z [m]")
    plt.plot(time_graph, kalman_z_graph,c='b')
    plt.legend(['Z'],loc='upper right')

    plt.subplot(3,2,2)
    plt.title("Velocity X")
    plt.xlabel("Time [sec]")
    plt.ylabel("Velocity X [m/s]")
    plt.plot(time_graph, V_x_graph, c='r')
    plt.legend(['v_x'],loc='upper right')

    plt.subplot(3,2,4)
    plt.title("Velocity Y")
    plt.xlabel("Time [sec]")
    plt.ylabel("Velocity Y [m/s]")
    plt.plot(time_graph, V_y_graph, c='g')
    plt.legend(['v_y'],loc='upper right')

    plt.subplot(3,2,6)
    plt.title("Angular Velocity Yaw")
    plt.xlabel("Time [sec]")
    plt.ylabel("Angular Velocity Yaw [rad/s]")
    plt.plot(time_graph, W_yaw_graph, c='b')
    plt.legend(['w_yaw'],loc='upper right')

    plt.tight_layout()
    plt.savefig("fig1.png", dpi=1500)
    plt.show()

def start_service(req):
    global process
    
    if process is None:
        rospy.loginfo("Start service received")
        process = Thread(target=Image_converter)
        process.start()
        rospy.loginfo("Starting aruco...")
        return arucoStartResponse(success=True)
    else:
        rospy.loginfo("Start error")
        return arucoStartResponse(success=False)

def aruco_service_server():
    rospy.init_node('aruco', anonymous=False)
    rospy.Service('aruco_start', arucoStart, start_service)
    rospy.loginfo("aruco_service is ready.")
    rospy.spin()

if __name__ == "__main__":
    aruco_service_server()




