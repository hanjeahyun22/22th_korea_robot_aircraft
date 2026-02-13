#!/usr/bin/env python

# =============================================================================================================================================    
# ============================                              코드 실행을 위한 import                                 ==============================
# ============================================================================================================================================= 

from __future__ import print_function
import sys
# sys.path.insert(1, '/home/fdl/darknet/') # < 폴더 위치 확인 필요
sys.path.insert(1, '/media/nvidia/sd/darknet') # < 폴더 위치 확인 필요
import rospy
import cv2
import math
import numpy as np
import os

from std_msgs.msg import Float64
from sensor_msgs.msg import Image, NavSatFix
from cv_bridge import CvBridge, CvBridgeError
from geometry_msgs.msg import PoseStamped
from pymavlink import mavutil

# from my_service_pkg.srv import AvoidObstacles, AvoidObstaclesResponse # < pkg 확인 필요
# from my_service_pkg.srv import StopAvoidObstacles, StopAvoidObstaclesResponse # < pkg 확인 필요
from pnuav.srv import AvoidObstacles, AvoidObstaclesResponse # < pkg 확인 필요
from pnuav.srv import StopAvoidObstacles, StopAvoidObstaclesResponse, arucoStart # < pkg 확인 필요

from darknet_images import image_detection
from darknet import load_network

# =============================================================================================================================================    
# ============================                           코드 실행 전 상수 & 주소 선언                              ================================
# ============================                        !실행 전 반드시 설정이 맞는지 확인 할 것!                       ================================
# =============================================================================================================================================

# *****************************************************************    
# ******************      좌표 관련 설정   ***************************
# *****************************************************************

# WP7, WP8, WP_ref 설정(태안)
#lat = [36.660226 , 36.661078 , 36.661078]
#lon = [126.342404 , 126.342193 , 126.342193]
#alt_AGL = [30, 5, 0]

# # WP7, WP8, WP_ref 설정(양산)
# lat = [35.321305 , 35.321425 , 35.321425]
# lon = [129.010628 , 129.010365 , 129.010365]
# alt_AGL = [30, 5, 0]

# WP7, WP8, WP_ref 설정(양산 테스트 코드"Only_Avoidance_check_YANGSAN.py")
lat = [35.321064 , 35.321425 , 35.321425]
lon = [129.011013 , 129.010365 , 129.010365]
alt_AGL = [5, 2, 0]

# *****************************************************************    
# ***************        YOLO 관련 설정   ***************************
# *****************************************************************
# YOLO를 실행할 것인가? YES 면 1, NO면 0
YOLO = 1

if YOLO == 1:
    # darknet 설정
    # cfg = "/home/fdl/darknet/cfg/yolov4-obj.cfg"
    # weights = "/home/fdl/darknet/backup/yolov4-obj_final.weights"
    # datafile = "/home/fdl/darknet/build/darknet/x64/data/obj.data"
    cfg = "/media/nvidia/sd/darknet/cfg/yolov4-obj.cfg"
    weights = "/media/nvidia/sd/darknet/backup/yolov4-obj_final.weights"
    datafile = "/media/nvidia/sd/darknet/build/darknet/x64/data/obj.data"
    thresh = 0.5
    network, class_names, class_colors = load_network(cfg, datafile,  weights, 1)

# *****************************************************************    
# **********************    미션 관련 설정   *************************
# *****************************************************************
# detection이 안될 경우를 대비해 해당 number waypoint에 도달하면 강제로 한 쪽으로 수행
# number_to_RL이 0이면 해당 기능 OFF
# RR, LL을 1 또는 0을 입력하여 오른쪽(R) 왼쪽(L) 경로 강제 설정, 둘 다 1이면 왼쪽 길(L)로 수행
# 해당 기능 되면 YOLO 강제 OFF
number_to_RL = 5
RR = 1
LL = 0

# 코드가 닫히는 거리 설정
distance_to_Shutdown = 1
# 각 waypoint별 다음 목표 waypoint로 변환되기 위한 도달 거리 설정
distance_to_next_waypoint = 0.5
# detection이 시작하는 frame 설정
frame_to_starting_detection = 5
# 움직이지 않을 때 frame 일정 도달하면 send_waypoint 한번 실행
frame_to_move = 50
# corrider 내 waypoint 개수
num_points = 11
# corrider 내 변경한 WP가 중심 WP에 얼마나 떨어져 있는지
d = 2
# detection 횟수   
num_total_detection = 5


# *****************************************************************    
# **********************    카메라 관련 설정   ***********************
# *****************************************************************
# 카메라 180도 회전 (회전 시 1, 아닐 시 0 입력)
rotation = 1
# 카메라 화각
fov = 70
# darknet 이미지 해상도
darknet_w = 416
darknet_h = 416

# MAVLink 연결 초기화
master = mavutil.mavlink_connection('udpin:0.0.0.0:14550')
master.wait_heartbeat()

# ROS Service 초기화
process = None
sub = None  # Initialize the subscriber variable

# WGS84 상수 설정
WGS84_A = 6378137.0
WGS84_F = 1 / 298.257223563
WGS84_B = WGS84_A * (1 - WGS84_F)
WGS84_E2 = 1 - (WGS84_B / WGS84_A) ** 2
WGS84_E2_PRIME = (WGS84_A / WGS84_B) ** 2 - 1

# # 데이터 기록용
# f = open("/home/fdl/catkin_ws/src/my_service_pkg/obstacle/data.txt",'w')
# g = '/home/fdl/catkin_ws/src/my_service_pkg/obstacle/WPlist.txt'
# h = '/home/fdl/catkin_ws/src/my_service_pkg/obstacle/Obstacle_Detection'
f = open("/home/nvidia/ardu_ws/src/pnuav/obstacle/data.txt",'w')
g = '/home/nvidia/ardu_ws/src/pnuav/obstacle/WPlist.txt'
h = '/home/nvidia/ardu_ws/src/pnuav/obstacle/Obstacle_Detection'
png = '.png'

# =============================================================================================================================================    
# ======================                                    비행 및 미션 에 필요한 함수 정의                             ============================
# ============================================================================================================================================= 

# *****************************************************************    
# ***************        서비스 함수   ***************************
# *****************************************************************

# 착륙 코드 실행 함수
def call_aruco_start_service():
    rospy.wait_for_service('aruco_start')
    try:
        start_service = rospy.ServiceProxy('aruco_start', arucoStart)
        resp = start_service()
        return resp.success
    except rospy.ServiceException as e:
        rospy.logerr(f"Service call failed: {e}")
        return False

# *****************************************************************    
# ***************        좌표 변환 함수   ***************************
# *****************************************************************

# 좌표 변환 함수 (LLA -> ECEF)
def lla_to_ecef(lat, lon, alt):
    lat = np.radians(lat)  # 위도를 라디안으로 변환
    lon = np.radians(lon)  # 경도를 라디안으로 변환
    xi = np.sqrt(1 - WGS84_E2 * np.sin(lat) ** 2)  # 변환 계수 계산
    x = (WGS84_A / xi + alt) * np.cos(lat) * np.cos(lon)  # ECEF x 좌표 계산
    y = (WGS84_A / xi + alt) * np.cos(lat) * np.sin(lon)  # ECEF y 좌표 계산
    z = (WGS84_A * (1 - WGS84_E2) / xi + alt) * np.sin(lat)  # ECEF z 좌표 계산
    return x, y, z  # ECEF 좌표 반환

# 좌표 변환 함수 (ECEF -> ENU)
def ecef_to_enu(x, y, z, lat0, lon0, alt0):
    x0, y0, z0 = lla_to_ecef(lat0, lon0, alt0)  # 기준점의 ECEF 좌표 계산
    lat0 = np.radians(lat0)  # 기준점 위도를 라디안으로 변환
    lon0 = np.radians(lon0)  # 기준점 경도를 라디안으로 변환
    t = np.array([
        [-np.sin(lon0), np.cos(lon0), 0],
        [-np.sin(lat0) * np.cos(lon0), -np.sin(lat0) * np.sin(lon0), np.cos(lat0)],
        [np.cos(lat0) * np.cos(lon0), np.cos(lat0) * np.sin(lon0), np.sin(lat0)]
    ])  # 변환 행렬 계산
    dx = x - x0  # ECEF x 좌표 차이
    dy = y - y0  # ECEF y 좌표 차이
    dz = z - z0  # ECEF z 좌표 차이
    enu = np.dot(t, np.array([dx, dy, dz]))  # ENU 좌표 계산
    return enu[0], enu[1], enu[2]  # ENU 좌표 반환

# 좌표 변환 함수 (LLA -> ENU)
def lla_to_enu(lat, lon, alt, lat0, lon0, alt0):
    x, y, z = lla_to_ecef(lat, lon, alt)  # lla를 ECEF로 변환
    xEast, yNorth, zUp = ecef_to_enu(x, y, z, lat0, lon0, alt0)  # ECEF를 ENU로 변환
    xEast = np.round(xEast,6) # 소숫점 6자리로 변환
    yNorth = np.round(yNorth,6)
    zUp = np.round(zUp,6)
    return xEast, yNorth, zUp  # ENU 좌표 반환

# 좌표 변환 함수 (ENU -> ECEF)
def enu_to_ecef(xEast, yNorth, zUp, lat0, lon0, alt0):
    x0, y0, z0 = lla_to_ecef(lat0, lon0, alt0)  # 기준점의 ECEF 좌표 계산
    lat0 = np.radians(lat0)  # 기준점 위도를 라디안으로 변환
    lon0 = np.radians(lon0)  # 기준점 경도를 라디안으로 변환
    t_inv = np.array([
        [-np.sin(lon0), -np.sin(lat0) * np.cos(lon0), np.cos(lat0) * np.cos(lon0)],
        [np.cos(lon0), -np.sin(lat0) * np.sin(lon0), np.cos(lat0) * np.sin(lon0)],
        [0, np.cos(lat0), np.sin(lat0)]
    ])  # 변환 행렬의 역행렬 계산
    ecef = np.dot(t_inv, np.array([xEast, yNorth, zUp]))  # ECEF 좌표 계산
    x = ecef[0] + x0  # ECEF x 좌표 계산
    y = ecef[1] + y0  # ECEF y 좌표 계산
    z = ecef[2] + z0  # ECEF z 좌표 계산
    return x, y, z  # ECEF 좌표 반환

# 좌표 변환 함수 (ECEF -> LLA)
def ecef_to_lla(x, y, z):
    p = np.sqrt(x ** 2 + y ** 2)  # 거리 계산
    theta = np.arctan2(z * WGS84_A, p * WGS84_B)  # θ 값 계산
    lon = np.arctan2(y, x)  # 경도 계산
    lat = np.arctan2(z + WGS84_E2_PRIME * WGS84_B * np.sin(theta) ** 3, p - WGS84_E2 * WGS84_A * np.cos(theta) ** 3)  # 위도 계산
    N = WGS84_A / np.sqrt(1 - WGS84_E2 * np.sin(lat) ** 2)  # N 값 계산
    alt = p / np.cos(lat) - N  # 고도 계산
    lat = np.degrees(lat)  # 위도를 도 단위로 변환
    lon = np.degrees(lon)  # 경도를 도 단위로 변환
    return lat, lon, alt  # LLA 좌표 반환

# 좌표 변환 함수 (ENU -> LLA)
def enu_to_lla(xEast, yNorth, zUp, lat0, lon0, alt0):
    x, y, z = enu_to_ecef(xEast, yNorth, zUp, lat0, lon0, alt0)  # ENU를 ECEF로 변환
    lat, lon, alt = ecef_to_lla(x, y, z)  # ECEF를 LLA로 변환
    return lat, lon, alt  # LLA 좌표 반환

# *****************************************************************    
# ***************        자세 변환 함수   ***************************
# *****************************************************************

# 쿼터시안 to 오일러
def euler_from_quaternion(current_pose):
    x = current_pose.pose.orientation.x # 현재 쿼터시안 각
    y = current_pose.pose.orientation.y
    z = current_pose.pose.orientation.z
    w = current_pose.pose.orientation.w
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

# 오일러 to 쿼터시안
def quaternion_from_euler(roll, pitch, yaw):
  qx = np.sin(roll/2) * np.cos(pitch/2) * np.cos(yaw/2) - np.cos(roll/2) * np.sin(pitch/2) * np.sin(yaw/2)
  qy = np.cos(roll/2) * np.sin(pitch/2) * np.cos(yaw/2) + np.sin(roll/2) * np.cos(pitch/2) * np.sin(yaw/2)
  qz = np.cos(roll/2) * np.cos(pitch/2) * np.sin(yaw/2) - np.sin(roll/2) * np.sin(pitch/2) * np.cos(yaw/2)
  qw = np.cos(roll/2) * np.cos(pitch/2) * np.cos(yaw/2) + np.sin(roll/2) * np.sin(pitch/2) * np.sin(yaw/2)
  return [qx, qy, qz, qw]

# *****************************************************************    
# *************** 비행에 필요한 조작에 대한 함수 ************************
# ***************************************************************** 

# 초기 고도 설정 콜백 함수
def set_reference_altitude(msg):
    global current_gps, altitude
    current_gps = msg
    altitude = current_gps.altitude

# 로컬 위치 콜백 함수
def local_pose_cb(msg):
    global current_pose
    current_pose = msg  # 현재 위치 업데이트

# ************************ > ********   *******************
# *글로벌 위치(GPS) 콜백 함수* > *거리계산* & *초기 send waypoint*
# ************************ > ********   *******************
def global_pose_cb(msg):
    global current_gps, frame_total
    current_gps = msg  # 현재 GPS 위치 업데이트
    frame_total += 1
    if frame_total == 1: # 초기 send_interpolated_points
        send_interpolated_points()
    calculate_mission_distance()

# 헤딩 콜백 함수
def heading_cb(msg):
    global current_heading
    current_heading = msg.data # 현재 헤딩 값 업데이트
    if current_heading > 180:
        current_heading = current_heading - 360

# 웨이포인트로 이동 명령 전송 함수
def send_waypoint(target_lat, target_lon, target_alt):
    master.mav.mission_item_int_send(
        master.target_system,
        master.target_component,
        0,  # 시퀀스 번호
        mavutil.mavlink.MAV_FRAME_GLOBAL_RELATIVE_ALT,  # 프레임
        mavutil.mavlink.MAV_CMD_NAV_WAYPOINT,  # 명령
        2,  # 현재
        1,  # 자동 계속
        0, 0, 0, 0,  # 파라미터
        int(target_lat * 1e7),  # 위도
        int(target_lon * 1e7),  # 경도
        target_alt)  # 고도

# 두 지점간의 2차원 거리 계산 함수
def calculate_linear_distance(lat1, lon1, lat2, lon2):
    # 위도와 경도를 라디안으로 변환
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    
    # Haversine 공식으로 거리 계산
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    distance = WGS84_A * c
    return distance

# 두 지점간의 3차원 거리 계산 함수
def calculate_3d_distance(lat1, lon1, alt1, lat2, lon2, alt2):
    # 위도와 경도를 라디안으로 변환
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    
    # Haversine 공식으로 2D 거리 계산
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    distance_2d = WGS84_A * c
    
    # 고도를 포함한 3D 거리 계산
    distance_3d = np.sqrt(distance_2d ** 2 + (alt2 - alt1) ** 2)
    
    return distance_3d

# 두 지점 간에 waypoint를 설정한 개수 만큼 나누는 함수
def interpolate_points(xEast,yNorth,zUp):
    start_point = np.array([xEast[0], yNorth[0], zUp[0]])
    end_point = np.array([xEast[1], yNorth[1], zUp[1]])
    t = np.linspace(0, 1, num_points)
    xyz_ip = np.array([start_point + (end_point - start_point) * ti for ti in t])
    return xyz_ip

# interpolate_points를 좌우로 이동시킨 좌표 x_R,y_R,x_L,y_L 계산
def WP_ip_RL(xyz_ip,xEast,yNorth):
    # 주어진 점과 직선의 기울기와 y절편
    x0, y0 = xyz_ip[:(num_points-1),0], xyz_ip[:(num_points-1),1]
    x00, y00 = xEast[1], yNorth[1]

    # 기울기(m) 계산
    m = (y00 - y0) / (x00 - x0)

    # y절편(c) 계산
    c = y0 - m * x0

    # 수직선의 기울기
    m_perp = -1 / m

    # 수직선의 방정식: y - y0 = m_perp * (x - x0)
    # y = m_perp * x + (y0 - m_perp * x0)
    c_perp = y0 - m_perp * x0

    # 거리 d만큼 떨어진 점을 찾기

    # 거리 공식을 사용하여 수직선 상의 두 점 계산
    # (x - x0)^2 + (y - y0)^2 = d^2
    # y = m_perp * x + c_perp
    # (x - x0)^2 + (m_perp * x + c_perp - y0)^2 = d^2
    A = 1 + m_perp**2
    B = 2 * m_perp * (c_perp - y0) - 2 * x0
    C = (c_perp - y0)**2 + x0**2 - d**2
    delta = B**2 - 4 * A * C

    # 두 점의 x좌표를 계산
    x1 = (-B + np.sqrt(delta)) / (2 * A)
    x2 = (-B - np.sqrt(delta)) / (2 * A)

    # 두 점의 y좌표를 계산
    y1 = m_perp * x1 + c_perp
    y2 = m_perp * x2 + c_perp

    # 좌우 계산
    if y00 > y0[0]:
        x_R,y_R = x1,y1
        x_L,y_L = x2,y2
    else:
        x_L,y_L = x1,y1
        x_R,y_R = x2,y2
    return(x_R,y_R,x_L,y_L)

# ***************************************************************** > ******
# ***************************** 카메라 ***************************** > *YOLO*
# ***************************************************************** > ******

# 카메라 콜백 함수
def camera(msg): # >>> YOLO
    global img_w, img_h
    try:
        image = CvBridge().imgmsg_to_cv2(msg, "bgr8")
        if rotation == 1: # 화면 회전
            image = cv2.rotate(image, cv2.ROTATE_180)

        if YOLO == 1:
            if num_detection < num_total_detection and frame_total > frame_to_starting_detection: # 오류 방지를 위해 초기 프레임에 YOLO를 사용하지 않음.
                    Detection(image)            
            if num_detection >= 1:
                for i in range(num_detection):
                    top_left_x = int(bbox_x[0,i] - bbox_w[0,i] / 2)
                    top_left_y = int(bbox_y[0,i] - bbox_h[0,i] / 2)
                    bottom_right_x = int(bbox_x[0,i] + bbox_w[0,i] / 2)
                    bottom_right_y = int(bbox_y[0,i] + bbox_h[0,i] / 2)
                    cv2.rectangle(image, (top_left_x, top_left_y), (bottom_right_x, bottom_right_y), (0, 0, 255), 3)
        scale_percent = 50
        img_w = image.shape[1]
        img_h = image.shape[0]
        new_w = int(img_w * scale_percent / 100)
        new_h = int(img_h * scale_percent / 100)
        dim = (new_w, new_h)
        resized = cv2.resize(image, dim, interpolation = cv2.INTER_AREA)
        cv2.imshow("Front Camera (resized)", resized)

    except CvBridgeError as e:
        print(e)
    cv2.waitKey(3)

# =============================================================================================================================================    
# =============================                             객채 인식 & 경로 생성                              ====================================
# =============================================================================================================================================

# ***************************************************************** > ************************
# ****************************** YOLO ***************************** > *장애물 좌우 확인 및 WP 변경*
# ***************************************************************** > ************************
def Detection(image):
    print("YOLO 검출 중")
    global R, L, bbox_x, bbox_y, bbox_w, bbox_h, obstacle_mean, num_detection , angle_with_target, obstacle
    image, detections = image_detection(image,network,class_names,class_colors,thresh)
    bbox = extract_bbox(detections)
    if bbox is not None:
        bbox_x[0,num_detection] = bbox[0]/darknet_w*img_w
        bbox_y[0,num_detection] = bbox[1]/darknet_h*img_h
        bbox_w[0,num_detection] = bbox[2]/darknet_w*img_w
        bbox_h[0,num_detection] = bbox[3]/darknet_h*img_h
        angle_with_target = math.atan2(yNorth[2]-yNorth_now,xEast[2]-xEast_now)
        obstacle[0,num_detection] = current_heading + fov*(bbox_x[0,num_detection]-img_w/2)/img_w - angle_with_target
        num_detection += 1
        obstacle_mean = np.sum(obstacle)/num_detection
        cv2.imwrite(f"{h}_{num_detection}{png}",image)
        # 장애물 좌우 확인
        if num_detection == num_total_detection:
            if obstacle_mean < 0: # 장애물이 왼쪽에 있으니 오른쪽 길
                R = 1
                L = 0
            elif obstacle_mean >= 0: # 장애물이 왼쪽에 있으니 왼쪽 길
                R = 0
                L = 1
        RightorLeft(R,L)

# darknet yolo 함수
def extract_bbox(detections):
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

# ***************************************************************** > ****************************
# ******************** 장애물 좌우 확인 및 WP 변경 ********************* > *lat_ip, lon_ip, alt_ip 변경*
# ***************************************************************** > ****************************
def RightorLeft(R,L):
    global lat_ip, lon_ip, alt_ip
    if R == 1:
        xyz_ip[:(num_points-1),0] = x_R
        xyz_ip[:(num_points-1),1] = y_R
    elif L == 1:
        xyz_ip[:(num_points-1),0] = x_L
        xyz_ip[:(num_points-1),1] = y_L
    lat_ip, lon_ip, alt_ip = enu_to_lla(xyz_ip[:,0],xyz_ip[:,1],xyz_ip[:,2],lat[2],lon[2],alt[2])

# ***************************************************************** > *************   ******* 
# **************************** 거리 계산 **************************** > *Send xyz_ip* & *print*
# ***************************************************************** > *************   *******
def calculate_mission_distance():
    global number, frame_now, xEast_now, yNorth_now, zUp_now, distance, distance_3d, distance_ip, distance_ip_nextWP, YOLO, R, L, detection_fail_R, detection_fail_L
    frame_now += 1
    xEast_now, yNorth_now, zUp_now = lla_to_enu(current_gps.latitude, current_gps.longitude, current_gps.altitude, lat[2], lon[2], alt_ref) # LLA to ENU
    distance = calculate_linear_distance(current_gps.latitude, current_gps.longitude, lat[1], lon[1])
    distance_3d = calculate_3d_distance(current_gps.latitude, current_gps.longitude, current_gps.altitude, lat[1], lon[1], alt[1])
    distance_ip = calculate_3d_distance(current_gps.latitude, current_gps.longitude, current_gps.altitude, lat_ip, lon_ip, alt_ip)
    distance_ip_nextWP = distance_ip[number]
    if distance_ip_nextWP < distance_to_next_waypoint:
        number += 1
        if num_detection < num_total_detection and number == number_to_RL:
            YOLO = 0
            R = RR
            L = LL
            detection_fail_R = RR
            detection_fail_L = LL
            RightorLeft(R,L)
        if number > num_points-1:
            number = num_points-1
        send_interpolated_points()
    if frame_now > frame_to_move:
        send_interpolated_points()
    print_on_terminal()

# *****************************************************************    
# ****************** Send xyz_ip *********************
# *****************************************************************
def send_interpolated_points():
    global frame_now
    frame_now = 0 # 프레임 초기화
    send_waypoint(lat_ip[number],lon_ip[number],alt_ip[number]-alt_ref)

# *****************************************************************    
# ****************************** print ****************************
# *****************************************************************
def print_on_terminal():
    os.system('clear')

    print("1. total frame : ",frame_total, "/ now frame :",frame_now, "of " ,frame_to_move)

    if obstacle_mean is None:
        print("2. NO DETECTION")
    else:
        print("2. 검출된 obstacles",obstacle,"[",num_detection,"/",num_total_detection,"]")
    if R == 1 and num_detection == num_total_detection:
        print("왼쪽 장애물, 오른쪽 경로로 이동, obstacle 평균 :", obstacle_mean, "< 0")
    elif R == 1 and num_detection <= num_total_detection:
        print("검출 실패, 오른쪽 경로로 강제 이동")
    elif L == 1 and num_detection == num_total_detection:
        print("오른쪽 장애물, 왼쪽 경로로 이동, obstacle 평균 :", obstacle_mean, "> 0")
    elif L == 1 and num_detection <= num_total_detection:
        print("검출 실패, 왼쪽 경로로 강제 이동")

    print("3. 시작위치       : ", "x =", f"{xEast[0]:.2f}", "("f"{lat[0]:.6f}"")",
        ", y =", f"{yNorth[0]:.2f}", "("f"{lon[0]:.6f}"")",
        ", z =", f"{zUp[0]:.2f}", "("f"{alt[0]:.6f}"")")
    
    print("4. 최종목표위치   : ", "x =", f"{xEast[1]:.2f}", "("f"{lat[1]:.6f}"")",
        ", y =", f"{yNorth[1]:.2f}", "("f"{lon[1]:.6f}"")",
        ", z =", f"{zUp[1]:.2f}", "("f"{alt[1]:.6f}"")")
    print("최종목표까지 남은 거리 :", f"{distance_3d:.2f}")

    print("5. 현재목표위치   : ", "x =", f"{xyz_ip[number][0]:.2f}", "("f"{lat_ip[number]:.6f}"")",
        ", y =", f"{xyz_ip[number][1]:.2f}", "("f"{lon_ip[number]:.6f}"")",
        ", z =", f"{xyz_ip[number][2]:.2f}", "("f"{(alt_ip[number]):.6f}"")")
    print("[",number,"/",num_points,"]","현재목표까지 남은 거리 :", f"{distance_ip_nextWP:.2f}")

    print("6. 현재위치 & 자세: ", "x =", f"{xEast_now:.2f}", "("f"{current_gps.latitude:.6f}"")",
        ", y =",f"{yNorth_now:.2f}", "("f"{current_gps.longitude:.6f}"")",
        ", z =",f"{zUp_now:.2f}", "("f"{current_gps.altitude:.6f}"")"
        ", yaw = ",current_heading)
    
    print('x of WPlist:',np.round(xyz_ip[:,0]))
    print('y of WPlist:',np.round(xyz_ip[:,1]))
    print('z of WPlist:',np.round(xyz_ip[:,2]))

    f.write(str(current_gps.latitude)+"\t"+str(current_gps.longitude)+"\t"+str(current_gps.altitude-alt_ref)+"\t"+str(distance)+"\n")
    if distance_3d <= distance_to_Shutdown:
        f.close()
        call_aruco_start_service()
        rospy.signal_shutdown('Shutdown signal received')

# =============================================================================================================================================    
# =============================                         ROS service 함수                                    ====================================
# ============================================================================================================================================= 
def handle_obstacle_avoidance(req):
    global process,sub
    rospy.loginfo("Received start obstacle avoidance request")
    if process is None:
        rospy.loginfo("Start obstacle avoidance")
        process = 1
        rospy.loginfo("Setting up image subscriber")
        rospy.Subscriber('/mavros/local_position/pose', PoseStamped, local_pose_cb)
        rospy.Subscriber('/mavros/global_position/global', NavSatFix, global_pose_cb)
        rospy.Subscriber('/mavros/global_position/compass_hdg', Float64, heading_cb)
        #rospy.Subscriber("/cam_f/image_raw",Image,camera)
        rospy.Subscriber("/front_cam/image_raw",Image,camera)
        rospy.loginfo("Subscriber set up")
        return AvoidObstaclesResponse(success=True)
    else:
        rospy.loginfo("Service is already running")
        return AvoidObstaclesResponse(success=False)
    
def stop_handle_obstacle_avoidance(req):
    global process,sub
    rospy.loginfo("Received stop obstacle avoidance request")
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
    rospy.Service('obstacle_avoidance_client', AvoidObstacles, handle_obstacle_avoidance)
    rospy.Service('stop_obstacle_avoidance_client', StopAvoidObstacles, stop_handle_obstacle_avoidance)
    rospy.loginfo("Ready to avoid obstacles.")
    rospy.spin()

# =============================================================================================================================================    
# =============================                             main 함수                                       ====================================
# ============================================================================================================================================= 
def main(args):
    global xEast, yNorth, zUp, altitude, alt, alt_ref, xyz_ip, lat_ip, lon_ip, alt_ip , x_R, y_R, x_L, y_L, frame_total, frame_now, bbox_x,bbox_y,bbox_w,bbox_h, obstacle, obstacle_mean, number, num_detection, R, L

    # ROS Node
    rospy.init_node('obstacle_avoidance_server', anonymous=True)

    # alt ref # 반드시 지상에서 코드를 실행할 것.
    altitude = None
    alt_ref = None
    while altitude is None:
        rospy.Subscriber('/mavros/global_position/global', NavSatFix, set_reference_altitude)
    alt_ref = altitude
    alt = [alt_ref + alt_AGL[0], alt_ref + alt_AGL[1], alt_ref + alt_AGL[2]]

    # LLA to ENU
    xEast, yNorth, zUp = lla_to_enu(lat, lon, alt, lat[2], lon[2], alt[2])

    # interpolate waypoint
    xyz_ip = interpolate_points(xEast,yNorth,zUp)
    lat_ip, lon_ip, alt_ip = enu_to_lla(xyz_ip[:,0],xyz_ip[:,1],xyz_ip[:,2],lat[2],lon[2],alt[2])
    x_R,y_R,x_L,y_L = WP_ip_RL(xyz_ip,xEast,yNorth)

    # 초기 설정 맞는지 확인 좌표
    os.system('clear')
    print("시작위치       : ", "x =", f"{xEast[0]:.2f}", "("f"{lat[0]:.6f}"")",
        ", y =", f"{yNorth[0]:.2f}", "("f"{lon[0]:.6f}"")",
        ", z =", f"{zUp[0]:.2f}", "("f"{alt[0]:.6f}"")")
    print("최종목표위치   : ", "x =", f"{xEast[1]:.2f}", "("f"{lat[1]:.6f}"")",
        ", y =", f"{yNorth[1]:.2f}", "("f"{lon[1]:.6f}"")",
        ", z =", f"{zUp[1]:.2f}", "("f"{alt[1]:.6f}"")")
    print("********************************************")
    print('WP x:',np.round(xyz_ip[:,0]))
    print('WP y:',np.round(xyz_ip[:,1]))
    print("********************************************")
    print('WP x_R:',np.round(x_R))
    print('WP y_R:',np.round(y_R))
    print("********************************************")
    print('WP x_L:',np.round(x_L))
    print('WP y_L:',np.round(y_L))
    print("********************************************")
    print('WP z:',np.round(xyz_ip[:,2]))

    # 계산에 필요한 초기 변수들 선언
    frame_total = 0
    frame_now = 0
    num_detection = 0
    bbox_x = np.zeros((1, num_total_detection))
    bbox_y = np.zeros((1, num_total_detection))
    bbox_w = np.zeros((1, num_total_detection))
    bbox_h = np.zeros((1, num_total_detection))
    obstacle = np.zeros((1, num_total_detection))
    obstacle_mean = None
    number = 1
    R = 0
    L = 0

    WPlist = np.stack((xyz_ip[:(num_points-1),0],xyz_ip[:(num_points-1),1],x_L,y_L,x_R,y_R,xyz_ip[:(num_points-1),2]),axis=1)
    np.savetxt(g,WPlist)

if __name__ == "__main__":
    main(sys.argv)    
    obstacle_avoidance_server()
