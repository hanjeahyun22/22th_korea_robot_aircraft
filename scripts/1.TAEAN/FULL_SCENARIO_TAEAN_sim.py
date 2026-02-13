#!/usr/bin/env python

# =============================================================================================================================================    
# ============================                              코드 실행을 위한 import                                 ==============================
# ============================================================================================================================================= 


import rospy
import mavros
from sensor_msgs.msg import NavSatFix
from mavros_msgs.msg import State, Waypoint, WaypointReached, WaypointList
from mavros_msgs.srv import CommandBool, SetMode, CommandTOL, WaypointPush, WaypointPushRequest, WaypointClear
from geometry_msgs.msg import PoseStamped, TwistStamped
from pymavlink import mavutil
from std_msgs.msg import Float64
from math import radians, degrees, atan2, cos, sin
import numpy as np
import pandas as pd
import csv
# from heading_control import*
# from landing_lsh_0808 import*
import sys
# sys.path.insert(1, '/home/nvidia/ardu_ws/src/pnuav/scripts/aruco')
# from landing_lsh_0827 import*
import threading
from datetime import datetime
import os

# =============================================================================================================================================    
# ============================                              코드 실행 전 상수 선언                                 ================================
# =============================================================================================================================================  



# 현재 상태, 위치, GPS, 방향, 속도, 경로점 리스트, 경로점 인덱스, 미션 플래그, 경로점 플래그 초기화
current_state = None
current_pose = None
current_gps = None
current_heading = None
current_speed = 0
waypoints_list = []
current_waypoint_index = 0
mission_flag = 0
waypoint_flag = 0
waypoints = []
vtol_mission_flag = None
vtol_waypoint_flag = None
waypoint_for_log = 1
start_alt = None
ref_alt = None
ref_lat = None
ref_lon = None
ACCEPTANCE_RADIUS = 5
LOITER_RADIUS = 60
not_print = 0
global landing_flag
landing_flag = 0
global a
a = 0
HEADING_TOLERANCE = 3


log_thread_event = threading.Event()  # 스레드 종료를 위한 이벤트 생성

# 사용자로부터 받은 파라미터 설정
FIXED_WING_SPEED = 20  # 고정익 속도: 20m/s
TURNING_FIXED_WING_SPEED = 15 # 선회구간에서 15m/s로 속도 비행
TRANISITIOM_SPEED = 12  # 변환 속도: 12m/s
ROTARY_WING_SPEED = 5  # 회전익 속도: 5m/s


# WGS84 상수 설정
WGS84_A = 6378137.0
WGS84_F = 1 / 298.257223563
WGS84_B = WGS84_A * (1 - WGS84_F)
WGS84_E2 = 1 - (WGS84_B / WGS84_A) ** 2
WGS84_E2_PRIME = (WGS84_A / WGS84_B) ** 2 - 1




# =============================================================================================================================================    
# ============================                               class 선언                                                 ========================
# =============================================================================================================================================  



# PID 컨트롤러 클래스 정의
class PID:
    def __init__(self, Kp, Ki, Kd):
        self.Kp = Kp  # 비례 이득 설정
        self.Ki = Ki  # 적분 이득 설정
        self.Kd = Kd  # 미분 이득 설정
        self.prev_error = 0  # 이전 오차 값 초기화
        self.integral = 0  # 적분 값 초기화

    # PID 업데이트 함수
    def update(self, error, dt):
        self.integral += error * dt  # 적분 값 계산
        derivative = (error - self.prev_error) / dt  # 미분 값 계산
        output = self.Kp * error + self.Ki * self.integral + self.Kd * derivative  # PID 출력 계산
        self.prev_error = error  # 이전 오차 값 업데이트
        return output  # PID 출력 반환
    


# =============================================================================================================================================    
# ======================                                    비행 및 미션 에 필요한 함수 정의                             ============================
# =============================================================================================================================================  



# *****************************************************************    
# *************** ros 서비스 관련 함수 *******************************
# *****************************************************************    
from pnuav.srv import detectorStop, detectorStart, AvoidObstacles, StopAvoidObstacles, codeShutdown, arucoStart
# # ros service
def call_detector_start_service():
    rospy.wait_for_service('detector_start')
    try:
        start_service = rospy.ServiceProxy('detector_start', detectorStart)
        resp = start_service()
        return resp.success
    except rospy.ServiceException as e:
        rospy.logerr(f"Service call failed: {e}")
        return False

def call_detector_stop_service():
    rospy.wait_for_service('detector_stop')
    try:
        stop_service = rospy.ServiceProxy('detector_stop', detectorStop)
        resp = stop_service()
        return resp.success
    except rospy.ServiceException as e:
        rospy.logerr(f"Service call failed: {e}")
        return False
    
def call_avoid_start_service():
    rospy.wait_for_service('obstacle_avoidance_client')
    try:
        start_service = rospy.ServiceProxy('obstacle_avoidance_client', AvoidObstacles)
        resp = start_service()
        return resp.success
    except rospy.ServiceException as e:
        rospy.logerr(f"Service call failed: {e}")
        return False

def call_avoid_stop_service():
    rospy.wait_for_service('stop_obstacle_avoidance_client')
    try:
        stop_service = rospy.ServiceProxy('stop_obstacle_avoidance_client', StopAvoidObstacles)
        resp = stop_service()
        return resp.success
    except rospy.ServiceException as e:
        rospy.logerr(f"Service call failed: {e}")
        return False
    
def emergency_shutdown(req):
    rospy.loginfo("비상 종료")
    os._exit(0)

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

# 좌표 변환 함수 (LLA -> ENU)
def lla_to_enu(lat, lon, alt, lat0, lon0, alt0):
    x, y, z = lla_to_ecef(lat, lon, alt)  # lla를 ECEF로 변환
    xEast, yNorth, zUp = ecef_to_enu(x, y, z, lat0, lon0, alt0)  # ECEF를 ENU로 변환
    return xEast, yNorth, zUp  # LLA 좌표 반환



# *****************************************************************    
# *************** 비행 전 경로점에 대한 함수 ***************************
# *****************************************************************  

# CSV 파일에서 경로점 읽기 함수
def read_waypoints_from_csv(file_path, ref_lat, ref_lon, ref_alt):
    df = pd.read_csv(file_path)  # CSV 파일 읽기
    waypoints = []  # 경로점 리스트 초기화
    for index, row in df.iterrows():
        lat, lon, alt = row['lat'], row['lon'], row['alt']  # LLA 좌표를 직접 사용
        wp = Waypoint()  # 경로점 객체 생성
        wp.frame = 3  # GLOBAL 프레임 설정
        wp.command = 16  # NAV_WAYPOINT 명령 설정
        wp.is_current = (index == 0)  # 첫 번째 경로점이면 현재 경로점으로 설정
        wp.autocontinue = True  # 자동 계속 설정
        wp.param1 = 0  # 대기 시간(초)
        wp.param2 = 4  # 수락 반경(미터)
        wp.param3 = 0  # 경로점을 통과
        wp.param4 = 0  # Yaw 각도
        wp.x_lat = lat  # 위도 설정
        wp.y_long = lon  # 경도 설정
        wp.z_alt = alt  # 고도 설정
        waypoints.append(wp)  # 경로점 리스트에 추가
    return waypoints  # 경로점 리스트 반환

# 경로점 설정 함수
def set_waypoints(waypoints):
    rospy.wait_for_service('/mavros/mission/push')  # 경로점 푸시 서비스 대기
    while True:
        try:
            waypoint_push_service = rospy.ServiceProxy('/mavros/mission/push', WaypointPush)  # 경로점 푸시 서비스 프록시 생성
            req = WaypointPushRequest()  # 경로점 푸시 요청 객체 생성
            req.start_index = 0  # 시작 인덱스 설정
            req.waypoints = waypoints  # 경로점 리스트 설정
            res = waypoint_push_service(req)  # 경로점 푸시 서비스 호출
            if res.success:
                rospy.loginfo("Waypoints successfully uploaded")  # 경로점 업로드 성공 로그
                return True  # 성공 시 True 반환
            else:
                rospy.logerr("Failed to upload waypoints, retrying...")  # 실패 시 에러 로그
        except rospy.ServiceException as e:
            rospy.logerr("Service call failed: %s, retrying..." % e)  # 서비스 호출 실패 시 에러 로그
        rospy.sleep(1)  # 1초 대기

# 경로점 콜백 함수
def waypoints_cb(msg):
    global waypoints_list
    rospy.loginfo("Waypoints received")
    waypoints_list = msg.waypoints  # 경로점 리스트 업데이트

# 경로점 도달 콜백 함수
def waypoint_reached_cb(msg):
    global waypoint_flag, mission_flag
    rospy.loginfo(f"Waypoint reached: {msg.wp_seq}")
    waypoint_flag = msg.wp_seq

# 추가 경로점들을 생성하기 위해 연장된 두 선분에 접하는 원을 이용한 함수
def WP_gen_one_turn(wp_s, wp_m, wp_e, R): # wp_s: 선회 시작지점, wp_m: 선회 중간지점, wp_e: 선회 종료지점 
    wp1 = np.array([0, 0, 0]) # 계산용 임시 wp 생성
    wp2 = np.array([0, 0, 0])
    wp3 = np.array([0, 0, 0])
    
    wp1[0], wp1[1], wp1[2] = lla_to_enu(wp_s[0], wp_s[1], wp_s[2], wp_m[0], wp_m[1], wp_m[2]) # lla to enu 좌표변환
    wp3[0], wp3[1], wp3[2] = lla_to_enu(wp_e[0], wp_e[1], wp_e[2], wp_m[0], wp_m[1], wp_m[2])
    wp1[2] = 0 # 2차원 연산이므로 z 좌표 무시
    wp3[2] = 0
    
    v21 = wp1 - wp2 # WP2-WP1 벡터
    v23 = wp3 - wp2
    d21 = np.linalg.norm(v21) # 벡터 크기
    d23 = np.linalg.norm(v23)
    
    theta = np.arccos(np.dot(v21, v23)/(d21*d23)) # 실제 wp 사이 각도, radian, 0 ~ pi 범위
    theta2 = np.pi - theta # wp2와 2개의 보조 선회원 중심의 각도
    
    uv12 = -1*v21/d21 # WP1-WP2 단위벡터
    uv32 = -1*v23/d23
    uv_loit = (uv12 + uv32)/np.linalg.norm((uv12 + uv32)) # WP 각도 이등분선 단위벡터

    uv12p = np.array([uv12[1], -1*uv12[0], uv12[2]]) # 단위벡터의 법선벡터
    uv32p = np.array([uv32[1], -1*uv32[0], uv32[2]])

    if np.cross(uv12, uv32)[2] > 0: # 주 선회방향 CCW
        if np.cross(uv12, uv12p)[2] > 0: # 법선벡터 방향 수정
            uv12p = -1*uv12p
        if np.cross(uv32, uv32p)[2] < 0:
            uv32p = -1*uv32p
    elif np.cross(uv12, uv32)[2] < 0: # 주 선회방향 CW
        if np.cross(uv12, uv12p)[2] < 0: # 법선벡터 방향 수정
            uv12p = -1*uv12p
        if np.cross(uv32, uv32p)[2] > 0:
            uv32p = -1*uv32p
    
    wp_sl = wp2 + R*uv12p
    wp_el = wp2 + R*uv32p

    d_ml = np.sqrt(4*(R**2)-(R**2)*(np.sin(0.5*theta2))**2) - R*np.cos(0.5*theta2)
    wp_ml = wp2 + d_ml*uv_loit
    
    WP_sp = 0.5*(wp_sl + wp_ml) # 선회 시작 WP
    WP_mp = wp2 + ((d_ml + R)*uv_loit) # 선회 중간 WP
    WP_ep = 0.5*(wp_el + wp_ml) # 선회 종료 WP
    
    v_loitSp = (WP_sp - wp_ml)/R # 선회중심으로부터 단위벡터
    v_loitMp = (WP_mp - wp_ml)/R
    v_loitEp = (WP_ep - wp_ml)/R
    
    v_loit1 = (v_loitSp + v_loitMp)/np.linalg.norm((v_loitSp + v_loitMp)) # 선회 경로 상 중간지점 WP 단위벡터
    v_loit2 = (v_loitEp + v_loitMp)/np.linalg.norm((v_loitEp + v_loitMp))
    
    nwp1 = WP_sp
    nwp2 = wp_ml
    nwp3 = WP_ep
    
    nwp1[0], nwp1[1], nwp1[2] = enu_to_lla(nwp1[0], nwp1[1], nwp1[2], wp_m[0], wp_m[1], wp_m[2])
    nwp2[0], nwp2[1], nwp2[2] = enu_to_lla(nwp2[0], nwp2[1], nwp2[2], wp_m[0], wp_m[1], wp_m[2])
    nwp3[0], nwp3[1], nwp3[2] = enu_to_lla(nwp3[0], nwp3[1], nwp3[2], wp_m[0], wp_m[1], wp_m[2])

    return nwp1, nwp2, nwp3 # NWP: 추가 WP

def WP_gen_two_turn(wp_s, wp_m, wp_e, R):
    wp1 = np.array([0, 0, 0]) # 계산용 임시 wp 생성
    wp2 = np.array([0, 0, 0])
    wp3 = np.array([0, 0, 0])
    
    wp1[0], wp1[1], wp1[2] = lla_to_enu(wp_s[0], wp_s[1], wp_s[2], wp_m[0], wp_m[1], wp_m[2]) # lla to enu 좌표변환
    wp3[0], wp3[1], wp3[2] = lla_to_enu(wp_e[0], wp_e[1], wp_e[2], wp_m[0], wp_m[1], wp_m[2])
    wp1[2] = 0 # 2차원 연산이므로 z 좌표 무시
    wp3[2] = 0
    
    v21 = wp1 - wp2 # WP2-WP1 벡터
    v23 = wp3 - wp2
    d21 = np.linalg.norm(v21) # 벡터 크기
    d23 = np.linalg.norm(v23)
    
    theta = np.arccos(np.dot(v21, v23)/(d21*d23)) # 실제 wp 사이 각도, radian, 0 ~ pi 범위
    theta2 = np.pi - theta # wp2와 2개의 보조 선회원 중심의 각도
    
    uv12 = -1*v21/d21 # WP1-WP2 단위벡터
    uv32 = -1*v23/d23
    uv_loit = (uv12 + uv32)/np.linalg.norm((uv12 + uv32)) # WP 각도 이등분선 단위벡터
    
    uv12p = np.array([uv12[1], -1*uv12[0], uv12[2]]) # 단위벡터의 법선벡터
    uv32p = np.array([uv32[1], -1*uv32[0], uv32[2]])
    
    if np.cross(uv12, uv32)[2] > 0: # 주 선회방향 CCW
        if np.cross(uv12, uv12p)[2] > 0: # 법선벡터 방향 수정
            uv12p = -1*uv12p
        if np.cross(uv32, uv32p)[2] < 0:
            uv32p = -1*uv32p
    elif np.cross(uv12, uv32)[2] < 0: # 주 선회방향 CW
        if np.cross(uv12, uv12p)[2] < 0: # 법선벡터 방향 수정
            uv12p = -1*uv12p
        if np.cross(uv32, uv32p)[2] > 0:
            uv32p = -1*uv32p
    
    wp_sl = wp2 + R*uv12p
    wp_el = wp2 + R*uv32p
    
    d_ml = np.sqrt(4*(R**2)-(R**2)*(np.sin(0.5*theta2))**2) - R*np.cos(0.5*theta2)
    wp_ml = wp2 + d_ml*uv_loit
    
    WP_sp = 0.5*(wp_sl + wp_ml) # 선회 시작 WP
    WP_mp = wp2 + ((d_ml + R)*uv_loit) # 선회 중간 WP
    WP_ep = 0.5*(wp_el + wp_ml) # 선회 종료 WP
    
    v_loitSp = (WP_sp - wp_ml)/R # 선회중심으로부터 단위벡터
    v_loitMp = (WP_mp - wp_ml)/R
    v_loitEp = (WP_ep - wp_ml)/R
    
    v_loit1 = (v_loitSp + v_loitMp)/np.linalg.norm((v_loitSp + v_loitMp)) # 선회 경로 상 중간지점 WP 단위벡터
    v_loit2 = (v_loitEp + v_loitMp)/np.linalg.norm((v_loitEp + v_loitMp))
    
    nwp1 = WP_sp
    nwp2 = wp_ml
    nwp3 = WP_ep
    
    nwp1[0], nwp1[1], nwp1[2] = enu_to_lla(nwp1[0], nwp1[1], nwp1[2], wp_m[0], wp_m[1], wp_m[2])
    nwp2[0], nwp2[1], nwp2[2] = enu_to_lla(nwp2[0], nwp2[1], nwp2[2], wp_m[0], wp_m[1], wp_m[2])
    nwp3[0], nwp3[1], nwp3[2] = enu_to_lla(nwp3[0], nwp3[1], nwp3[2], wp_m[0], wp_m[1], wp_m[2])
    
    nwp5 = nwp3
    nwp4 = nwp2
    nwp3 = nwp2
 
    return nwp1, nwp2, nwp3, nwp4, nwp5 # NWP: 추가 WP

def add_turning_waypoints(waypoints, index, ref_alt, radius, altitudes):
    if index == 7: # waypoint3에서 waypoint4가기 전
        WP1 = np.array([waypoints[index-1].x_lat, waypoints[index-1].y_long, waypoints[index-1].z_alt])
        WP2 = np.array([waypoints[index].x_lat, waypoints[index].y_long, waypoints[index].z_alt])
        WP3 = np.array([waypoints[index+1].x_lat, waypoints[index+1].y_long, waypoints[index+1].z_alt])
        
        # WP_gen_two_turn 함수를 사용하여 추가 경로점 생성
        NWP1, NWP2, NWP3, NWP4, NWP5 = WP_gen_two_turn(WP1, WP2, WP3, radius)
        
        ex_waypoints = [
        Waypoint(frame=3, command=16, is_current=False, autocontinue=True, param1=0, param2=6, param3=0, param4=0, x_lat=NWP1[0], y_long=NWP1[1], z_alt=altitudes[0]),
        Waypoint(frame=3, command=18, is_current=False, autocontinue=True, param1=1, param2=1, param3=90, param4=1, x_lat=NWP2[0], y_long=NWP2[1], z_alt=altitudes[1]),
        Waypoint(frame=3, command=18, is_current=False, autocontinue=True, param1=1, param2=1, param3=90, param4=1, x_lat=NWP3[0], y_long=NWP3[1], z_alt=altitudes[2]),
        Waypoint(frame=3, command=18, is_current=False, autocontinue=True, param1=0, param2=1, param3=90, param4=1, x_lat=NWP4[0], y_long=NWP4[1], z_alt=altitudes[3]),
        Waypoint(frame=3, command=16, is_current=False, autocontinue=True, param1=0, param2=6, param3=0, param4=0, x_lat=NWP5[0], y_long=NWP5[1], z_alt=altitudes[4])
        ]
    elif index == 16: # waypoint6에서 waypoint7가기 전
        WP1 = np.array([waypoints[index-1].x_lat, waypoints[index-1].y_long, waypoints[index-1].z_alt])  # 기존의 waypoint5
        WP2 = np.array([waypoints[index+1].x_lat, waypoints[index+1].y_long, waypoints[index+1].z_alt])  # 기존의 waypoint6
        WP3 = np.array([waypoints[index+2].x_lat, waypoints[index+2].y_long, waypoints[index+2].z_alt])  # 기존의 waypoint7 ###################################### 수정사항 ######
        
        # WP_gen_two_turn 함수를 사용하여 추가 경로점 생성
        NWP1, NWP2, _,NWP3, NWP4 = WP_gen_two_turn(WP1, WP2, WP3, radius)
        
        ex_waypoints = [
        Waypoint(frame=3, command=16, is_current=False, autocontinue=True, param1=0, param2=6, param3=0, param4=0, x_lat=NWP1[0], y_long=NWP1[1], z_alt=altitudes[0]),
        Waypoint(frame=3, command=18, is_current=False, autocontinue=True, param1=1, param2=1, param3=-155, param4=1, x_lat=NWP2[0], y_long=NWP2[1], z_alt=altitudes[1]),
        Waypoint(frame=3, command=18, is_current=False, autocontinue=True, param1=0, param2=1, param3=-155, param4=1, x_lat=NWP3[0], y_long=NWP3[1], z_alt=altitudes[2]),
        Waypoint(frame=3, command=16, is_current=False, autocontinue=True, param1=0, param2=6, param3=0, param4=0, x_lat=NWP4[0], y_long=NWP4[1], z_alt=altitudes[3])
        ]
    else: # waypoint2에서 waypoint3가기 전
        WP1 = np.array([waypoints[index-1].x_lat, waypoints[index-1].y_long, waypoints[index-1].z_alt])
        WP2 = np.array([waypoints[index].x_lat, waypoints[index].y_long, waypoints[index].z_alt])
        WP3 = np.array([waypoints[index+1].x_lat, waypoints[index+1].y_long, waypoints[index+1].z_alt])

        NWP1, NWP2, NWP3 = WP_gen_one_turn(WP1, WP2, WP3, radius)

        ex_waypoints = [
            Waypoint(frame=3, command=16, is_current=False, autocontinue=True, param1=0, param2=6, param3=0, param4=0, x_lat=NWP1[0], y_long=NWP1[1], z_alt=altitudes[0]),
            Waypoint(frame=3, command=18, is_current=False, autocontinue=True, param1=0, param2=1, param3=155, param4=1, x_lat=NWP2[0], y_long=NWP2[1], z_alt=altitudes[1]),
            Waypoint(frame=3, command=16, is_current=False, autocontinue=True, param1=0, param2=6, param3=0, param4=0, x_lat=NWP3[0], y_long=NWP3[1], z_alt=altitudes[2])
        ]

    # 기존의 waypoints 리스트에 추가된 경로점을 삽입
    waypoints = waypoints[:index+1] + ex_waypoints + waypoints[index+1:]
    return waypoints

# 원하는 waypoint의 허용오차 조정 함수
def set_waypoint_tolerance(waypoints, index, tolerance):
    if index < len(waypoints):
        waypoints[index].param2 = tolerance
    else:
        rospy.logwarn(f"Waypoint index {index} out of range")


# *****************************************************************    
# *************** 비행에 필요한 조작에 대한 함수 ************************
# ***************************************************************** 

# 상태 콜백 함수
def state_cb(msg):
    global current_state
    current_state = msg  # 현재 상태 업데이트

# 로컬 위치 콜백 함수
def local_pose_cb(msg):
    global current_pose
    current_pose = msg  # 현재 위치 업데이트

# 글로벌 위치(GPS) 콜백 함수
def global_pose_cb(msg):
    global current_gps
    current_gps = msg  # 현재 GPS 위치 업데이트

# 헤딩 콜백 함수
def heading_cb(msg):
    global current_heading
    current_heading = msg.data  # 현재 헤딩 값 업데이트

# 속도 콜백 함수
def speed_cb(msg):
    global current_speed
    linear_velocity = msg.twist.linear
    current_speed = np.sqrt(linear_velocity.x**2 + linear_velocity.y**2 + linear_velocity.z**2)

# 드론 암 함수
def arm():
    rospy.wait_for_service('/mavros/cmd/arming')  # 암 서비스 대기
    while True:
        try:
            arm_service = rospy.ServiceProxy('/mavros/cmd/arming', CommandBool)  # 암 서비스 프록시 생성
            res = arm_service(True)  # 드론 암 시도
            if res.success:
                rospy.loginfo("Vehicle armed")  # 암 성공 로그
                return True  # 성공 시 True 반환
            else:
                rospy.logerr("Arming failed, retrying...")  # 암 실패 시 에러 로그
        except rospy.ServiceException as e:
            rospy.logerr("Service call failed: %s, retrying..." % e)  # 서비스 호출 실패 시 에러 로그
        rospy.sleep(1)  # 1초 대기

# 드론 디스암 함수
def disarm():
    rospy.wait_for_service('/mavros/cmd/arming')  # 디스암 서비스 대기
    while True:
        try:
            arm_service = rospy.ServiceProxy('/mavros/cmd/arming', CommandBool)  # 디스암 서비스 프록시 생성
            res = arm_service(False)  # 드론 디스암 시도
            if res.success:
                rospy.loginfo("Vehicle disarmed")  # 디스암 성공 로그
                return True  # 성공 시 True 반환
            else:
                rospy.logerr("Disarming failed, retrying...")  # 디스암 실패 시 에러 로그
        except rospy.ServiceException as e:
            rospy.logerr("Service call failed: %s, retrying..." % e)  # 서비스 호출 실패 시 에러 로그
        rospy.sleep(1)  # 1초 대기

# 모드 설정 함수
def set_mode(mode):
    rospy.wait_for_service('/mavros/set_mode')
    try:
        set_mode_service = rospy.ServiceProxy('/mavros/set_mode', SetMode)
        response = set_mode_service(0, mode)
        if response.mode_sent:
            rospy.loginfo(f"Mode {mode} set successfully")
        else:
            rospy.logerr(f"Failed to set mode {mode}")
    except rospy.ServiceException as e:
        rospy.logerr(f"Service call failed: {e}")

# 이륙 함수
def takeoff(altitude):
    rospy.wait_for_service('/mavros/cmd/takeoff')  # 이륙 서비스 대기
    try:
        takeoff_service = rospy.ServiceProxy('/mavros/cmd/takeoff', CommandTOL)  # 이륙 서비스 프록시 생성
        takeoff_service(altitude=altitude)  # 이륙 시도
    except rospy.ServiceException as e:
        rospy.logerr("Takeoff failed: %s" % e)  # 서비스 호출 실패 시 에러 로그

def set_fixed_wing_speed(target_speed):
    master.mav.command_long_send(
        master.target_system,
        master.target_component,
        mavutil.mavlink.MAV_CMD_DO_CHANGE_SPEED,
        0,  # confirmation
        0,  # speed type (1=groundspeed)
        target_speed,  # target speed in m/s
        -1,  # throttle (0-100, -1 for no change)
        0, 0, 0, 0  # param5-7 (unused)
    )
    rospy.loginfo(f"Setting fixed-wing speed to {target_speed} m/s")


# VTOL 전환 명령 전송 함수
def send_vtol_transition(target_system, target_component, transition_type):
    master.mav.command_long_send(
        target_system,
        target_component,
        mavutil.mavlink.MAV_CMD_DO_VTOL_TRANSITION,
        0,
        transition_type,
        0, 0, 0, 0, 0, 0, 0
    )
    rospy.sleep(1)  # 충분한 시간을 줌

# RC 채널 명령 전송 함수
def send_rc_channels(yaw_value):
    master.mav.rc_channels_override_send(
        master.target_system,
        master.target_component,
        0,     # Channel 1 value, 0 means no change
        0,     # Channel 2 value, 0 means no change
        0,  # Channel 3 value (1500 in this case)
        yaw_value,  # Channel 4 value (yaw)
        0,     # Channel 5 value, 0 means no change
        0,     # Channel 6 value, 0 means no change
        0,     # Channel 7 value, 0 means no change
        0      # Channel 8 value, 0 means no change
    )

# 헤딩 계산 함수
def calculate_heading(lat1, lon1, lat2, lon2):
    delta_lon = lon2 - lon1
    x = cos(radians(lat2)) * sin(radians(delta_lon))
    y = cos(radians(lat1)) * sin(radians(lat2)) - sin(radians(lat1)) * cos(radians(lat2)) * cos(radians(delta_lon))
    initial_heading = atan2(x, y)
    initial_heading = degrees(initial_heading)
    if initial_heading < 0:
        initial_heading += 360
    return initial_heading


# rc 4번에서 yawing을 위해서 줘야할 값 계산
def map_heading_to_rc(current_heading, target_heading):
    """
    Maps the heading (in degrees) to RC channel values.
    Assuming 1000 to 2000 range for yaw control with 1500 being centered.
    """
    center_value = 1500
    max_value = 2000
    min_value = 1000

    # Normalize headings to -180 to 180
    error = target_heading - current_heading
    if error > 180:
        error -= 360
    elif error < -180:
        error += 360

    # Use a proportional control to map the heading error to RC values
    Kp = 4.25  # Proportional gain, can be tuned
    yaw_value = center_value + Kp * error

    # Ensure the yaw_value is within the RC channel limits
    yaw_value = max(min(yaw_value, max_value), min_value)

    return int(yaw_value)


# 웨이포인트로 이동 명령 보내기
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


# 현재 위치 가져오기
def get_current_location():
    msg = master.recv_match(type='GLOBAL_POSITION_INT', blocking=True)
    current_lat = msg.lat / 1e7
    current_lon = msg.lon / 1e7
    current_alt = msg.relative_alt / 1000.0
    return current_lat, current_lon, current_alt

# 두 지점간의 거리 계산 함수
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

# 두 지점간의 거리 계산 함수 - 3D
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

def get_current_heading():
    global current_heading
    return current_heading


# *****************************************************************    
# ************************* 로그 기록 함수 ***************************
# *****************************************************************  

def log_flight_data(event, csv_writer):
    global current_gps, current_pose, current_state, waypoint_for_log, ref_alt, main_trg

    if current_gps and current_pose:
        # main_trg가 True이면 1로 기록, 그렇지 않으면 (즉, manual arming 동안에는) 0으로 기록
        if main_trg == True:
            mode_value = 1
        else:
            mode_value = 0
        
        # ROS 시간을 사용하여 UTC 시간 계산
        utc_time = rospy.Time.now().to_sec()
        utc_datetime = datetime.utcfromtimestamp(utc_time)
        utc_year = utc_datetime.year
        utc_month = utc_datetime.month
        utc_day = utc_datetime.day
        utc_hour = utc_datetime.hour
        utc_min = utc_datetime.minute
        utc_sec = utc_datetime.second
        utc_ms = int(utc_datetime.microsecond / 1000)

        latitude = round(current_gps.latitude, 6)  # 위도 소수점 여섯자리까지
        longitude = round(current_gps.longitude, 6)  # 경도 소수점 여섯자리까지
        altitude = round(current_gps.altitude - ref_alt, 1)  # 고도 소수점 첫째자리까지 (AGL 기준)

        csv_writer.writerow({
            'AUTO/MANUAL Flag': mode_value,
            'Latitude': latitude,
            'Longitude': longitude,
            'Altitude': altitude,
            'UTC Year': utc_year,
            'UTC Month': utc_month,
            'UTC Day': utc_day,
            'UTC Hour': utc_hour,
            'UTC Min': utc_min,
            'UTC Sec': utc_sec,
            'UTC ms': utc_ms,
            'WPT number': waypoint_for_log
        })

# 로그 기록을 위한 스레드 함수
def log_thread(csv_writer):
    rate = rospy.Rate(10)  # 10Hz로 실행
    while not log_thread_event.is_set() and not rospy.is_shutdown():
        log_flight_data(None, csv_writer)
        rate.sleep()

# =============================================================================================================================================    
# =============================                             실제 비행의 실행 함수                              ====================================
# ============================================================================================================================================= 


# *****************************************************************    
# *************** vertiport ~ waypoint6 까지 자동 비행  ***************
# ***************************************************************** 

# 미션 실행 함수
def execute_mission(writer):
    global mission_flag, waypoint_flag, master, current_gps, current_heading, current_speed, waypoint_for_log, vtol_mission_flag, vtol_waypoint_flag, start_alt, pid_heading, pid_altitude, heading_tolerance, altitude_tolerance, main_trg

    pid_heading = PID(Kp=0.12, Ki=0.01, Kd=0.08)  # 헤딩을 위한 PID 컨트롤러 생성
    pid_altitude = PID(Kp=0.5, Ki=0.02, Kd=0.1)  # 고도를 위한 PID 컨트롤러 생성
    heading_tolerance = HEADING_TOLERANCE  # 헤딩 허용 오차 설정 (도 단위)
    altitude_tolerance = 1  # 고도 허용 오차 설정 (미터 단위)

    if mission_flag == 0:  # vertiport에서 출발
        print("arming 대기중...")

        if current_state.armed is True:
            main_trg = True
            set_mode("GUIDED")  # 모드 설정
            rospy.sleep(2)  # 2초 대기
            print("start takeoff")
            takeoff(50)  # 50m 이륙 시도
            print("vertiport에서 waypoint1로 이동하기 위해서 회전익으로 이륙")
            while abs(current_gps.altitude - start_alt - 50) > 1:  # 약간의 오차를 허용하여 고도 확인
                print('waypoint1까지 남은 고도 : ', abs(current_gps.altitude - start_alt - 50))
                rospy.sleep(1)  # 1초 대기
            mission_flag = 1
        # print("vertiport에서 waypoint1로 이동하기 위해서 회전익으로 이동")
        # if arm():  # 드론 암 시도
        #     rospy.sleep(2)  # 2초 대기
        #     takeoff(50)  # 50m 이륙 시도
        # while abs(current_gps.altitude - start_alt - 50) > 1:  # 약간의 오차를 허용하여 고도 확인
        #     print('waypoint1까지 남은 고도 : ', abs(current_gps.altitude - start_alt - 50))
        #     rospy.sleep(1)  # 1초 대기
        # mission_flag = 1  # 미션 플래그를 1로 설정

    elif mission_flag == 1 and waypoint_flag == 0:  # waypoint1로 이동
        target_lat = waypoints[1].x_lat
        target_lon = waypoints[1].y_long
        target_alt = waypoints[1].z_alt

        distance_to_waypoint1 = calculate_linear_distance(current_gps.latitude, current_gps.longitude, target_lat, target_lon)

        if distance_to_waypoint1 > 2.0:  # 2m 이내에 도달할 때까지 이동
            rospy.loginfo(f"waypoint1까지 남은 거리: {distance_to_waypoint1}m")
            send_waypoint(target_lat, target_lon, target_alt)
            rospy.sleep(3)
        else:
            rospy.sleep(3)
            rospy.loginfo("Adjusting the heading")
            target_heading = calculate_heading(current_gps.latitude, current_gps.longitude, waypoints[2].x_lat, waypoints[2].y_long)

            # 타임아웃 초기화
            start_time = rospy.get_time()
            timeout = 20.0  # 20초 타임아웃 설정

            # 현재 heading과 target heading 간의 오차 계산
            while True:
                current_heading = get_current_heading()  # 현재 헤딩 값을 갱신
                error = abs(current_heading - target_heading)
                if error > 180:
                    error = 360 - error

                if error < heading_tolerance:
                    rospy.loginfo("이미 heading이 적절합니다.")
                    break  # 헤딩이 적절하면 루프 종료

                yaw_value = map_heading_to_rc(current_heading, target_heading)
                send_rc_channels(yaw_value)
                rospy.loginfo(f"heading 오차: {error}")
                rospy.sleep(0.1)  # 잠시 대기 후 다시 체크

                # 타임아웃 발생 시 루프를 종료
                if rospy.get_time() - start_time > timeout:
                    rospy.logwarn("헤딩 조정 타임아웃 발생")
                    break

            rospy.loginfo("heading 조정 완료")
            rospy.loginfo("waypoint1 도달, 10초 대기")
            rospy.sleep(10)  # 10초 대기
            mission_flag = 2  # 미션 플래그를 2로 설정
            rospy.loginfo("Setting mode to AUTO")
            set_mode("AUTO")
            rospy.loginfo("Mode set to AUTO, waiting for waypoint1 to be reached")
            set_fixed_wing_speed(17)

    elif mission_flag == 2 and waypoint_flag == 1:  # waypoint1에서 waypoint2로 비행
        print("waypoint1에서 waypoint2로 이동하기 위해 변환 속도로 설정하고, 고정익 모드로 전환합니다.")
        rospy.sleep(1)  # 1초 대기
        send_vtol_transition(master.target_system, master.target_component, mavutil.mavlink.MAV_VTOL_STATE_FW)
        mission_flag = 3  # 미션 플래그를 3으로 설정

    elif mission_flag == 3 and waypoint_flag == 2:  # waypoint2에서 ex1_NWP1으로 비행
        rospy.loginfo("Turn on camera")
        set_fixed_wing_speed(20)
        print("waypoint2에서 ex1_NWP1로 고정익 모드로 비행")
        mission_flag = 4  # 미션 플래그를 4로 설정
        set_mode("AUTO")

    elif mission_flag == 4 and waypoint_flag in [3, 4]:  # ex1_NWP1에서 ex1_NWP3으로 비행
        print(f"ex1_NWP{waypoint_flag - 2}에서 ex1_NWP{waypoint_flag - 1}로 고정익 모드로 비행")
        if waypoint_flag == 4:
            result = call_detector_start_service()
            if result:
                rospy.loginfo("Detector started successfully.")
            else:
                rospy.loginfo("Failed to start detector.")        
            mission_flag = 5  # 미션 플래그를 5로 설정


    elif mission_flag == 5 and waypoint_flag == 5:  # ex1_NWP5에서 waypoint2로 다시 복귀 비행
        set_fixed_wing_speed(15)
        print("ex1_NWP3에서 waypoint2로 복귀 고정익 모드로 비행")
        mission_flag = 6  # 미션 플래그를 6으로 설정

    elif mission_flag == 6 and waypoint_flag == 6:  # 복귀한 waypoint2에서 waypoint3으로 비행
        set_fixed_wing_speed(15)
        print("복귀한 waypoint2에서 waypoint3으로 고정익 모드로 비행")
        mission_flag = 7  # 미션 플래그를 7로 설정

    elif mission_flag == 7 and waypoint_flag == 7:  # waypoint3에서 ex2_NWP1로 비행
        rospy.loginfo("Turn off camera")
        result = call_detector_stop_service()
        if result:
            rospy.loginfo("Detector stopped successfully.")
        else:
            rospy.loginfo("Failed or already stopping detector.")
        set_fixed_wing_speed(20)
        print("waypoint3에서 ex2_NWP1로 고정익 모드로 비행")
        mission_flag = 8  # 미션 플래그를 8로 설정

    elif mission_flag == 8 and waypoint_flag in [8, 9, 10, 11]:  # ex2_NWP1에서 ex2_NWP5로 비행
        print(f"ex2_NWP{waypoint_flag - 7}에서 ex2_NWP{waypoint_flag - 6}로 고정익 모드로 비행")
        if waypoint_flag == 11:
            mission_flag = 9  # 미션 플래그를 9로 설정  

    elif mission_flag == 9 and waypoint_flag == 12:  # ex2_NWP5에서 low_point로 비행
        print("ex2_NWP5에서 low_point로 고정익 모드로 비행")
        mission_flag = 10  # 미션 플래그를 10으로 설정

    elif mission_flag == 10 and waypoint_flag == 13:  # low_point에서 waypoint4로 비행
        set_fixed_wing_speed(22)
        print("low_point에서 waypoint4로 고정익 모드로 이동")
        mission_flag = 11  # 미션 플래그를 11으로 설정

    elif mission_flag == 11 and waypoint_flag == 14:  # waypoint4에서 waypoint5로 비행
        print("waypoint4에서 waypoint5로 고정익 모드로 이동")
        mission_flag = 12  # 미션 플래그를 12로 설정

    elif mission_flag == 12 and waypoint_flag == 15:  # waypoint5에서 ex3_NWP1로 비행
        set_fixed_wing_speed(20)
        print("waypoint5에서 higher_point로 고정익 모드로 비행")
        mission_flag = 13  # 미션 플래그를 13으로 설정

    elif mission_flag == 13 and waypoint_flag == 16:
        print("higher_point에서 ex3_NWP1로 고정익 모드로 비행")
        mission_flag = 14
        print(mission_flag)
        print(waypoint_flag)

    elif mission_flag == 14 and waypoint_flag in [17, 18, 19]:
        print(mission_flag)
        print(waypoint_flag)
        print(f"ex3_NWP{waypoint_flag - 16}에서 ex3_NWP{waypoint_flag - 15}로 고정익 모드로 비행")
        if waypoint_flag == 19:
            mission_flag = 15

    elif mission_flag == 15 and waypoint_flag ==  20:
          print("ex3_NWP4에서 waypoint6으로 고정익 모드로 이동")
          set_fixed_wing_speed(18)
          mission_flag = 16

    elif mission_flag == 16 and waypoint_flag == 21:  # waypoint6에서 회전익 모드 전환 준비
        waypoint_for_log = 7
        set_fixed_wing_speed(14)
        rospy.sleep(1)
        set_fixed_wing_speed(12)
        rospy.sleep(2)        
        #send_rc_channels(1500,0)  # RC 명령을 전송하여 Channel 3 값을 1500으로 설정
        print("waypoint6에서 waypoint7로 비행하면서 고정익에서 회전익으로 전환")
        send_vtol_transition(master.target_system, master.target_component, mavutil.mavlink.MAV_VTOL_STATE_MC)
        rospy.sleep(4)
        set_mode("GUIDED")  # 고정익에서 회전익으로 전환
        mission_flag = 17  # 미션 플래그를 16으로 설정
        # waypoint_flag = 21  # 경로점 플래그를 23으로 설정
        vtol_mission_flag = 16
        vtol_waypoint_flag = 21
        return True  # mission_flag 17 상태에서 종료

    # waypoint_for_log 업데이트
    if mission_flag == 0 and waypoint_flag == 0:
        waypoint_for_log = 1  # vertiport

    elif mission_flag == 1 and waypoint_flag == 0:
        waypoint_for_log = 1  # vertiport에서 waypoint1으로 비행 중

    elif waypoint_flag == 1:  # waypoint1 도착
        waypoint_for_log = 2  # waypoint2로 향함

    elif waypoint_flag == 2:  # waypoint2 도착
        waypoint_for_log = 3  # waypoint3으로 향함

    elif waypoint_flag in [3, 4, 5, 6]:  # ex1_NWP1 ~ ex1_NWP3, 복귀한 waypoint2   # waypoint3으로 향함
        waypoint_for_log = 3  # 추가 경로점1 ~ 5   # waypoint3으로 향함

    elif waypoint_flag == 7:  # waypoint3에 도착
        waypoint_for_log = 4  # waypoint4로 향함

    elif waypoint_flag in [8, 9, 10, 11, 12, 13]:  # ex2_NWP1 ~ ex2_NWP5, low_point  # waypoint4로 향함
        waypoint_for_log = 4  # waypoint4로 향함

    elif waypoint_flag == 14: # waypoint4 도착
        waypoint_for_log = 5  # waypoint5로 향함

    elif waypoint_flag == 15: # waypoint5 도착
        waypoint_for_log = 6  # waypoint6으로 향함

    elif waypoint_flag in [16, 17, 18, 19, 20]:  # higher_point, ex3_NWP1 ~ ex3_NWP4
        waypoint_for_log = 6  # waypoint6으로 향함

    elif waypoint_flag == 21: # waypoint6 도착
        waypoint_for_log = 7  # waypoint7로 향함

    return False  # mission_flag 15 상태 전까지는 False 반환




# *****************************************************************    
# ********* waypoint6  ~ vertiport 회전익 Gduied모드 비행 ************
# ***************************************************************** 

def vtol_mode_mission(writer):
    global current_gps, current_speed, current_pose, current_state, vtol_mission_flag, vtol_waypoint_flag, waypoint_for_log, start_alt, heading_tolerance,control_signal,landing_flag, avoid_flag
    global a

    # WP.csv 파일에서 waypoint7과 waypoint8의 좌표를 읽어오기
    waypoint7 = waypoints[22]  # WP.csv 파일에서 7번째 경로점 = waypoints 리스트의 24번째
    waypoint8 = waypoints[23]  # WP.csv 파일에서 8번째 경로점 = waypoints 리스트의 25번째

    # PID 컨트롤러 생성
    pid_controller = PID(Kp=0.1, Ki=0.01, Kd=0.05)
    # 고도 조절을 위한 PID 컨트롤러 추가
    altitude_pid = PID(Kp=0.5, Ki=0.02, Kd=0.1)
    heading_tolerance = HEADING_TOLERANCE  # 허용 오차 설정 (도 단위)

    if vtol_mission_flag == 16 and vtol_waypoint_flag == 21:        
        waypoint_for_log = 7
        set_mode("GUIDED")
        rospy.loginfo("waypoint6에서 waypoint7로 회전익 모드로 이동")
        rospy.sleep(1)
        # 목표 경로점 설정
        target_lat = waypoint7.x_lat
        target_lon = waypoint7.y_long
        target_alt = waypoint7.z_alt
        # 경로점 설정을 반복 수행
        send_waypoint(target_lat, target_lon, target_alt)
        rospy.sleep(0.3)  # 0.3초 대기
        while not rospy.is_shutdown():
            # 거리 계산 및 플래그 업데이트
            distance = calculate_linear_distance(current_gps.latitude, current_gps.longitude, target_lat, target_lon)
            rospy.loginfo(f"Distance to waypoint7: {distance} meters")  # 거리 로그 출력
            if distance <= 0.5:
                vtol_waypoint_flag = 22  # waypoint7에 도달 시 플래그 업데이트
                vtol_mission_flag = 17  # 미션 플래그를 17로 설정
                break
            rospy.sleep(1)  # 1초 대기

    elif vtol_mission_flag == 17 and vtol_waypoint_flag == 22:
        # 목표 경로점 설정
        target_lat = waypoint8.x_lat
        target_lon = waypoint8.y_long
        target_alt = waypoint8.z_alt
        heading_tolerance = HEADING_TOLERANCE  # 허용 오차 설정 (도 단위)
        rospy.sleep(3)
        rospy.loginfo("Adjusting the heading")
        target_heading = calculate_heading(current_gps.latitude, current_gps.longitude, target_lat, target_lon)

        # 타임아웃 초기화
        start_time = rospy.get_time()
        timeout = 20.0  # 20초 타임아웃 설정
    
        # 현재 heading과 target heading 간의 오차 계산
        while True:
            current_heading = get_current_heading()  # 현재 헤딩 값을 갱신
            error = abs(current_heading - target_heading)
            if error > 180:
                error = 360 - error

            if error < heading_tolerance:
                rospy.loginfo("이미 heading이 적절합니다.")
                break  # 헤딩이 적절하면 루프 종료

            yaw_value = map_heading_to_rc(current_heading, target_heading)
            send_rc_channels(yaw_value)
            rospy.loginfo(f"heading 오차: {error}")
            rospy.sleep(0.1)  # 잠시 대기 후 다시 체크

            # 타임아웃 발생 시 루프를 종료
            if rospy.get_time() - start_time > timeout:
                rospy.logwarn("헤딩 조정 타임아웃 발생")
                break

        rospy.loginfo("heading 조정 완료")

        a = a + 1
        print(a)
        if a == 1:
            set_mode("GUIDED")
            #send_rc_channels(1500,0)
            rospy.sleep(2)
            rospy.loginfo("Turn on camera for avoiding obstacle")
            result = call_avoid_start_service()
            if result:
                rospy.loginfo("Avoiding started successfully.")
            else:
                rospy.loginfo("Failed to start avoiding.")
            rospy.sleep(1)

        # 목표 경로점 설정
        target_lat = waypoint8.x_lat
        target_lon = waypoint8.y_long
        target_alt = waypoint8.z_alt

        while not rospy.is_shutdown():
            # 3차원 거리 계산 및 플래그 업데이트
            distance_2d = calculate_linear_distance(current_gps.latitude, current_gps.longitude, target_lat, target_lon)
            fixed_alt = current_gps.altitude - start_alt
            distance_3d = calculate_3d_distance(current_gps.latitude, current_gps.longitude, fixed_alt, target_lat, target_lon, target_alt)

            rospy.loginfo(f"Distance to waypoint8: 2D={distance_2d} meters, 3D={distance_3d} meters")  # 거리 로그 출력

            # 고도 조절 로직 추가
            #altitude_error = target_alt - current_gps.altitude - start_alt
            #control_signal = altitude_pid.update(altitude_error, 0.1)  # 고도 조절 신호 계산
            #send_rc_channels(1500 + int(control_signal), 0)  # 고도 조절 신호를 기반으로 RC 명령 전송

            # 고도와 경로가 동시에 조정되도록
            if distance_3d <= 1:
                rospy.loginfo(f"Waypoint reached: distance_2d={distance_2d}, distance_3d={distance_3d}")
                vtol_waypoint_flag = 23  # waypoint8에 도달 시 플래그 업데이트
                vtol_mission_flag = 18  # 미션 플래그를 18로 설정
                break

            rospy.sleep(0.5)  # 0.5초 대기

    elif vtol_mission_flag == 18 and vtol_waypoint_flag == 23:
        # waypoint8로 확실하게 send_waypoint 다시 한번 확인
        #target_lat = waypoint8.x_lat
        #target_lon = waypoint8.y_long
        #target_alt = waypoint8.z_alt
        #fixed_alt = current_gps.altitude - start_alt
        #distance_3d = calculate_3d_distance(current_gps.latitude, current_gps.longitude, fixed_alt, target_lat, target_lon, target_alt)
        #if distance_3d > 2.0:
         #   send_waypoint(target_lat, target_lon, target_alt)
         #   while not rospy.is_shutdown():
          #      # 3차원 거리 계산 및 플래그 업데이트
           #     fixed_alt = current_gps.altitude - start_alt
           #     distance_3d = calculate_3d_distance(current_gps.latitude, current_gps.longitude, fixed_alt, target_lat, target_lon, target_alt)

           #     rospy.loginfo(f"Distance to waypoint8: 3D={distance_3d} meters")  # 거리 로그 출력

                # 고도 조절 로직 추가
                #altitude_error = target_alt - current_gps.altitude - start_alt
                #control_signal = altitude_pid.update(altitude_error, 0.1)  # 고도 조절 신호 계산
                #send_rc_channels(1500 + int(control_signal), 0)  # 고도 조절 신호를 기반으로 RC 명령 전송

                # 고도와 경로가 동시에 조정되도록
           #     if distance_3d <= 1:
           #         rospy.loginfo(f"distance_3d={distance_3d}, waypoint8에 도착해서 외부 교란에 의한 위치 조정 완료")
           #         rospy.sleep(0.5)
           #         break
        rospy.loginfo("waypoint8에서 vertiport로 자동 수직 착륙(ARUCO)")
        # set_mode("QLAND")
        rospy.sleep(3)
        landing_flag = landing_flag + 1
        if landing_flag == 1:
            # Image_converter()
            result = call_aruco_start_service()
            if result:
                rospy.loginfo("Aruco started successfully.")
            else:
                rospy.loginfo("Failed to start Aruco.")
        # 드론이 착륙할 때까지 대기
        while abs(current_gps.altitude - start_alt) > 1:  # 약간의 오차를 허용하여 고도 확인
            print('vertiport까지 남은 거리 : ', current_gps.altitude - start_alt)
            rospy.sleep(1)  # 1초 대기
            # 착륙 완료 후 플래그 업데이트
        rospy.sleep(3)    
        vtol_waypoint_flag = 0  # vertiport에 도달 시 플래그 업데이트
        vtol_mission_flag = 19  # 미션 플래그를 19로 설정
    elif vtol_mission_flag == 19 and vtol_waypoint_flag == 0:
        rospy.loginfo("vertiport에 도착하여 착륙")
        
        if current_state.armed:
            disarm()  # 드론 디스암 시도
        vtol_mission_flag = 20  # 미션 플래그를 19로 설정
        
    # waypoint_for_log 업데이트
    if vtol_mission_flag == 16 and vtol_waypoint_flag == 21:
        waypoint_for_log = 7
    elif vtol_mission_flag == 17 and vtol_waypoint_flag == 22:
        waypoint_for_log = 8
    elif vtol_mission_flag == 18 and vtol_waypoint_flag == 23:
        waypoint_for_log = 9
    elif vtol_mission_flag == 19 and vtol_waypoint_flag == 0:
        waypoint_for_log = 9


# =============================================================================================================================================    
# =============================                             main 함수                                       ====================================
# ============================================================================================================================================= 

def main():
    global waypoint_flag, mission_flag, current_state, current_pose, current_gps, current_heading, master, current_speed, velocity_pub, waypoints, vtol_mission_flag, vtol_waypoint_flag, start_alt, ref_alt, waypoint_clear_service, waypoint_push_service, set_mode_service, arm_service
    global main_trg

    main_trg = False  # 초기값 False
    
    rospy.init_node('guided_node', anonymous=True)
    mavros.set_namespace()  # MAVROS 네임스페이스 설정
    rate = rospy.Rate(10)  # 루프 주기 설정 (10Hz)

    # 서비스 및 토픽 초기화
    rospy.Subscriber('/mavros/mission/waypoints', WaypointList, waypoints_cb)
    rospy.Subscriber('/mavros/mission/reached', WaypointReached, waypoint_reached_cb)
    rospy.Subscriber('/mavros/state', State, state_cb)
    rospy.Subscriber('/mavros/local_position/pose', PoseStamped, local_pose_cb)
    rospy.Subscriber('/mavros/global_position/global', NavSatFix, global_pose_cb)
    rospy.Subscriber('/mavros/global_position/compass_hdg', Float64, heading_cb)
    rospy.Subscriber('/mavros/local_position/velocity_body', TwistStamped, speed_cb)
    rospy.Service('emergency_code_shutdown', codeShutdown, emergency_shutdown)  # 추가할 것들, 비상 종료 코드
    
    waypoint_clear_service = rospy.ServiceProxy('/mavros/mission/clear', WaypointClear)
    waypoint_push_service = rospy.ServiceProxy('/mavros/mission/push', WaypointPush)
    set_mode_service = rospy.ServiceProxy('/mavros/set_mode', SetMode)
    arm_service = rospy.ServiceProxy('/mavros/cmd/arming', CommandBool)

    velocity_pub = rospy.Publisher("/mavros/setpoint_velocity/cmd_vel", TwistStamped, queue_size=10)  # 속도 퍼블리셔 설정

    rospy.sleep(2)  # 2초 대기

    try:
        master = mavutil.mavlink_connection('udpin:0.0.0.0:14550')  # MAVLink 연결 설정
        master.wait_heartbeat()
    except Exception as e:
        rospy.logerr(f"MAVLink connection failed: {e}")
        return

    while current_gps is None:  # GPS 신호를 받을 때까지 대기
        rospy.loginfo("Waiting for GPS signal...")  # GPS 대기 로그
        rospy.sleep(1)  # 1초 대기

    ref_lat = current_gps.latitude  # 기준 위도 설정
    ref_lon = current_gps.longitude  # 기준 경도 설정
    ref_alt = current_gps.altitude  # 기준 고도 설정
    start_alt = current_gps.altitude

    file_path = '/home/hanjeahyun/catkin_ws/src/pnuav/waypoint/LLA_WP(TAEAN).csv'  # 경로점 CSV 파일 경로 설정
    waypoints = read_waypoints_from_csv(file_path, ref_lat, ref_lon, ref_alt)  # CSV 파일에서 경로점 읽기

    # 각 미션에 따른 경로점 추가

    # 미션 1: Waypoint 2에서 3으로 시계방향 회전
    waypoints = add_turning_waypoints(waypoints, 2, ref_alt, 170, [50, 50, 50])
    # Waypoint 2로 복귀 경로점 추가
    waypoints.insert(6, waypoints[2])  # 6번째 위치에 Waypoint 2 복귀 경로점 추가

    # 미션 2: Waypoint 3에서 4로 시계방향 회전
    waypoints = add_turning_waypoints(waypoints, 7, ref_alt, 110, [45, 35, 25, 20, 15])
    
    # Waypoint 3보다 고도가 40m 낮은 지점 경로점 추가
    low_point = Waypoint(
        frame=3, command=16, is_current=False, autocontinue=True,
        param1=0, param2=6, param3=0, param4=0,
        x_lat=waypoints[7].x_lat, y_long=waypoints[7].y_long, z_alt=15
    )  # 고도를 30m 낮춘 경로점
    waypoints.insert(13, low_point)  # 13번째 위치에 고도가 낮은 경로점 추가

    # Waypoint6보다 고도가 10m 높은 지점 경로점 추가
    higher_point = Waypoint(
        frame=3, command=16, is_current=False, autocontinue=True,
        param1=0, param2=6, param3=0, param4=0,
        x_lat=waypoints[16].x_lat, y_long=waypoints[16].y_long, z_alt=15
    )  # 고도를 10m 높인 경로점
    waypoints.insert(16, higher_point)  # 16번째 위치에 고도가 높은 경로점 추가

    # 미션 3: Waypoint 5에서 6으로 반시계방향 회전
    waypoints = add_turning_waypoints(waypoints, 16, ref_alt, 170, [18, 22, 26, 30])

    set_waypoints(waypoints)  # 경로점 설정

    # 원하는 경로점들의 허용 오차 수정
    for i in range(3, 5):  
        set_waypoint_tolerance(waypoints, i, ACCEPTANCE_RADIUS)
    for i in range(8, 12):  
        set_waypoint_tolerance(waypoints, i, ACCEPTANCE_RADIUS)
    for i in range(16, 20):  
        set_waypoint_tolerance(waypoints, i, ACCEPTANCE_RADIUS)


    try:
        # 비행 데이터 로그 파일 작성
        with open('/home/hanjeahyun/catkin_ws/src/pnuav/log/flightdata.csv', 'w', newline='') as csvfile:
            fieldnames = ['AUTO/MANUAL Flag', 'Latitude', 'Longitude', 'Altitude', 'UTC Year', 'UTC Month', 'UTC Day', 'UTC Hour', 'UTC Min', 'UTC Sec', 'UTC ms', 'WPT number']
            csv_writer = csv.DictWriter(csvfile, fieldnames=fieldnames)  # CSV 작성기 생성
            csv_writer.writeheader()  # 헤더 작성

            # 로그 기록 스레드 시작
            logging_thread = threading.Thread(target=log_thread, args=(csv_writer,))
            logging_thread.start()

            rospy.loginfo("Starting mission execution")

            while True:
                mission_ended = execute_mission(csv_writer)  # 미션 실행
                if mission_ended:  # 미션 종료 조건 확인
                    break
                rate.sleep()  # 루프 주기 대기

            # VTOL 모드 미션 실행
            while True:
                rospy.loginfo(f"Current mission_flag: {vtol_mission_flag}, waypoint_flag: {vtol_waypoint_flag}")
                vtol_mode_mission(csv_writer)
                if vtol_mission_flag == 20 and vtol_waypoint_flag == 0:
                    break
                rate.sleep()  # 루프 주기 대기

            rospy.loginfo("Mission completed, shutting down")

    finally:
        # 로그 스레드 종료
        log_thread_event.set()
        logging_thread.join()  # 로그 스레드가 종료될 때까지 대기
        
        if csvfile:
            csvfile.close()  # CSV 파일 닫기

        # quit()  # 프로그램 종료
        sys.exit(0)

if __name__ == "__main__":
    main()  # 메인 함수 호출
