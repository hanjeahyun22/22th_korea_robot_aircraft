#!/usr/bin/env python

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
import csv
import threading
import sys
import os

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

# *****************************************************************    
# *************** !! USB 디렉토리 확인!! *****************************
# *****************************************************************  

# USB 연결 시 마다 수정 필요
USB = '/dev/ttyUSB0'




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
from my_service_pkg.srv import AvoidObstacles, StopAvoidObstacles
# # ros service
    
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
    center_value = 1515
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


# =============================================================================================================================================    
# =============================                             실제 비행의 실행 함수                              ====================================
# ============================================================================================================================================= 

# 미션 실행 함수
def execute_mission():
    global mission_flag, master, current_gps, current_heading, current_speed, waypoint_for_log, start_alt, pid_heading, pid_altitude, heading_tolerance, altitude_tolerance,a

    pid_heading = PID(Kp=0.12, Ki=0.01, Kd=0.08)  # 헤딩을 위한 PID 컨트롤러 생성
    pid_altitude = PID(Kp=0.5, Ki=0.02, Kd=0.1)  # 고도를 위한 PID 컨트롤러 생성
    heading_tolerance = 3  # 헤딩 허용 오차 설정 (도 단위)
    altitude_tolerance = 1  # 고도 허용 오차 설정 (미터 단위)

    vertiport = waypoints[0]
    waypoint1 = waypoints[1]
    waypoint2 = waypoints[2]
    waypoint3 = waypoints[3]
    waypoint4 = waypoints[4]

    if mission_flag == 0:  # vertiport에서 출발
        print("arming 대기중...")
        if current_state.armed is True:
            set_mode("GUIDED")  # 모드 설정
            rospy.sleep(2)  # 2초 대기
            print("start takeoff")
            takeoff(10)  # 10m 이륙 시도
            print("vertiport에서 waypoint1로 이동하기 위해서 회전익으로 이륙")
            while abs(current_gps.altitude - start_alt - 10) > 1:  # 약간의 오차를 허용하여 고도 확인
                print('waypoint1까지 남은 고도 : ', abs(current_gps.altitude - start_alt - 10))
                rospy.sleep(1)  # 1초 대기
        rospy.sleep(5)
        mission_flag = 1  # 미션 플래그를 1로 설정

    elif mission_flag == 1:  # waypoint1로 이동
        rospy.loginfo("waypoint1로 이동")
        target_lat = waypoint1.x_lat
        target_lon = waypoint1.y_long
        target_alt = waypoint1.z_alt
        fixed_alt = current_gps.altitude - start_alt

        if calculate_3d_distance(current_gps.latitude, current_gps.longitude, fixed_alt, target_lat, target_lon, target_alt) > 0.5:
            send_waypoint(target_lat, target_lon, target_alt)       
            while calculate_3d_distance(current_gps.latitude, current_gps.longitude, fixed_alt, target_lat, target_lon, target_alt) > 0.5:  # 0.5m 이내에 도달할 때까지 이동
                rospy.loginfo(f"waypoint1까지 남은 거리: {calculate_3d_distance(current_gps.latitude, current_gps.longitude, fixed_alt,  target_lat, target_lon, target_alt)}m")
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
            rospy.sleep(5)  # 5초 대기
            mission_flag = 2  # 미션 플래그를 2로 설정

    elif mission_flag == 2:
        rospy.loginfo("waypoint1에서 waypoint2로 이동") 
        target_lat = waypoint2.x_lat
        target_lon = waypoint2.y_long
        target_alt = waypoint2.z_alt
        fixed_alt = current_gps.altitude - start_alt
        send_waypoint(target_lat, target_lon, target_alt)    
        
        while calculate_3d_distance(current_gps.latitude, current_gps.longitude, fixed_alt, target_lat, target_lon, target_alt) > 0.5:  # 0.5m 이내에 도달할 때까지 이동
            rospy.loginfo(f"waypoint2까지 남은 거리: {calculate_linear_distance(current_gps.latitude, current_gps.longitude, target_lat, target_lon)}m")
            rospy.sleep(3)
        
        rospy.sleep(5)
        mission_flag = 3  # 미션 플래그를 3으로 설정

    elif mission_flag == 3:
        rospy.loginfo("waypoint2에서 waypoint3으로 하강 비행")   
        target_lat = waypoint3.x_lat
        target_lon = waypoint3.y_long
        target_alt = waypoint3.z_alt
        fixed_alt = current_gps.altitude - start_alt
        
        # send_waypoint(target_lat, target_lon, target_alt)
        
        while abs(current_gps.altitude - start_alt - 5) > 0.5:  # 약간의 오차를 허용하여 고도 확인
            print('waypoint3까지 남은 고도 : ', abs(current_gps.altitude - start_alt - 5))
            send_waypoint(target_lat, target_lon, target_alt)
            rospy.sleep(1)  # 1초 대기
            
        rospy.sleep(5)
        rospy.loginfo("Adjusting the heading")
        current_heading = get_current_heading()  # 현재 헤딩을 한 번만 계산
        target_heading = calculate_heading(current_gps.latitude, current_gps.longitude, target_lat, target_lon)
        error = abs(current_heading - target_heading)
        if error > 180:
            error = 360 - error

        if error < heading_tolerance:
            rospy.loginfo("이미 heading이 적절함.")
        else:
            start_time = rospy.get_time()
            timeout = 20  # 5초 타임아웃 설정

            while error > heading_tolerance:
                yaw_value = map_heading_to_rc(current_heading, target_heading)
                send_rc_channels(yaw_value)
                rospy.loginfo(f"heading 오차: {error}")
                rospy.sleep(0.1)  # 잠시 대기 후 다시 체크

                # 헤딩 값과 오차를 반복적으로 업데이트
                current_heading = get_current_heading()  # 여기서 한 번 더 갱신
                error = abs(current_heading - target_heading)
                if error > 180:
                    error = 360 - error

                if rospy.get_time() - start_time > timeout:
                    rospy.logwarn("헤딩 조정 타임아웃 발생")
                    break

        rospy.loginfo("heading 조정 완료")
        rospy.sleep(5)
        mission_flag = 4  # 미션 플래그를 4로 설정

    elif mission_flag == 4:
        a = a + 1
        print(a)
        if a == 1:
            set_mode("GUIDED")
            rospy.sleep(2)
            rospy.loginfo("Turn on camera for avoiding obstacle")
            result = call_avoid_start_service()
            if result:
                rospy.loginfo("Avoiding started successfully.")
            else:
                rospy.loginfo("Failed to start avoiding.")
            rospy.sleep(1)
        # 목표 경로점 설정
        target_lat = waypoint4.x_lat
        target_lon = waypoint4.y_long
        target_alt = waypoint4.z_alt
        fixed_alt = current_gps.altitude - start_alt
        while not rospy.is_shutdown():
        # 거리 계산 및 플래그 업데이트
            distance = calculate_3d_distance(current_gps.latitude, current_gps.longitude, fixed_alt, target_lat, target_lon, target_alt)
            rospy.loginfo(f"Distance to waypoint4: {distance} meters")  # 거리 로그 출력
            if distance <= 0.5:
                rospy.loginfo("Turn off camera for avoiding obstacle")
                result = call_avoid_stop_service
                if result:
                    rospy.loginfo("Avoiding stoped successfully.")
                else:
                    rospy.loginfo("Failed to stop avoiding.")
                mission_flag = 5  # 미션 플래그를 5로 설정
                break

    elif mission_flag == 5:
        rospy.loginfo("waypoint4에 도착하여 착륙")
        set_mode("QLAND")
        while abs(current_gps.altitude - start_alt) > 1:  # 약간의 오차를 허용하여 고도 확인
            rospy.loginfo(f"현재 고도: {current_gps.altitude}, 목표 고도: {start_alt}, 오차: {abs(current_gps.altitude - start_alt)}")
            rospy.sleep(1)  # 1초 대기
        rospy.sleep(3)     
        if current_state.armed:
            disarm()  # 드론 디스암 시도     
        mission_flag = 6  # 미션 플래그를 6로 설정  
        return True  # mission_flag 6 상태에서 종료  
    return False  # mission_flag 6 상태 전까지는 False 반환


def main():
    global mission_flag, current_state, current_pose, current_gps, current_heading, master, current_speed, velocity_pub, waypoints, start_alt, ref_alt, waypoint_clear_service, waypoint_push_service, set_mode_service, arm_service
    global USB
    rospy.init_node('guided_node', anonymous=True)
    mavros.set_namespace()
    rate = rospy.Rate(10)

    rospy.Subscriber('/mavros/mission/waypoints', WaypointList, waypoints_cb)
    rospy.Subscriber('/mavros/mission/reached', WaypointReached, waypoint_reached_cb)
    rospy.Subscriber('/mavros/state', State, state_cb)
    rospy.Subscriber('/mavros/local_position/pose', PoseStamped, local_pose_cb)
    rospy.Subscriber('/mavros/global_position/global', NavSatFix, global_pose_cb)
    rospy.Subscriber('/mavros/global_position/compass_hdg', Float64, heading_cb)
    rospy.Subscriber('/mavros/local_position/velocity_body', TwistStamped, speed_cb)

    waypoint_clear_service = rospy.ServiceProxy('/mavros/mission/clear', WaypointClear)
    waypoint_push_service = rospy.ServiceProxy('/mavros/mission/push', WaypointPush)
    set_mode_service = rospy.ServiceProxy('/mavros/set_mode', SetMode)
    arm_service = rospy.ServiceProxy('/mavros/cmd/arming', CommandBool)

    velocity_pub = rospy.Publisher("/mavros/setpoint_velocity/cmd_vel", TwistStamped, queue_size=10)

    rospy.sleep(2)

    try:
        master = mavutil.mavlink_connection(USB, baud=57600)  # MAVLink 연결 설정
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

    waypoints = [
        Waypoint(frame=3, command=16, is_current=False, autocontinue=True, param1=0, param2=6, param3=0, param4=0, x_lat=35.321425, y_long=129.010365, z_alt=0),
        Waypoint(frame=3, command=16, is_current=False, autocontinue=True, param1=0, param2=6, param3=0, param4=0, x_lat=35.321425, y_long=129.010365, z_alt=10),
        Waypoint(frame=3, command=16, is_current=False, autocontinue=True, param1=0, param2=6, param3=0, param4=0, x_lat=35.321064, y_long=129.011013, z_alt=10),
        Waypoint(frame=3, command=16, is_current=False, autocontinue=True, param1=0, param2=6, param3=0, param4=0, x_lat=35.321064, y_long=129.011013, z_alt=5),
        Waypoint(frame=3, command=16, is_current=False, autocontinue=True, param1=0, param2=6, param3=0, param4=0, x_lat=35.321425, y_long=129.010365, z_alt=2)
    ]

    try:
        waypoint_clear_service()
        rospy.loginfo("Cleared existing waypoints")
    except rospy.ServiceException as e:
        rospy.logerr(f"Failed to clear waypoints: {e}")

    set_mode("GUIDED")
    rospy.sleep(2)

    if set_waypoints(waypoints):
        rospy.loginfo("Waypoints successfully set")
    else:
        rospy.logerr("Failed to set waypoints")
        return
    rospy.sleep(2)

    if not arm():
        rospy.logerr("Failed to arm the vehicle")
        return
    rospy.sleep(2)

    rospy.loginfo("Starting mission execution")
    while True:
        mission_ended = execute_mission()
        if mission_ended:
            break
        rate.sleep()

    rospy.loginfo("Mission completed, shutting down")

    sys.exit(0)

if __name__ == "__main__":
    main()
