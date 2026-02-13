#!/usr/bin/env python

import rospy
import math
import numpy as np
from pymavlink import mavutil

USB = '/dev/ttyUSB0'


# MAVLink 연결
master = mavutil.mavlink_connection(USB, baud=57600) ################### 연결 경로 확인 ###################
master.wait_heartbeat()

# NED, BODY 프레임 좌표 변환
def ned_to_body(vx, vy, vz, roll, pitch, yaw):
    cth = math.cos(pitch)
    sth = math.sin(pitch)
    cps = math.cos(yaw)
    sps = math.sin(yaw)
    cph = math.cos(roll)
    sph = math.sin(roll)
    
    C1 = np.array([[cps, sps, 0], [-sps, cps, 0], [0, 0, 1]])
    C2 = np.array([[cth, 0, -sth], [0, 1, 0], [sth, 0, cth]])
    C3 = np.array([[1, 0, 0], [0, cph, sph], [0, -sph, cph]])
    
    V_NED = np.array([[vx], [vy], [vz]])
    
    V_body = C3 @ C2 @ C1 @ V_NED
    v_body_x = V_body[0]
    v_body_y = V_body[1]
    v_body_z = V_body[2]
    return v_body_x, v_body_y, v_body_z

# 메인 루프
while True:
    msg = master.recv_match(type='LOCAL_POSITION_NED', blocking=True)
    msg2 = master.recv_match(type='ATTITUDE', blocking=True)
    msg3 = master.recv_match(type='RC_CHANNELS', blocking=True)
    msg4 = master.recv_match(type='GLOBAL_POSITION_INT', blocking=True)

    v_body_x, v_body_y, v_body_z = ned_to_body(msg.vx, msg.vy, msg.vz, msg2.roll, msg2.pitch, msg2.yaw)
    v_body_yaw = msg2.yawspeed*(180/3.14)
    hdg = msg4.hdg
    
    RC_roll = msg3.chan1_raw
    RC_pitch = msg3.chan2_raw
    RC_throttle = msg3.chan3_raw
    RC_yaw = msg3.chan4_raw
    
    print(f"\r|  VX: {int(v_body_x[0]*100):.2f} cm/s  |  VY: {int(v_body_y[0]*100):.2f} cm/s  |  VZ: {int(v_body_z[0]*100):.2f} cm/s"
          f"  |  Yaw Speed: {v_body_yaw:.2f} deg/s  |  Heading: {int(hdg/100)} deg"
          f"  |  RC - Roll: {RC_roll}  |  Pitch: {RC_pitch}  |  Throttle: {RC_throttle}  |  Yaw: {RC_yaw}  |", end="  ")
