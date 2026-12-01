import cv2
import numpy as np
import json
import serial
import time
import math
import os
import glob
from threading import Thread
import queue

# =========================================================
# TUNING SETTINGS
# =========================================================
USB_PORT = "/dev/cu.usbmodem11401"   # Run `ls /dev/cu.usb*` in terminal to check
BAUD_RATE = 115200
CAMERA_INDEX = 0

# 1. Neutral & Leveling Trim
PHYSICAL_NEUTRAL = 70.0             # Must match NEUTRAL_ANGLE in Arduino
SERVO_TRIM = [8.0, 0.0, 0.0]        # Nudge by +/- 1.0 to 4.0 deg if one corner is higher when flat
MIN_SERVO_ANGLE = 55                # Must match MIN_SAFE_ANGLE in Arduino
MAX_SERVO_ANGLE = 85                # Must match MAX_SAFE_ANGLE in Arduino

# 2. Locked-In Circle PID & Feedforward Gains (Adjustable live via sliders x100)
DEFAULT_KP = 1.10                   # Your 110 setting that eliminated corner-cutting
DEFAULT_KI = 0.04                   # Light integral lift for the top half of the ring
DEFAULT_KD = 0.70                   # Your 70 setting
DEFAULT_KV = 0.35                   # Your 35 feedforward setting
CENTRIPETAL_TILT_DEG = 0.08         # Physically accurate inward tilt for v=1.7 cm/s, r=3.5 cm
CENTER_HOLD_GAINS = (0.6, 0.1, 0.6) # Proven gains used when parked at center ('0' mode)
MAX_TILT_DEG = 4.5
MAX_TILT_SLEW_DEG_S = 28.0          # Caps rapid tilt whips (kills oscillation without adding circle lag)

DEADBAND_CM = 0.4                   # Ignore tiny position errors within 0.4 cm of center
MIN_ANGLE_CHANGE = 0.20             # Ignore < 0.2 deg servo micro-jitter from webcam pixel noise

# Circular Trajectory Settings (Press 't' to start, '0' to return to center)
CIRCLE_RADIUS_CM = 3.5              # Radius of the set circle (cm)
TRAJ_SPEED_CM_S = 1.7               # Tangential speed along the circle (cm/s)
TRAJ_RAMP_SEC = 2.0                 # Seconds to smoothly blend from current ball pos onto the circle

# 3. Axis Direction Signs (Flip to -1.0 or 1.0 if an axis tilts the wrong way)
SIGN_Y_AXIS = -1.0                  # Controls front/back tilt (from camera Y)
SIGN_X_AXIS = -1.0                  # Controls left/right tilt (from camera X)

# 4. Ball Color & Size Detection (HSV)
BALL_HSV_LOWER = np.array([5, 150, 120])
BALL_HSV_UPPER = np.array([25, 255, 255])
MIN_BALL_RADIUS = 15                # Pixels (increase if background specks trigger false circles)
# =========================================================


# ---------------------------------------------------------
# Kinematics Module
# ---------------------------------------------------------
class Plate3DoFKinematics:
    def __init__(self, l_base=0.080, l_crank=0.030, l_rod=0.120, r_plat=0.070, nominal_height=0.115):
        self.l1 = self.l2 = self.l3 = l_base
        self.l11 = self.l21 = self.l31 = l_crank
        self.l12 = self.l22 = self.l32 = l_rod
        self.r_plat = r_plat
        self.z0 = nominal_height

        self.p1_local = np.array([0.0, self.r_plat, 0.0])
        self.p2_local = np.array([math.cos(math.radians(30)) * self.r_plat, -math.sin(math.radians(30)) * self.r_plat, 0.0])
        self.p3_local = np.array([-math.cos(math.radians(30)) * self.r_plat, -math.sin(math.radians(30)) * self.r_plat, 0.0])

    def get_vertex_positions(self, tilt_x_rad, tilt_y_rad, heave_m=0.0):
        cx, sx = math.cos(tilt_x_rad), math.sin(tilt_x_rad)
        cy, sy = math.cos(tilt_y_rad), math.sin(tilt_y_rad)

        Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
        Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
        R = Rx @ Ry

        origin = np.array([0.0, 0.0, self.z0 + heave_m])
        x1 = origin + R @ self.p1_local
        x2 = origin + R @ self.p2_local
        x3 = origin + R @ self.p3_local
        return x1, x2, x3

    def calculate_ik_actuator_1(self, x1):
        y1, z1 = x1[1], x1[2]
        AA_tmp = self.l12**2 - (self.l1 - y1)**2 - self.l11**2 - z1**2
        bb_tmp = 2.0 * (self.l1 - y1) * self.l11
        cc_tmp = 2.0 * z1 * self.l11
        denom_AA = math.sqrt(bb_tmp**2 + cc_tmp**2)

        CC = math.acos(np.clip(AA_tmp / denom_AA, -1.0, 1.0))
        bb1 = math.acos(np.clip(bb_tmp / denom_AA, -1.0, 1.0))
        theta_11 = CC - bb1

        sin_arg = np.clip((z1 - self.l11 * math.sin(theta_11)) / self.l12, -1.0, 1.0)
        theta_12 = math.asin(sin_arg)
        return math.degrees(theta_11), math.degrees(theta_12)

    def calculate_ik_actuator_2(self, x2):
        y_tmp = math.sqrt(x2[0]**2 + x2[1]**2)
        z_tmp = x2[2]

        AA_tmp = -(self.l22**2 - (self.l2 - y_tmp)**2 - self.l21**2 - z_tmp**2)
        bb_tmp = 2.0 * (self.l2 - y_tmp) * self.l21
        cc_tmp = 2.0 * z_tmp * self.l21
        denom_AA = math.sqrt(bb_tmp**2 + cc_tmp**2)

        CC = math.asin(np.clip(AA_tmp / denom_AA, -1.0, 1.0))
        bb1 = math.asin(np.clip(bb_tmp / denom_AA, -1.0, 1.0))
        theta_21 = CC + bb1

        sin_arg = np.clip((z_tmp - self.l21 * math.sin(theta_21)) / self.l22, -1.0, 1.0)
        theta_22 = math.asin(sin_arg)
        return math.degrees(theta_21), math.degrees(theta_22)

    def calculate_ik_actuator_3(self, x3):
        y_tmp = math.sqrt(x3[0]**2 + x3[1]**2)
        z_tmp = x3[2]

        AA_tmp = self.l32**2 - (self.l3 - y_tmp)**2 - self.l31**2 - z_tmp**2
        bb_tmp = 2.0 * (self.l3 - y_tmp) * self.l31
        cc_tmp = 2.0 * z_tmp * self.l31
        denom_AA = math.sqrt(bb_tmp**2 + cc_tmp**2)

        CC = math.acos(np.clip(AA_tmp / denom_AA, -1.0, 1.0))
        bb2 = math.asin(np.clip(cc_tmp / denom_AA, -1.0, 1.0))
        theta_31 = CC - bb2

        sin_arg = np.clip((z_tmp - self.l31 * math.sin(theta_31)) / self.l32, -1.0, 1.0)
        theta_32 = math.asin(sin_arg)
        return math.degrees(theta_31), math.degrees(theta_32)

    def solve(self, tilt_x_rad, tilt_y_rad):
        x1, x2, x3 = self.get_vertex_positions(tilt_x_rad, tilt_y_rad)
        th11, _ = self.calculate_ik_actuator_1(x1)
        th21, _ = self.calculate_ik_actuator_2(x2)
        th31, _ = self.calculate_ik_actuator_3(x3)

        NEUTRAL_IK = 3.5
        cmd_1 = PHYSICAL_NEUTRAL + SERVO_TRIM[0] + (th11 - NEUTRAL_IK)
        cmd_2 = PHYSICAL_NEUTRAL + SERVO_TRIM[1] + (th21 - NEUTRAL_IK)
        cmd_3 = PHYSICAL_NEUTRAL + SERVO_TRIM[2] + (th31 - NEUTRAL_IK)
        return [cmd_1, cmd_2, cmd_3]


# ---------------------------------------------------------
# Ball Detection Helper (OpenCV)
# ---------------------------------------------------------
def detect_ball_xy(frame):
    vis_frame = frame.copy()
    h, w = frame.shape[:2]
    mid_x, mid_y = int(w / 2), int(h / 2)

    # Permanent red center dot & crosshair
    cv2.circle(vis_frame, (mid_x, mid_y), 5, (0, 0, 255), -1)
    cv2.drawMarker(vis_frame, (mid_x, mid_y), (0, 0, 255), cv2.MARKER_CROSS, 20, 1)

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, BALL_HSV_LOWER, BALL_HSV_UPPER)
    mask = cv2.erode(mask, None, iterations=2)
    mask = cv2.dilate(mask, None, iterations=2)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        c = max(contours, key=cv2.contourArea)
        ((_, _), radius) = cv2.minEnclosingCircle(c)
        M = cv2.moments(c)

        if radius > MIN_BALL_RADIUS and M["m00"] > 0:
            cx = M["m10"] / M["m00"]
            cy = M["m01"] / M["m00"]

            cv2.circle(vis_frame, (int(cx), int(cy)), int(radius), (0, 255, 0), 2)
            cv2.putText(vis_frame, f"BALL DETECTED (r={int(radius)})", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            norm_x = (cx - mid_x) / (w / 2.0)
            norm_y = (cy - mid_y) / (h / 2.0)
            return True, norm_x, norm_y, vis_frame

    cv2.putText(vis_frame, "NO BALL (HOLDING LEVEL)", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    return False, 0.0, 0.0, vis_frame


# ---------------------------------------------------------
# Main Controller with Circle Trajectory
# ---------------------------------------------------------
class CoursePlateController:
    def __init__(self, config_file="config.json"):
        self.config = {
            "servo": {"port": USB_PORT, "baud": BAUD_RATE},
            "camera": {"index": CAMERA_INDEX, "frame_width": 640, "frame_height": 480},
            "calibration": {"pixel_to_meter_ratio": 0.0004}
        }
        try:
            with open(config_file, 'r') as f:
                self.config.update(json.load(f))
        except FileNotFoundError:
            pass

        self.ik = Plate3DoFKinematics()

        self.Kp = DEFAULT_KP
        self.Ki = DEFAULT_KI
        self.Kd = DEFAULT_KD
        self.Kv = DEFAULT_KV

        self.smooth_pos_x = None
        self.smooth_pos_y = None
        self.last_sent_angles = None
        self.prev_tilt_x_deg = 0.0
        self.prev_tilt_y_deg = 0.0

        self.scale_factor_x = self.config['calibration']['pixel_to_meter_ratio'] * (self.config['camera']['frame_width'] / 2)
        self.scale_factor_y = self.config['calibration']['pixel_to_meter_ratio'] * (self.config['camera']['frame_height'] / 2)

        self.ser = None
        self.setpoint_x = 0.0
        self.setpoint_y = 0.0

        self.integral_x = 0.0
        self.integral_y = 0.0
        self.prev_pos_x = None
        self.prev_pos_y = None
        self.vel_filtered_x = 0.0
        self.vel_filtered_y = 0.0

        # Circle trajectory state (toggled with 't' / '0')
        self.circle_active = False
        self.traj_start_time = 0.0
        self.traj_start_pos = (0.0, 0.0)
        self.ball_present = False

        self.position_queue = queue.Queue(maxsize=1)
        self.running = False
        self.latest_vis_frame = None

    def connect_serial(self):
        port = self.config['servo']['port']
        if not os.path.exists(port):
            detected = sorted(glob.glob("/dev/cu.usbmodem*"))
            if detected:
                port = detected[0]

        try:
            self.ser = serial.Serial(port, self.config['servo']['baud'], timeout=0.05)
            time.sleep(2.0)
            print(f"[SERVO] Connected to Arduino Mega on {port}")
            return True
        except Exception as e:
            print(f"[SERVO] Serial error: {e}. Running in simulation mode.")
            return False

    def send_angles(self, theta_list, force=False):
        if self.ser and self.ser.is_open:
            clamped = [float(np.clip(th, MIN_SERVO_ANGLE, MAX_SERVO_ANGLE)) for th in theta_list]

            if not force and self.last_sent_angles is not None:
                max_diff = max(abs(a - b) for a, b in zip(clamped, self.last_sent_angles))
                if max_diff < MIN_ANGLE_CHANGE:
                    return

            self.last_sent_angles = clamped
            encoded = [int(np.clip(round((a - 45.0) * 5.0), 0, 250)) for a in clamped]
            packet = bytearray([0xFF] + encoded)
            try:
                self.ser.write(packet)
            except Exception:
                pass

    def start_circle_trajectory(self):
        self.circle_active = True
        self.traj_start_time = time.time()
        sx = self.smooth_pos_x if self.smooth_pos_x is not None else self.setpoint_x
        sy = self.smooth_pos_y if self.smooth_pos_y is not None else self.setpoint_y
        self.traj_start_pos = (sx, sy)
        self.integral_x = 0.0
        self.integral_y = 0.0
        print(f"[TRAJ] Circle trajectory started (r={CIRCLE_RADIUS_CM} cm, v={TRAJ_SPEED_CM_S} cm/s)")

    def stop_circle_trajectory(self):
        self.circle_active = False
        self.integral_x = 0.0
        self.integral_y = 0.0
        print("[TRAJ] Stopped circle - returned to center hold")

    def get_circle_target(self):
        if not self.circle_active:
            return self.setpoint_x, self.setpoint_y, 0.0, 0.0, 0.0

        radius_m = CIRCLE_RADIUS_CM * 0.01
        omega = TRAJ_SPEED_CM_S / CIRCLE_RADIUS_CM
        elapsed = time.time() - self.traj_start_time
        theta = omega * elapsed

        raw_x = self.setpoint_x + radius_m * math.cos(theta)
        raw_y = self.setpoint_y + radius_m * math.sin(theta)
        raw_vx_cms = -TRAJ_SPEED_CM_S * math.sin(theta)
        raw_vy_cms = TRAJ_SPEED_CM_S * math.cos(theta)

        blend = min(1.0, elapsed / TRAJ_RAMP_SEC)
        sx, sy = self.traj_start_pos
        target_x_m = (1.0 - blend) * sx + blend * raw_x
        target_y_m = (1.0 - blend) * sy + blend * raw_y
        return target_x_m, target_y_m, blend * raw_vx_cms, blend * raw_vy_cms, blend

    def update_pid_2d(self, pos_x, pos_y, dt=0.033):
        # Clamp dt to realistic camera frame bounds so USB timing jitter doesn't spike velocity
        dt_safe = float(np.clip(dt, 0.020, 0.055))

        if self.smooth_pos_x is None:
            self.smooth_pos_x, self.smooth_pos_y = pos_x, pos_y
        else:
            # Slightly cleaner position smoothing (0.72 / 0.28) to cut sub-pixel jitter before derivative
            self.smooth_pos_x = 0.72 * pos_x + 0.28 * self.smooth_pos_x
            self.smooth_pos_y = 0.72 * pos_y + 0.28 * self.smooth_pos_y

        target_x_m, target_y_m, target_vx_cms, target_vy_cms, blend = self.get_circle_target()

        err_x = (target_x_m - self.smooth_pos_x) * 100.0
        err_y = (target_y_m - self.smooth_pos_y) * 100.0

        if self.prev_pos_x is None or self.prev_pos_y is None:
            raw_vx, raw_vy = 0.0, 0.0
        else:
            raw_vx = ((self.smooth_pos_x - self.prev_pos_x) * 100.0) / dt_safe
            raw_vy = ((self.smooth_pos_y - self.prev_pos_y) * 100.0) / dt_safe

        self.prev_pos_x = self.smooth_pos_x
        self.prev_pos_y = self.smooth_pos_y

        if self.circle_active:
            kp, ki, kd = self.Kp, self.Ki, self.Kd
            self.vel_filtered_x = 0.35 * raw_vx + 0.65 * self.vel_filtered_x
            self.vel_filtered_y = 0.35 * raw_vy + 0.65 * self.vel_filtered_y

            vx_err = self.vel_filtered_x - target_vx_cms
            vy_err = self.vel_filtered_y - target_vy_cms

            dx = self.smooth_pos_x - self.setpoint_x
            dy = self.smooth_pos_y - self.setpoint_y
            r_m = math.hypot(dx, dy)
            if r_m > 0.005:
                rx, ry = dx / r_m, dy / r_m
                tx, ty = -ry, rx
                v_rad = vx_err * rx + vy_err * ry
                v_tan = vx_err * tx + vy_err * ty

                kd_rad = kd * 1.15
                kd_tan = kd * 0.90
                damped_vx = (kd_rad * v_rad) * rx + (kd_tan * v_tan) * tx
                damped_vy = (kd_rad * v_rad) * ry + (kd_tan * v_tan) * ty

                centrip_x = -CENTRIPETAL_TILT_DEG * blend * rx
                centrip_y = -CENTRIPETAL_TILT_DEG * blend * ry
            else:
                damped_vx = kd * vx_err
                damped_vy = kd * vy_err
                centrip_x, centrip_y = 0.0, 0.0

            ff_x_deg = self.Kv * target_vx_cms + centrip_x
            ff_y_deg = self.Kv * target_vy_cms + centrip_y
        else:
            kp, ki, kd = CENTER_HOLD_GAINS
            self.vel_filtered_x = 0.8 * raw_vx + 0.2 * self.vel_filtered_x
            self.vel_filtered_y = 0.8 * raw_vy + 0.2 * self.vel_filtered_y

            dist_cm = math.hypot(err_x, err_y)
            speed_cms = math.hypot(self.vel_filtered_x, self.vel_filtered_y)
            if dist_cm < DEADBAND_CM and speed_cms < 0.8:
                self.integral_x = 0.0
                self.integral_y = 0.0
                self.prev_tilt_x_deg = 0.0
                self.prev_tilt_y_deg = 0.0
                return 0.0, 0.0

            if dist_cm < DEADBAND_CM * 2.0:
                scale = max(0.0, (dist_cm - DEADBAND_CM) / DEADBAND_CM)
                err_x *= scale
                err_y *= scale
                if speed_cms < 0.8:
                    self.vel_filtered_x = 0.0
                    self.vel_filtered_y = 0.0

            damped_vx = kd * self.vel_filtered_x
            damped_vy = kd * self.vel_filtered_y
            ff_x_deg, ff_y_deg = 0.0, 0.0

        self.integral_x = np.clip(self.integral_x + err_x * dt_safe, -12.0, 12.0)
        self.integral_y = np.clip(self.integral_y + err_y * dt_safe, -12.0, 12.0)

        raw_tilt_x = float(np.clip(SIGN_Y_AXIS * (kp * err_y + ki * self.integral_y - damped_vy + ff_y_deg), -MAX_TILT_DEG, MAX_TILT_DEG))
        raw_tilt_y = float(np.clip(SIGN_X_AXIS * (kp * err_x + ki * self.integral_x - damped_vx + ff_x_deg), -MAX_TILT_DEG, MAX_TILT_DEG))

        # Slew-rate limit tilt changes in circle mode to filter out rapid oscillation
        if self.circle_active:
            max_step = MAX_TILT_SLEW_DEG_S * dt_safe
            tilt_x_deg = self.prev_tilt_x_deg + float(np.clip(raw_tilt_x - self.prev_tilt_x_deg, -max_step, max_step))
            tilt_y_deg = self.prev_tilt_y_deg + float(np.clip(raw_tilt_y - self.prev_tilt_y_deg, -max_step, max_step))
        else:
            tilt_x_deg = raw_tilt_x
            tilt_y_deg = raw_tilt_y

        self.prev_tilt_x_deg = tilt_x_deg
        self.prev_tilt_y_deg = tilt_y_deg
        return math.radians(tilt_x_deg), math.radians(tilt_y_deg)

    def camera_thread(self):
        cap = cv2.VideoCapture(self.config['camera']['index'], cv2.CAP_AVFOUNDATION)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config['camera']['frame_width'])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config['camera']['frame_height'])
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        while self.running:
            ret, frame = cap.read()
            if not ret:
                continue

            found, x_norm, y_norm, vis_frame = detect_ball_xy(frame)
            payload = (x_norm * self.scale_factor_x, y_norm * self.scale_factor_y) if found else (None, None)

            try:
                if self.position_queue.full():
                    self.position_queue.get_nowait()
                self.position_queue.put_nowait(payload)
            except Exception:
                pass

            self.latest_vis_frame = vis_frame

        cap.release()

    def control_thread(self):
        self.connect_serial()
        last_t = time.time()

        while self.running:
            try:
                pos_x, pos_y = self.position_queue.get(timeout=0.1)
                now = time.time()
                dt = max(now - last_t, 0.001)
                last_t = now

                if pos_x is None or pos_y is None:
                    self.ball_present = False
                    self.integral_x = 0.0
                    self.integral_y = 0.0
                    self.prev_pos_x = None
                    self.prev_pos_y = None
                    self.smooth_pos_x = None
                    self.smooth_pos_y = None
                    self.vel_filtered_x = 0.0
                    self.vel_filtered_y = 0.0
                    self.prev_tilt_x_deg = 0.0
                    self.prev_tilt_y_deg = 0.0

                    motor_angles = self.ik.solve(0.0, 0.0)
                    self.send_angles(motor_angles, force=True)
                else:
                    if not self.ball_present:
                        self.ball_present = True
                        if self.circle_active:
                            self.traj_start_time = now
                            self.traj_start_pos = (pos_x, pos_y)

                    tilt_x, tilt_y = self.update_pid_2d(pos_x, pos_y, dt)
                    motor_angles = self.ik.solve(tilt_x, tilt_y)
                    self.send_angles(motor_angles)

            except queue.Empty:
                continue
            except Exception as e:
                print(f"[CONTROL] Loop error: {e}")
                break

        if self.ser:
            self.send_angles(self.ik.solve(0.0, 0.0), force=True)
            self.ser.close()

    def setup_cv_gui(self):
        cv2.namedWindow("Stewart Platform Tracking")
        cv2.createTrackbar("Kp", "Stewart Platform Tracking", int(round(self.Kp * 100)), 250, lambda x: None)
        cv2.createTrackbar("Ki", "Stewart Platform Tracking", int(round(self.Ki * 100)), 100, lambda x: None)
        cv2.createTrackbar("Kd", "Stewart Platform Tracking", int(round(self.Kd * 100)), 200, lambda x: None)
        cv2.createTrackbar("FF", "Stewart Platform Tracking", int(round(self.Kv * 100)), 150, lambda x: None)
        cv2.createTrackbar("Target X", "Stewart Platform Tracking", 50, 100, lambda x: None)
        cv2.createTrackbar("Target Y", "Stewart Platform Tracking", 50, 100, lambda x: None)

    def poll_cv_gui(self):
        self.Kp = cv2.getTrackbarPos("Kp", "Stewart Platform Tracking") / 100.0
        self.Ki = cv2.getTrackbarPos("Ki", "Stewart Platform Tracking") / 100.0
        self.Kd = cv2.getTrackbarPos("Kd", "Stewart Platform Tracking") / 100.0
        self.Kv = cv2.getTrackbarPos("FF", "Stewart Platform Tracking") / 100.0

        raw_tx = cv2.getTrackbarPos("Target X", "Stewart Platform Tracking")
        raw_ty = cv2.getTrackbarPos("Target Y", "Stewart Platform Tracking")
        self.setpoint_x = (raw_tx - 50) / 1000.0
        self.setpoint_y = (raw_ty - 50) / 1000.0

    def run(self):
        print("[INFO] Starting Stewart Platform Controller ('t' for circle, '0' to center, 'q' to exit)...")
        self.running = True
        self.setup_cv_gui()

        cam_t = Thread(target=self.camera_thread, daemon=True)
        ctrl_t = Thread(target=self.control_thread, daemon=True)
        cam_t.start()
        ctrl_t.start()

        while self.running:
            self.poll_cv_gui()
            if self.latest_vis_frame is not None:
                frame_to_show = self.latest_vis_frame.copy()

                if self.circle_active:
                    hud_text = f"CIRCLE | Kp:{self.Kp:.2f} Ki:{self.Ki:.2f} Kd:{self.Kd:.2f} FF:{self.Kv:.2f}"
                    hud_color = (0, 255, 255)
                else:
                    hud_text = f"CENTER | Circle Gains -> Kp:{self.Kp:.2f} Ki:{self.Ki:.2f} Kd:{self.Kd:.2f} FF:{self.Kv:.2f}"
                    hud_color = (220, 220, 220)
                cv2.putText(frame_to_show, hud_text, (10, 58),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, hud_color, 2)

                if self.circle_active:
                    w = self.config['camera']['frame_width']
                    h = self.config['camera']['frame_height']
                    cx_px = int((self.setpoint_x / self.scale_factor_x) * (w / 2.0) + (w / 2.0))
                    cy_px = int((self.setpoint_y / self.scale_factor_y) * (h / 2.0) + (h / 2.0))
                    r_m = CIRCLE_RADIUS_CM * 0.01
                    rx_px = int((r_m / self.scale_factor_x) * (w / 2.0))
                    ry_px = int((r_m / self.scale_factor_y) * (h / 2.0))
                    cv2.ellipse(frame_to_show, (cx_px, cy_px), (rx_px, ry_px), 0, 0, 360, (255, 200, 0), 2)

                    tx_m, ty_m, _, _, _ = self.get_circle_target()
                    target_px_x = int((tx_m / self.scale_factor_x) * (w / 2.0) + (w / 2.0))
                    target_px_y = int((ty_m / self.scale_factor_y) * (h / 2.0) + (h / 2.0))
                    cv2.circle(frame_to_show, (target_px_x, target_px_y), 6, (0, 165, 255), -1)

                cv2.imshow("Stewart Platform Tracking", frame_to_show)

            key = cv2.waitKey(20) & 0xFF
            if key == ord('q'):
                break
            elif key in (ord('t'), ord('T')):
                self.start_circle_trajectory()
            elif key == ord('0'):
                self.stop_circle_trajectory()

        self.running = False
        cv2.destroyAllWindows()
        print("[INFO] Controller shut down.")


if __name__ == "__main__":
    controller = CoursePlateController()
    controller.run()