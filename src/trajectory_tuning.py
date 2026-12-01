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
# HARDWARE & TUNER SETTINGS (Matches your main controller)
# =========================================================
USB_PORT = "/dev/cu.usbmodem11401"
BAUD_RATE = 115200
CAMERA_INDEX = 0

PHYSICAL_NEUTRAL = 70.0
SERVO_TRIM = [8.0, 0.0, 0.0]
MIN_SERVO_ANGLE = 55
MAX_SERVO_ANGLE = 85

# Safe fallback gains used while settling at center between trials
SAFE_CENTER_GAINS = (0.6, 0.1, 0.6)

# Starting point & safe search bounds for [Kp, Ki, Kd]
INITIAL_CIRCLE_GAINS = [0.90, 0.00, 0.65]
INITIAL_STEP_SIZES   = [0.15, 0.03, 0.12]
GAIN_BOUNDS = [
    (0.50, 1.35),   # Kp bounds
    (0.00, 0.12),   # Ki bounds
    (0.30, 1.05),   # Kd bounds
]

MAX_TILT_DEG = 4.5
DEADBAND_CM = 0.4
MIN_ANGLE_CHANGE = 0

# Circle Trajectory Settings
CIRCLE_RADIUS_CM = 3.5
TRAJ_SPEED_CM_S = 1.7
TRAJ_RAMP_SEC = 2.0
KV_FEEDFORWARD = 0.22

# Auto-Tuner Timing & Safety Limits
SETTLE_DURATION_SEC = 1.5       # Time held steady at center before each trial
WARMUP_DURATION_SEC = 2.5       # Ramp-in onto circle before scoring starts
EVAL_DURATION_SEC   = 13.0      # Scoring window per candidate (~1 full 360-deg lap)
MAX_SAFE_RADIUS_CM  = 5.2       # Abort trial & penalize if ball approaches plate rim
OUTPUT_JSON_FILE    = "tuned_pid.json"

SIGN_Y_AXIS = -1.0
SIGN_X_AXIS = -1.0

BALL_HSV_LOWER = np.array([5, 150, 120])
BALL_HSV_UPPER = np.array([25, 255, 255])
MIN_BALL_RADIUS = 15
# =========================================================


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


def detect_ball_xy(frame):
    vis_frame = frame.copy()
    h, w = frame.shape[:2]
    mid_x, mid_y = int(w / 2), int(h / 2)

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
            norm_x = (cx - mid_x) / (w / 2.0)
            norm_y = (cy - mid_y) / (h / 2.0)
            return True, norm_x, norm_y, vis_frame

    return False, 0.0, 0.0, vis_frame


class AutomatedPIDTuner:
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
        self.Kp, self.Ki, self.Kd = SAFE_CENTER_GAINS

        self.smooth_pos_x = None
        self.smooth_pos_y = None
        self.last_sent_angles = None

        self.scale_factor_x = self.config['calibration']['pixel_to_meter_ratio'] * (self.config['camera']['frame_width'] / 2)
        self.scale_factor_y = self.config['calibration']['pixel_to_meter_ratio'] * (self.config['camera']['frame_height'] / 2)

        self.ser = None
        self.integral_x = 0.0
        self.integral_y = 0.0
        self.prev_pos_x = None
        self.prev_pos_y = None
        self.vel_filtered_x = 0.0
        self.vel_filtered_y = 0.0
        self.prev_tilt_deg = (0.0, 0.0)

        # Trajectory & Tuner State Machine: IDLE | WAIT_SETTLE | WARMUP | EVALUATING
        self.state = "IDLE"
        self.circle_active = False
        self.traj_start_time = 0.0
        self.traj_start_pos = (0.0, 0.0)
        self.phase_start_time = 0.0
        self.settle_timer = 0.0

        self.twiddle_gen = None
        self.trial_num = 0
        self.candidate_gains = tuple(INITIAL_CIRCLE_GAINS)
        self.best_gains = tuple(INITIAL_CIRCLE_GAINS)
        self.best_cost = float("inf")
        self.last_trial_cost = None
        self.last_ball_r_cm = 0.0

        # Accumulators for current evaluation lap
        self.eval_samples = 0
        self.sum_track_err_sq = 0.0
        self.sum_radial_err_sq = 0.0
        self.sum_chatter_sq = 0.0
        self.prev_ball_angle = None
        self.accumulated_angle = 0.0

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
                if max(abs(a - b) for a, b in zip(clamped, self.last_sent_angles)) < MIN_ANGLE_CHANGE:
                    return
            self.last_sent_angles = clamped
            encoded = [int(np.clip(round((a - 45.0) * 5.0), 0, 250)) for a in clamped]
            try:
                self.ser.write(bytearray([0xFF] + encoded))
            except Exception:
                pass

    def save_best_gains(self):
        data = {
            "Kp": round(self.best_gains[0], 4),
            "Ki": round(self.best_gains[1], 4),
            "Kd": round(self.best_gains[2], 4),
            "sliders_x10": {
                "Kp_x10": round(self.best_gains[0] * 10, 1),
                "Ki_x10": round(self.best_gains[1] * 10, 1),
                "Kd_x10": round(self.best_gains[2] * 10, 1),
            },
            "best_cost": round(self.best_cost, 4),
            "trial": self.trial_num,
        }
        with open(OUTPUT_JSON_FILE, "w") as f:
            json.dump(data, f, indent=2)
        print(f"[TUNER] >>> NEW BEST (Trial {self.trial_num}): Kp={data['Kp']}, Ki={data['Ki']}, Kd={data['Kd']} "
              f"(Sliders: {data['sliders_x10']['Kp_x10']}, {data['sliders_x10']['Ki_x10']}, {data['sliders_x10']['Kd_x10']}) | Cost={data['best_cost']}")

    def twiddle_generator(self):
        p = list(INITIAL_CIRCLE_GAINS)
        dp = list(INITIAL_STEP_SIZES)

        best_err = yield tuple(p)
        self.best_gains = tuple(p)
        self.best_cost = best_err
        self.save_best_gains()

        while sum(dp) > 0.03:
            for i in range(3):
                p_try = list(p)
                p_try[i] = float(np.clip(p[i] + dp[i], GAIN_BOUNDS[i][0], GAIN_BOUNDS[i][1]))
                if abs(p_try[i] - p[i]) > 1e-4:
                    err = yield tuple(p_try)
                    if err < best_err:
                        best_err = err
                        p = p_try
                        self.best_gains = tuple(p)
                        self.best_cost = best_err
                        self.save_best_gains()
                        dp[i] *= 1.15
                        continue

                p_try = list(p)
                p_try[i] = float(np.clip(p[i] - dp[i], GAIN_BOUNDS[i][0], GAIN_BOUNDS[i][1]))
                if abs(p_try[i] - p[i]) > 1e-4:
                    err = yield tuple(p_try)
                    if err < best_err:
                        best_err = err
                        p = p_try
                        self.best_gains = tuple(p)
                        self.best_cost = best_err
                        self.save_best_gains()
                        dp[i] *= 1.15
                        continue

                dp[i] *= 0.65

    def start_auto_tune(self):
        self.twiddle_gen = self.twiddle_generator()
        self.candidate_gains = next(self.twiddle_gen)
        self.trial_num = 1
        self.enter_settle_phase()
        print(f"\n[TUNER] Auto-tuning started! Initial candidate: Kp={self.candidate_gains[0]:.3f}, "
              f"Ki={self.candidate_gains[1]:.3f}, Kd={self.candidate_gains[2]:.3f}")

    def stop_auto_tune(self):
        self.state = "IDLE"
        self.circle_active = False
        self.Kp, self.Ki, self.Kd = SAFE_CENTER_GAINS
        self.integral_x = 0.0
        self.integral_y = 0.0
        print(f"\n[TUNER] Stopped. Best gains -> Kp={self.best_gains[0]:.3f}, Ki={self.best_gains[1]:.3f}, Kd={self.best_gains[2]:.3f}")

    def enter_settle_phase(self):
        self.state = "WAIT_SETTLE"
        self.circle_active = False
        self.Kp, self.Ki, self.Kd = SAFE_CENTER_GAINS
        self.integral_x = 0.0
        self.integral_y = 0.0
        self.settle_timer = 0.0

    def begin_trial_warmup(self):
        self.state = "WARMUP"
        self.circle_active = True
        self.Kp, self.Ki, self.Kd = self.candidate_gains
        now = time.time()
        self.traj_start_time = now
        self.phase_start_time = now
        sx = self.smooth_pos_x if self.smooth_pos_x is not None else 0.0
        sy = self.smooth_pos_y if self.smooth_pos_y is not None else 0.0
        self.traj_start_pos = (sx, sy)
        self.integral_x = 0.0
        self.integral_y = 0.0
        print(f"[TUNER] Trial {self.trial_num} testing Kp={self.Kp:.3f}, Ki={self.Ki:.3f}, Kd={self.Kd:.3f}...")

    def begin_trial_eval(self):
        self.state = "EVALUATING"
        self.phase_start_time = time.time()
        self.eval_samples = 0
        self.sum_track_err_sq = 0.0
        self.sum_radial_err_sq = 0.0
        self.sum_chatter_sq = 0.0
        self.prev_ball_angle = None
        self.accumulated_angle = 0.0

    def finish_trial(self, cost):
        self.last_trial_cost = cost
        print(f"[TUNER] Trial {self.trial_num} finished -> Cost = {cost:.3f}")
        try:
            self.candidate_gains = self.twiddle_gen.send(cost)
            self.trial_num += 1
            self.enter_settle_phase()
        except StopIteration:
            print("\n[TUNER] === CONVERGED! ===")
            self.stop_auto_tune()

    def get_circle_target(self):
        if not self.circle_active:
            return 0.0, 0.0, 0.0, 0.0

        # Continuous unobstructed circle motion so the target never stalls in a corner
        radius_m = CIRCLE_RADIUS_CM * 0.01
        omega = TRAJ_SPEED_CM_S / CIRCLE_RADIUS_CM
        elapsed = time.time() - self.traj_start_time
        theta = omega * elapsed

        raw_x = radius_m * math.cos(theta)
        raw_y = radius_m * math.sin(theta)
        raw_vx_cms = -TRAJ_SPEED_CM_S * math.sin(theta)
        raw_vy_cms = TRAJ_SPEED_CM_S * math.cos(theta)

        blend = min(1.0, elapsed / TRAJ_RAMP_SEC)
        sx, sy = self.traj_start_pos
        target_x_m = (1.0 - blend) * sx + blend * raw_x
        target_y_m = (1.0 - blend) * sy + blend * raw_y
        return target_x_m, target_y_m, blend * raw_vx_cms, blend * raw_vy_cms

    def update_pid_2d(self, pos_x, pos_y, dt=0.033):
        if self.smooth_pos_x is None:
            self.smooth_pos_x, self.smooth_pos_y = pos_x, pos_y
        else:
            self.smooth_pos_x = 0.85 * pos_x + 0.15 * self.smooth_pos_x
            self.smooth_pos_y = 0.85 * pos_y + 0.15 * self.smooth_pos_y

        target_x_m, target_y_m, target_vx_cms, target_vy_cms = self.get_circle_target()
        err_x = (target_x_m - self.smooth_pos_x) * 100.0
        err_y = (target_y_m - self.smooth_pos_y) * 100.0

        if self.prev_pos_x is None or self.prev_pos_y is None:
            raw_vx, raw_vy = 0.0, 0.0
        else:
            raw_vx = ((self.smooth_pos_x - self.prev_pos_x) * 100.0) / dt
            raw_vy = ((self.smooth_pos_y - self.prev_pos_y) * 100.0) / dt

        self.prev_pos_x = self.smooth_pos_x
        self.prev_pos_y = self.smooth_pos_y

        if self.circle_active:
            # Slightly smoother velocity filter during circle trials so higher Kd doesn't chatter
            self.vel_filtered_x = 0.6 * raw_vx + 0.4 * self.vel_filtered_x
            self.vel_filtered_y = 0.6 * raw_vy + 0.4 * self.vel_filtered_y
            damped_vx = self.Kd * (self.vel_filtered_x - 0.5 * target_vx_cms)
            damped_vy = self.Kd * (self.vel_filtered_y - 0.5 * target_vy_cms)
            ff_x_deg = KV_FEEDFORWARD * target_vx_cms
            ff_y_deg = KV_FEEDFORWARD * target_vy_cms
        else:
            self.vel_filtered_x = 0.8 * raw_vx + 0.2 * self.vel_filtered_x
            self.vel_filtered_y = 0.8 * raw_vy + 0.2 * self.vel_filtered_y

            dist_cm = math.hypot(err_x, err_y)
            speed_cms = math.hypot(self.vel_filtered_x, self.vel_filtered_y)
            if dist_cm < DEADBAND_CM and speed_cms < 0.8:
                self.integral_x = 0.0
                self.integral_y = 0.0
                self.prev_tilt_deg = (0.0, 0.0)
                return 0.0, 0.0

            if dist_cm < DEADBAND_CM * 2.0:
                scale = max(0.0, (dist_cm - DEADBAND_CM) / DEADBAND_CM)
                err_x *= scale
                err_y *= scale
                if speed_cms < 0.8:
                    self.vel_filtered_x = 0.0
                    self.vel_filtered_y = 0.0

            damped_vx = self.Kd * self.vel_filtered_x
            damped_vy = self.Kd * self.vel_filtered_y
            ff_x_deg, ff_y_deg = 0.0, 0.0

        self.integral_x = np.clip(self.integral_x + err_x * dt, -10.0, 10.0)
        self.integral_y = np.clip(self.integral_y + err_y * dt, -10.0, 10.0)

        tilt_x_deg = float(np.clip(SIGN_Y_AXIS * (self.Kp * err_y + self.Ki * self.integral_y - damped_vy + ff_y_deg), -MAX_TILT_DEG, MAX_TILT_DEG))
        tilt_y_deg = float(np.clip(SIGN_X_AXIS * (self.Kp * err_x + self.Ki * self.integral_x - damped_vx + ff_x_deg), -MAX_TILT_DEG, MAX_TILT_DEG))

        # Record evaluation metrics during EVALUATING phase
        if self.state == "EVALUATING":
            ball_r_cm = math.hypot(self.smooth_pos_x * 100.0, self.smooth_pos_y * 100.0)
            radial_err = ball_r_cm - CIRCLE_RADIUS_CM
            d_tilt_x = (tilt_x_deg - self.prev_tilt_deg[0]) / dt
            d_tilt_y = (tilt_y_deg - self.prev_tilt_deg[1]) / dt

            # Track unwrapped angular travel around the circle to detect stalls
            if ball_r_cm > 1.2:
                cur_angle = math.atan2(self.smooth_pos_y, self.smooth_pos_x)
                if self.prev_ball_angle is not None:
                    d_ang = (cur_angle - self.prev_ball_angle + math.pi) % (2.0 * math.pi) - math.pi
                    self.accumulated_angle += d_ang
                self.prev_ball_angle = cur_angle

            self.sum_track_err_sq += (err_x**2 + err_y**2)
            self.sum_radial_err_sq += (radial_err**2)
            self.sum_chatter_sq += (d_tilt_x**2 + d_tilt_y**2)
            self.eval_samples += 1

        self.prev_tilt_deg = (tilt_x_deg, tilt_y_deg)
        return math.radians(tilt_x_deg), math.radians(tilt_y_deg)

    def step_tuner_state_machine(self, pos_x, pos_y, dt):
        now = time.time()
        ball_r_cm = math.hypot(pos_x * 100.0, pos_y * 100.0)
        self.last_ball_r_cm = ball_r_cm
        speed_cms = math.hypot(self.vel_filtered_x, self.vel_filtered_y)

        if self.state == "WAIT_SETTLE":
            if ball_r_cm < 1.2 and speed_cms < 1.5:
                self.settle_timer += dt
                if self.settle_timer >= SETTLE_DURATION_SEC:
                    self.begin_trial_warmup()
            else:
                self.settle_timer = 0.0

        elif self.state in ("WARMUP", "EVALUATING"):
            if ball_r_cm > MAX_SAFE_RADIUS_CM:
                print(f"[TUNER] Trial {self.trial_num} aborted (ball hit rim at r={ball_r_cm:.1f} cm)")
                self.finish_trial(9999.0)
                return

            if self.state == "WARMUP" and (now - self.phase_start_time) >= WARMUP_DURATION_SEC:
                self.begin_trial_eval()

            elif self.state == "EVALUATING" and (now - self.phase_start_time) >= EVAL_DURATION_SEC:
                n = max(1, self.eval_samples)
                mse_track = self.sum_track_err_sq / n
                mse_radial = self.sum_radial_err_sq / n
                mse_chatter = self.sum_chatter_sq / n

                # Penalize incomplete laps so stalling in a corner gets a high cost
                expected_angle = (TRAJ_SPEED_CM_S / CIRCLE_RADIUS_CM) * EVAL_DURATION_SEC
                lap_ratio = np.clip(self.accumulated_angle / expected_angle, 0.0, 1.2)
                stall_penalty = 25.0 * (max(0.0, 1.0 - lap_ratio) ** 2)

                total_cost = mse_track + 1.5 * mse_radial + 0.0008 * mse_chatter + stall_penalty
                print(f"[TUNER]   Lap completion: {lap_ratio * 100:.0f}% | Track MSE: {mse_track:.2f} | Radial MSE: {mse_radial:.2f}")
                self.finish_trial(total_cost)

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
                    self.integral_x = 0.0
                    self.integral_y = 0.0
                    self.prev_pos_x = None
                    self.prev_pos_y = None
                    self.smooth_pos_x = None
                    self.smooth_pos_y = None
                    self.vel_filtered_x = 0.0
                    self.vel_filtered_y = 0.0

                    if self.state in ("WARMUP", "EVALUATING"):
                        if self.last_ball_r_cm > 4.2:
                            print(f"[TUNER] Trial {self.trial_num} lost ball off edge -> penalizing")
                            self.finish_trial(9999.0)
                        else:
                            self.enter_settle_phase()

                    self.send_angles(self.ik.solve(0.0, 0.0), force=True)
                else:
                    self.step_tuner_state_machine(pos_x, pos_y, dt)
                    tilt_x, tilt_y = self.update_pid_2d(pos_x, pos_y, dt)
                    self.send_angles(self.ik.solve(tilt_x, tilt_y))

            except queue.Empty:
                continue
            except Exception as e:
                print(f"[CONTROL] Loop error: {e}")
                break

        if self.ser:
            self.send_angles(self.ik.solve(0.0, 0.0), force=True)
            self.ser.close()

    def run(self):
        print("[INFO] Automated PID Tuner Ready. Click video window and press 'a' to start, 's' to stop, 'q' to quit.")
        self.running = True
        cv2.namedWindow("Stewart Platform Auto-Tuner")

        cam_t = Thread(target=self.camera_thread, daemon=True)
        ctrl_t = Thread(target=self.control_thread, daemon=True)
        cam_t.start()
        ctrl_t.start()

        while self.running:
            if self.latest_vis_frame is not None:
                frame = self.latest_vis_frame.copy()
                w = self.config['camera']['frame_width']
                h = self.config['camera']['frame_height']

                r_m = CIRCLE_RADIUS_CM * 0.01
                rx_px = int((r_m / self.scale_factor_x) * (w / 2.0))
                ry_px = int((r_m / self.scale_factor_y) * (h / 2.0))
                cv2.ellipse(frame, (w // 2, h // 2), (rx_px, ry_px), 0, 0, 360, (255, 200, 0), 2)

                if self.circle_active:
                    tx_m, ty_m, _, _ = self.get_circle_target()
                    tpx = int((tx_m / self.scale_factor_x) * (w / 2.0) + (w / 2.0))
                    tpy = int((ty_m / self.scale_factor_y) * (h / 2.0) + (h / 2.0))
                    cv2.circle(frame, (tpx, tpy), 6, (0, 165, 255), -1)

                cv2.putText(frame, f"STATE: {self.state} (Trial #{self.trial_num})", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
                cv2.putText(frame, f"Testing: Kp={self.candidate_gains[0]:.2f} Ki={self.candidate_gains[1]:.2f} Kd={self.candidate_gains[2]:.2f}",
                            (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                best_str = f"{self.best_cost:.2f}" if self.best_cost < 9000 else "---"
                cv2.putText(frame, f"Best:    Kp={self.best_gains[0]:.2f} Ki={self.best_gains[1]:.2f} Kd={self.best_gains[2]:.2f} (Cost: {best_str})",
                            (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                cv2.putText(frame, "Keys: [a] Auto-Tune  [s] Stop  [q] Quit", (10, h - 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

                cv2.imshow("Stewart Platform Auto-Tuner", frame)

            key = cv2.waitKey(20) & 0xFF
            if key == ord('q'):
                break
            elif key in (ord('a'), ord('A')) and self.state == "IDLE":
                self.start_auto_tune()
            elif key in (ord('s'), ord('S')) and self.state != "IDLE":
                self.stop_auto_tune()

        self.running = False
        cv2.destroyAllWindows()


if __name__ == "__main__":
    tuner = AutomatedPIDTuner()
    tuner.run()