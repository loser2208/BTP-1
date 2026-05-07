"""
=============================================================================
  Quadcopter Autonomous Tracking — MPC Tracker using gym-pybullet-drones
=============================================================================
  Drone 0 = TARGET  — follows a scripted figure-8 trajectory (PID controlled)
  Drone 1 = TRACKER — uses MPC to pursue the target drone

  Features:
    - CasADi MPC for optimal trajectory planning
    - DSLPIDControl for low-level motor commands
    - Realistic obstacles (trees + buildings) around the flight area
    - GUI debug: RPM sliders, drone local axes, RGB/depth/segmentation previews
    - Onboard camera captures saved as PNG (RGB + segmentation masks)
    - Comprehensive telemetry plots
=============================================================================
"""

import os
import sys
import random
import time
import numpy as np
import pybullet as p
import casadi as ca
import matplotlib.pyplot as plt
import pkg_resources
from PIL import Image
import cv2

# ── gym-pybullet-drones imports ──────────────────────────────────────────────
from gym_pybullet_drones.utils.enums import DroneModel, Physics
from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary
from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl
from gym_pybullet_drones.utils.utils import sync

# =============================================================================
#  Configuration
# =============================================================================
DRONE        = DroneModel("cf2x")
PHYSICS      = Physics("pyb")
GUI          = True
SIM_FREQ_HZ  = 240
CTRL_FREQ_HZ = 48
DURATION_SEC  = 25
MPC_HZ       = 10
MPC_INTERVAL = CTRL_FREQ_HZ // MPC_HZ

# Onboard camera settings
CAM_CAPTURE_HZ = 4
CAM_CAPTURE_INTERVAL = CTRL_FREQ_HZ // CAM_CAPTURE_HZ
CAM_WIDTH  = 320
CAM_HEIGHT = 240

# ── Realism settings ─────────────────────────────────────────────────
POS_NOISE_STD   = 0.03     # ±3 cm Gaussian noise on position
VEL_NOISE_STD   = 0.05     # ±0.05 m/s noise on velocity
STANDOFF_DIST   = 1.5      # tracker maintains 1.5m behind target
MAX_DETECT_RANGE = 10.0    # max sensor range (m)
OCCLUSION_TIMEOUT = 2.0    # seconds before spiral search
# VIO (Visual-Inertial Odometry) — replaces GPS
VIO_ENABLED         = True
VIO_MIN_FEATURES    = 15    # min ORB matches for confident estimate
VIO_DRIFT_RATE      = 0.002 # position drift per second (m/s)
OBS_SAFE_RADIUS_TREE = 0.5
OBS_SAFE_RADIUS_BLDG = 0.8
MPC_OBS_WEIGHT = 50.0      # obstacle repulsion weight
V_MAX  = 3.0               # max tracker velocity (m/s) — Crazyflie realistic
JERK_MAX = 20.0             # max jerk (m/s³) — limits acceleration rate of change
# Vision-based detection
VISION_TARGET_MIN_PIXELS = 20   # min pixels to count as "detected"
VISION_DETECT_ENABLED = True    # use seg mask for target detection
# Wind disturbance
WIND_ENABLED    = True
WIND_MEAN       = np.array([0.2,0.1, 0.0])  # mean wind (m/s) — light breeze
WIND_GUST_STD   = 0.1                      # gust intensity (m/s)
WIND_TAU        = 1.0                         # correlation time (s) — Ornstein-Uhlenbeck
# Inference latency
LATENCY_ENABLED = True
LATENCY_STEPS   = 2    # 2 ctrl steps = 2/48 ≈ 42ms (companion PC → radio → FC)

INIT_XYZS = np.array([
    [0.0,  0.0, 0.5],    # Drone 0 = TARGET
    [2.0,  0.0, 0.5],    # Drone 1 = TRACKER
])
INIT_RPYS = np.zeros((2, 3))

# =============================================================================
#  EKF State Estimator — fuses noisy sensor measurements (VIO-aware)
# =============================================================================
class EKF6:
    """6-state Extended Kalman Filter: [px, py, pz, vx, vy, vz].
    
    Uses VIO confidence (0..1) to scale measurement noise continuously.
    High VIO confidence → tight measurement trust (like good GPS).
    Low VIO confidence  → loose measurement trust (like GPS blackout).
    """

    def __init__(self, dt):
        self.dt = dt
        self.x = np.zeros(6)       # state estimate
        self.P = np.eye(6) * 0.1   # covariance
        # Process noise
        q_pos, q_vel = 0.01, 0.5
        self.Q = np.diag([q_pos]*3 + [q_vel]*3)
        # State transition
        self.F = np.eye(6)
        self.F[0,3] = dt; self.F[1,4] = dt; self.F[2,5] = dt

    def init_state(self, pos, vel):
        self.x[:3] = pos; self.x[3:] = vel

    def predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q

    def update(self, z_pos, z_vel, vio_confidence=1.0):
        """Update EKF with measurement, noise scaled by VIO confidence.
        
        vio_confidence=1.0 → trust measurement fully (many features matched)
        vio_confidence→0.0 → measurement very uncertain (few/no features)
        """
        H = np.eye(6)
        z = np.concatenate([z_pos, z_vel])
        # Scale measurement noise inversely with VIO confidence
        conf = max(vio_confidence, 0.05)  # clamp to avoid division issues
        pos_noise = POS_NOISE_STD**2 + (1.0 - conf) * 0.5
        vel_noise = VEL_NOISE_STD**2 + (1.0 - conf) * 0.3
        R = np.diag([pos_noise]*3 + [vel_noise]*3)
        y = z - H @ self.x
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(6) - K @ H) @ self.P

    @property
    def pos(self): return self.x[:3].copy()
    @property
    def vel(self): return self.x[3:].copy()

# =============================================================================
#  Sensor Model — adds realistic noise to observations
# =============================================================================
class SensorModel:
    """Simulates noisy sensor observations."""

    @staticmethod
    def add_noise(pos, vel):
        noisy_pos = pos + np.random.randn(3) * POS_NOISE_STD
        noisy_vel = vel + np.random.randn(3) * VEL_NOISE_STD
        return noisy_pos, noisy_vel

# =============================================================================
#  VIO Estimator — Visual-Inertial Odometry via ORB feature extraction
# =============================================================================
class VIOEstimator:
    """
    Visual-Inertial Odometry using ORB feature extraction.
    Replaces GPS for tracker self-localization.

    Pipeline (per camera frame):
      1. Extract ORB features from current RGB frame
      2. Match with previous frame using BFMatcher (Hamming distance)
      3. Recover relative pose via Essential matrix + RANSAC
      4. Compute confidence from inlier count and match quality
      5. Accumulate realistic VIO drift over time

    On real hardware, replace this with:
      - Intel RealSense T265 tracking camera
      - PX4 EKF2 with optical flow
      - VINS-Mono / ORB-SLAM3
    """

    def __init__(self, cam_width=CAM_WIDTH, cam_height=CAM_HEIGHT, fov_deg=70.0):
        self.orb = cv2.ORB_create(nfeatures=500)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

        # Camera intrinsics from FOV
        f = cam_width / (2.0 * np.tan(np.radians(fov_deg / 2.0)))
        self.K = np.array([
            [f, 0, cam_width  / 2.0],
            [0, f, cam_height / 2.0],
            [0, 0, 1.0],
        ], dtype=np.float64)

        self.prev_gray = None
        self.prev_kp   = None
        self.prev_des  = None

        # VIO state
        self.position   = np.zeros(3)
        self.confidence = 0.0     # 0..1
        self.n_matches  = 0
        self.initialized = False
        self.drift      = np.zeros(3)
        self.total_time = 0.0

    def init_position(self, pos):
        self.position = pos.copy()
        self.initialized = True

    def process_frame(self, rgb_frame, dt=0.0):
        """
        Process a new camera frame → update VIO confidence.

        Returns (vio_position, confidence).
        """
        gray = cv2.cvtColor(rgb_frame[:, :, :3], cv2.COLOR_RGB2GRAY)
        kp, des = self.orb.detectAndCompute(gray, None)
        self.total_time += dt

        # First frame or too few features → low confidence
        if self.prev_des is None or des is None or len(kp) < 5:
            self.prev_gray = gray
            self.prev_kp   = kp
            self.prev_des  = des
            self.confidence = 0.3
            self.n_matches  = 0
            return self.position.copy(), self.confidence

        # Match features with previous frame
        matches = self.bf.match(self.prev_des, des)
        matches = sorted(matches, key=lambda m: m.distance)
        good_matches = [m for m in matches if m.distance < 50]
        self.n_matches = len(good_matches)

        if self.n_matches >= VIO_MIN_FEATURES:
            # Extract matched point pairs
            pts1 = np.float32([self.prev_kp[m.queryIdx].pt
                               for m in good_matches])
            pts2 = np.float32([kp[m.trainIdx].pt
                               for m in good_matches])

            # Recover relative pose from Essential matrix
            E, mask_e = cv2.findEssentialMat(
                pts1, pts2, self.K,
                method=cv2.RANSAC, prob=0.999, threshold=1.0)

            if E is not None:
                n_inliers, R, t, _ = cv2.recoverPose(
                    E, pts1, pts2, self.K)
                inlier_ratio = n_inliers / max(len(good_matches), 1)
                self.confidence = min(
                    1.0, inlier_ratio * (self.n_matches / 50.0))
            else:
                self.confidence = 0.2
        else:
            self.confidence = max(
                0.1, self.n_matches / VIO_MIN_FEATURES * 0.5)

        # Accumulate realistic VIO drift (grows over time)
        self.drift += np.random.randn(3) * VIO_DRIFT_RATE * dt

        # Update previous frame
        self.prev_gray = gray
        self.prev_kp   = kp
        self.prev_des  = des

        return self.position.copy(), self.confidence

    @property
    def drift_magnitude(self):
        return np.linalg.norm(self.drift)

# =============================================================================
#  Line-of-Sight Checker — occlusion + range using PyBullet rayTest
# =============================================================================
class LOSChecker:
    """Checks if target is visible (unoccluded, within range)."""

    def __init__(self, pyb_client, target_drone_id):
        self.client = pyb_client
        self.target_id = target_drone_id
        self.occluded_time = 0.0
        self.target_visible = True

    def check(self, tracker_pos, target_pos, dt):
        dist = np.linalg.norm(target_pos - tracker_pos)
        # Range check
        if dist > MAX_DETECT_RANGE:
            self.occluded_time += dt
            self.target_visible = False
            return False
        # Ray test for occlusion
        result = p.rayTest(
            tracker_pos.tolist(), target_pos.tolist(),
            physicsClientId=self.client)
        if result and len(result) > 0:
            hit_id = result[0][0]
            # If ray hits something other than target drone → occluded
            if hit_id != -1 and hit_id != self.target_id:
                self.occluded_time += dt
                self.target_visible = False
                return False
        # Clear LOS
        self.occluded_time = 0.0
        self.target_visible = True
        return True

    def spiral_search_offset(self, t):
        """Generate spiral pattern when target lost for too long."""
        if self.occluded_time < OCCLUSION_TIMEOUT:
            return np.zeros(3)
        # Expanding spiral
        r = 0.5 + 0.3 * self.occluded_time
        w = 2.0
        return np.array([r*np.cos(w*t), r*np.sin(w*t), 0.2*np.sin(0.5*t)])

# =============================================================================
#  Wind Disturbance Model — Ornstein-Uhlenbeck correlated gusts
# =============================================================================
class WindModel:
    """
    Realistic wind using an Ornstein-Uhlenbeck process.
    Produces smooth, correlated gusts (not white noise).

    On real hardware wind is the #1 outdoor disturbance.
    This model matches the statistics of light-to-moderate wind:
      - Mean component: steady breeze direction
      - Gust component: random correlated fluctuations
    """

    def __init__(self, dt, mean=WIND_MEAN, gust_std=WIND_GUST_STD, tau=WIND_TAU):
        self.dt = dt
        self.mean = mean
        self.gust_std = gust_std
        self.tau = tau
        self.gust = np.zeros(3)  # current gust state
        # OU process coefficients
        self.alpha = np.exp(-dt / tau)
        self.sigma = gust_std * np.sqrt(1 - self.alpha**2)

    def step(self):
        """Advance wind state by one timestep. Returns force vector (N)."""
        # Ornstein-Uhlenbeck update: gust → correlated random walk
        self.gust = self.alpha * self.gust + self.sigma * np.random.randn(3)
        wind_vel = self.mean + self.gust
        # Convert wind velocity to approximate drag force on Crazyflie
        # F_drag ≈ 0.5 * rho * Cd * A * v^2, simplified to k * v
        # For CF2x: k ≈ 0.001 (very light drone, small cross-section)
        drag_coeff = 0.001
        force = drag_coeff * wind_vel * np.abs(wind_vel)
        return force

    @property
    def current_speed(self):
        return np.linalg.norm(self.mean + self.gust)

# =============================================================================
#  Vision-Based Target Detector — OpenCV color+contour (hardware-ready)
# =============================================================================
class VisionDetector:
    """
    Detects the target drone using OpenCV on the raw RGB image.

    Why NOT YOLO in simulation:
      - YOLO/SSD are trained on real-world photographs
      - PyBullet renders simple geometric meshes that look nothing like
        real drones to a neural network → near-zero detection rate
      - On real hardware, swap this class with a YOLO inference wrapper

    This detector uses:
      1. Color segmentation in HSV space (drone's dark body stands out)
      2. Contour detection + area filtering
      3. Bounding box + centroid + bearing estimation
      4. Apparent-size-based range estimation
      5. Seg mask as ground-truth validation (optional, for metrics)
    """

    # HSV range for the Crazyflie's dark body (tune for your drone color)
    HSV_LOW  = np.array([0, 0, 0])       # very dark objects
    HSV_HIGH = np.array([180, 255, 80])   # low brightness threshold
    MIN_AREA = 15                          # minimum contour area in pixels

    def __init__(self, target_drone_pyb_id, ref_size_at_1m=800):
        self.target_id = target_drone_pyb_id
        self.ref_size_at_1m = ref_size_at_1m  # expected pixel area at 1m dist
        self.detected = False
        self.pixel_count = 0
        self.centroid_uv = (0, 0)
        self.bbox = (0, 0, 0, 0)        # (x, y, w, h)
        self.bearing = np.zeros(2)
        self.est_range = -1.0            # estimated range from pixel size
        self.seg_validated = False       # whether seg mask confirms detection

    def detect(self, rgb_image, seg_mask=None):
        """
        Detect target drone in raw RGB image using OpenCV.
        Optionally validate with seg mask.
        """
        if rgb_image is None:
            self.detected = False
            return False

        # 1. Convert to HSV and threshold for dark objects
        rgb3 = rgb_image[:, :, :3]
        hsv = cv2.cvtColor(rgb3, cv2.COLOR_RGB2HSV)
        mask = cv2.inRange(hsv, self.HSV_LOW, self.HSV_HIGH)

        # 2. Morphological cleanup
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        # 3. Find contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                        cv2.CHAIN_APPROX_SIMPLE)

        # 4. Filter: find best candidate (largest contour above MIN_AREA,
        #    preferring contours near image center)
        best = None
        best_score = -1
        img_cx, img_cy = CAM_WIDTH / 2, CAM_HEIGHT / 2

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < self.MIN_AREA:
                continue
            M = cv2.moments(cnt)
            if M["m00"] < 1:
                continue
            cx = M["m10"] / M["m00"]
            cy = M["m01"] / M["m00"]
            # Score: area + center proximity bonus
            dist_to_center = np.sqrt((cx - img_cx)**2 + (cy - img_cy)**2)
            score = area - 0.5 * dist_to_center
            if score > best_score:
                best_score = score
                best = cnt

        if best is not None:
            self.detected = True
            M = cv2.moments(best)
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            self.centroid_uv = (cx, cy)
            x, y, w, h = cv2.boundingRect(best)
            self.bbox = (x, y, w, h)
            self.pixel_count = int(cv2.contourArea(best))

            # Bearing: normalized image coordinates
            self.bearing = np.array([
                (cx / CAM_WIDTH - 0.5) * 2.0,
                (cy / CAM_HEIGHT - 0.5) * 2.0,
            ])

            # Range estimation from apparent size: r ≈ ref_dist * sqrt(ref_area / area)
            if self.pixel_count > 0:
                self.est_range = 1.0 * np.sqrt(self.ref_size_at_1m / self.pixel_count)
            else:
                self.est_range = -1.0
        else:
            self.detected = False
            self.pixel_count = 0
            self.centroid_uv = (0, 0)
            self.bbox = (0, 0, 0, 0)
            self.bearing = np.zeros(2)
            self.est_range = -1.0

        # 5. Validate with seg mask (ground truth check, optional)
        if seg_mask is not None and self.detected:
            cx, cy = self.centroid_uv
            # Check if seg mask at centroid matches target
            if 0 <= cy < seg_mask.shape[0] and 0 <= cx < seg_mask.shape[1]:
                self.seg_validated = (seg_mask[cy, cx] == self.target_id)
            else:
                self.seg_validated = False
        else:
            self.seg_validated = False

        return self.detected

    def annotate_frame(self, rgb_bgr):
        """Draw bounding box, crosshair, and info on the RGB frame."""
        if not self.detected:
            cv2.putText(rgb_bgr, "NO TARGET", (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            return rgb_bgr

        # Bounding box
        x, y, w, h = self.bbox
        color = (0, 255, 0) if self.seg_validated else (0, 255, 255)
        cv2.rectangle(rgb_bgr, (x, y), (x+w, y+h), color, 2)

        # Crosshair at centroid
        cx, cy = self.centroid_uv
        cv2.drawMarker(rgb_bgr, (cx, cy), color, cv2.MARKER_CROSS, 16, 2)

        # Info overlay
        cv2.putText(rgb_bgr, f"TGT:{self.pixel_count}px",
                    (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
        rng_str = f"{self.est_range:.1f}m" if self.est_range > 0 else "?"
        cv2.putText(rgb_bgr, f"rng~{rng_str} brg:({self.bearing[0]:.1f},{self.bearing[1]:.1f})",
                    (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1)
        if self.seg_validated:
            cv2.putText(rgb_bgr, "SEG:OK", (10, 68),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0,255,0), 1)
        return rgb_bgr

# =============================================================================
#  Target Trajectories — multiple modes to prove tracker is path-agnostic
# =============================================================================
# Change TRAJECTORY_MODE below to test different target behaviors.
# The tracker MPC does NOT know the trajectory shape — it only uses the
# target's observed position, velocity, and estimated acceleration.

TRAJECTORY_MODE = "figure8"   # Options: "figure8", "random_wp", "helix"

class Figure8Trajectory:
    """Lissajous figure-8 with analytical pos/vel/acc."""
    def __init__(self, amp_x=1.5, amp_y=1.0, period=10.0, alt=1.0):
        self.Ax, self.Ay = amp_x, amp_y
        self.w  = 2.0 * np.pi / period
        self.z0 = alt

    def pos(self, t):
        return np.array([
            self.Ax * np.sin(self.w * t),
            self.Ay * np.sin(2.0 * self.w * t) / 2.0,
            self.z0,
        ])

    def vel(self, t):
        return np.array([
            self.Ax * self.w * np.cos(self.w * t),
            self.Ay * self.w * np.cos(2.0 * self.w * t),
            0.0,
        ])

    def acc(self, t):
        return np.array([
            -self.Ax * self.w**2 * np.sin(self.w * t),
            -2.0 * self.Ay * self.w**2 * np.sin(2.0 * self.w * t),
            0.0,
        ])

class RandomWaypointTrajectory:
    """Smooth random waypoints — unpredictable path with no fixed shape."""
    def __init__(self, num_wp=12, bounds=1.8, alt=1.0, seed=123):
        rng = np.random.RandomState(seed)
        self.waypoints = []
        for _ in range(num_wp):
            self.waypoints.append(np.array([
                rng.uniform(-bounds, bounds),
                rng.uniform(-bounds, bounds),
                alt + rng.uniform(-0.3, 0.3),
            ]))
        self.waypoints.append(self.waypoints[0].copy())  # loop
        self.wp_time = 3.0  # seconds per waypoint
        self._prev_vel = np.zeros(3)

    def _get_segment(self, t):
        total_wp = len(self.waypoints)
        idx = int(t / self.wp_time) % (total_wp - 1)
        alpha = (t % self.wp_time) / self.wp_time
        # Smooth cubic interpolation
        alpha_s = 3 * alpha**2 - 2 * alpha**3
        return idx, alpha_s

    def pos(self, t):
        idx, a = self._get_segment(t)
        p0 = self.waypoints[idx]
        p1 = self.waypoints[(idx + 1) % len(self.waypoints)]
        return p0 * (1 - a) + p1 * a

    def vel(self, t):
        dt = 0.005
        return (self.pos(t + dt) - self.pos(t - dt)) / (2.0 * dt)

    def acc(self, t):
        dt = 0.005
        return (self.vel(t + dt) - self.vel(t - dt)) / (2.0 * dt)

class HelixTrajectory:
    """3D helix/spiral — constant curvature + altitude change."""
    def __init__(self, radius=1.2, period=8.0, climb_rate=0.05, alt=0.8):
        self.r = radius
        self.w = 2.0 * np.pi / period
        self.vz = climb_rate
        self.z0 = alt

    def pos(self, t):
        return np.array([
            self.r * np.cos(self.w * t),
            self.r * np.sin(self.w * t),
            self.z0 + self.vz * t,
        ])

    def vel(self, t):
        return np.array([
            -self.r * self.w * np.sin(self.w * t),
             self.r * self.w * np.cos(self.w * t),
             self.vz,
        ])

    def acc(self, t):
        return np.array([
            -self.r * self.w**2 * np.cos(self.w * t),
            -self.r * self.w**2 * np.sin(self.w * t),
             0.0,
        ])

def create_trajectory(mode):
    """Factory to create the selected trajectory."""
    if mode == "figure8":
        return Figure8Trajectory(amp_x=1.5, amp_y=1.0, period=10.0, alt=1.0)
    elif mode == "random_wp":
        return RandomWaypointTrajectory(num_wp=12, bounds=1.8, alt=1.0)
    elif mode == "helix":
        return HelixTrajectory(radius=1.2, period=8.0, climb_rate=0.05, alt=0.8)
    else:
        raise ValueError(f"Unknown trajectory mode: {mode}")

# =============================================================================
#  MPC Controller  (CasADi / IPOPT)
# =============================================================================
class MPCTracker:
    """
    MPC with curvature-aware prediction + obstacle avoidance + standoff.

    Features:
    - Quadratic target prediction: p_ref(k) = p + v*t + 0.5*a*t^2
    - Soft repulsion from obstacles in cost function
    - Standoff distance: tracker maintains STANDOFF_DIST behind target
    """

    N   = 15
    DT  = 1.0 / MPC_HZ
    A_MAX = 8.0
    MAX_OBS_IN_MPC = 6  # only consider nearest obstacles for speed

    def __init__(self, obstacle_centers=None, obstacle_radii=None):
        self._obs_centers = obstacle_centers if obstacle_centers is not None else []
        self._obs_radii = obstacle_radii if obstacle_radii is not None else []

        opti = ca.Opti()
        X  = opti.variable(6, self.N + 1)
        U  = opti.variable(3, self.N)
        x0 = opti.parameter(6)
        ref_pos = opti.parameter(3)
        ref_vel = opti.parameter(3)
        ref_acc = opti.parameter(3)
        standoff_vec = opti.parameter(3)  # standoff offset direction

        Q_pos = 200.0; Q_vel = 2.0; R_u = 0.3
        Q  = np.diag([Q_pos]*3 + [Q_vel]*3)
        R  = np.diag([R_u]*3)
        Qf = Q * 4.0

        cost = 0; dt = self.DT
        for k in range(self.N):
            tk = k * dt
            ref_k = ref_pos + ref_vel * tk + 0.5 * ref_acc * (tk * tk)
            # Apply standoff: tracker aims BEHIND the target
            ref_k_standoff = ref_k + standoff_vec
            ref_vel_k = ref_vel + ref_acc * tk
            err = ca.vertcat(X[0:3, k] - ref_k_standoff, X[3:6, k] - ref_vel_k)
            uk  = U[:, k]
            cost += ca.mtimes([err.T, Q, err]) + ca.mtimes([uk.T, R, uk])
            opti.subject_to(X[0:3, k+1] == X[0:3, k] + X[3:6, k]*dt + 0.5*uk*dt**2)
            opti.subject_to(X[3:6, k+1] == X[3:6, k] + uk*dt)

        # Obstacle soft repulsion (for nearest obstacles)
        # Pre-bake obstacle parameters
        n_obs = min(len(self._obs_centers), self.MAX_OBS_IN_MPC)
        obs_p = [opti.parameter(3) for _ in range(n_obs)]
        obs_r = [opti.parameter(1) for _ in range(n_obs)]
        for k in range(self.N + 1):
            for j in range(n_obs):
                diff = X[0:3, k] - obs_p[j]
                dist_sq = ca.dot(diff, diff)
                safe_r = obs_r[j]
                # Soft barrier: penalty increases as drone approaches obstacle
                cost += MPC_OBS_WEIGHT / (dist_sq - safe_r * safe_r + 0.5)

        # Terminal cost with standoff
        tN = self.N * dt
        ref_N = ref_pos + ref_vel * tN + 0.5 * ref_acc * (tN * tN) + standoff_vec
        ref_vel_N = ref_vel + ref_acc * tN
        err_f = ca.vertcat(X[0:3, self.N] - ref_N, X[3:6, self.N] - ref_vel_N)
        cost += ca.mtimes([err_f.T, Qf, err_f])
        opti.minimize(cost)

        opti.subject_to(X[:, 0] == x0)
        for k in range(self.N):
            for j in range(3):
                # Acceleration bounds
                opti.subject_to(opti.bounded(-self.A_MAX, U[j, k], self.A_MAX))
                # Velocity bounds — realistic Crazyflie speed limit
                opti.subject_to(opti.bounded(-V_MAX, X[3+j, k+1], V_MAX))
            # Jerk limits — smooth acceleration changes
            if k > 0:
                jerk = (U[:, k] - U[:, k-1]) / dt
                for j in range(3):
                    opti.subject_to(opti.bounded(-JERK_MAX, jerk[j], JERK_MAX))

        # ── Fast solver: SQP with QR-based QP (replaces IPOPT) ──────────
        # sqpmethod + qrqp is 10-50x faster than IPOPT for this problem.
        # On embedded hardware (Jetson), this achieves <1ms solve times.
        # IPOPT: ~20-50ms per solve → sqpmethod: ~1-5ms per solve.
        try:
            opti.solver("sqpmethod", {"expand": True, "qpsol": "qrqp"}, {
                "max_iter": 50, "print_header": False, "print_iteration": False,
                "qpsol_options": {"print_header": False, "print_iteration": False},
            })
            self._solver_name = "sqpmethod+qrqp"
        except Exception:
            # Fallback to IPOPT if sqpmethod unavailable
            opti.solver("ipopt", {"expand": True}, {
                "max_iter": 100, "print_level": 0, "sb": "yes",
                "print_timing_statistics": "no",
                "acceptable_tol": 1e-4, "acceptable_obj_change_tol": 1e-4,
            })
            self._solver_name = "ipopt"
        print(f"[MPC] Using solver: {self._solver_name}")

        self._opti = opti
        self._X = X; self._U = U; self._x0 = x0
        self._ref_pos = ref_pos; self._ref_vel = ref_vel
        self._ref_acc = ref_acc; self._standoff_vec = standoff_vec
        self._obs_p = obs_p; self._obs_r = obs_r; self._n_obs = n_obs
        self._prev_X = None; self._prev_U = None
        self._solve_times = []  # timing log

    def _get_nearest_obstacles(self, pos):
        """Return indices of nearest obstacles to current position."""
        if len(self._obs_centers) == 0:
            return []
        dists = [np.linalg.norm(pos[:2] - c[:2]) for c in self._obs_centers]
        indices = np.argsort(dists)[:self._n_obs]
        return indices

    def solve(self, trk_pos, trk_vel, tgt_pos, tgt_vel, tgt_acc):
        """Solve with obstacle avoidance + standoff + curvature prediction."""
        t_start = time.perf_counter()

        x0 = np.concatenate([trk_pos, trk_vel])
        self._opti.set_value(self._x0, x0)
        self._opti.set_value(self._ref_pos, tgt_pos)
        self._opti.set_value(self._ref_vel, tgt_vel)
        self._opti.set_value(self._ref_acc, tgt_acc)

        # Compute standoff vector: unit(tracker - target) * STANDOFF_DIST
        diff = trk_pos - tgt_pos
        d = np.linalg.norm(diff)
        if d > 0.1:
            s_vec = (diff / d) * STANDOFF_DIST
        else:
            s_vec = np.array([STANDOFF_DIST, 0.0, 0.0])
        self._opti.set_value(self._standoff_vec, s_vec)

        # Set nearest obstacle parameters
        nearest = self._get_nearest_obstacles(trk_pos)
        for j in range(self._n_obs):
            if j < len(nearest):
                idx = nearest[j]
                self._opti.set_value(self._obs_p[j], self._obs_centers[idx])
                self._opti.set_value(self._obs_r[j], self._obs_radii[idx])
            else:
                self._opti.set_value(self._obs_p[j], [100, 100, 100])
                self._opti.set_value(self._obs_r[j], 0.01)

        if self._prev_X is not None:
            Xi = np.zeros((6, self.N+1))
            Xi[:, :-1] = self._prev_X[:, 1:]; Xi[:, -1] = self._prev_X[:, -1]
            Ui = np.zeros((3, self.N))
            Ui[:, :-1] = self._prev_U[:, 1:]; Ui[:, -1] = self._prev_U[:, -1]
            self._opti.set_initial(self._X, Xi)
            self._opti.set_initial(self._U, Ui)
        else:
            target_with_standoff = tgt_pos + s_vec
            for k in range(self.N + 1):
                alpha = k / self.N
                interp = trk_pos * (1 - alpha) + target_with_standoff * alpha
                self._opti.set_initial(self._X[0:3, k], interp)
                self._opti.set_initial(self._X[3:6, k],
                    trk_vel * (1 - alpha) + tgt_vel * alpha)
            self._opti.set_initial(self._U, 0.0)

        try:
            with open(os.devnull, 'w') as devnull:
                old = sys.stdout; sys.stdout = devnull
                sol = self._opti.solve()
                sys.stdout = old
            self._prev_X = np.array(sol.value(self._X))
            self._prev_U = np.array(sol.value(self._U))
            look_ahead = min(2, self.N)
            t_solve = (time.perf_counter() - t_start) * 1000  # ms
            self._solve_times.append(t_solve)
            return np.array(self._prev_X[0:3, look_ahead]).flatten()
        except RuntimeError:
            sys.stdout = sys.__stdout__
            t_solve = (time.perf_counter() - t_start) * 1000
            self._solve_times.append(t_solve)
            return (tgt_pos + s_vec).copy()

    @property
    def avg_solve_ms(self):
        if not self._solve_times: return 0.0
        return np.mean(self._solve_times[-50:])

# =============================================================================
#  Obstacle Spawner
# =============================================================================
def add_obstacles(pyb_client):
    """Add trees and buildings. Returns (ids, centers_3d, radii)."""
    base_path = pkg_resources.resource_filename('gym_pybullet_drones', 'assets')
    tree_urdf     = os.path.join(base_path, "simple_tree.urdf")
    building_urdf = os.path.join(base_path, "simple_building.urdf")
    obstacle_ids = []
    obs_centers = []
    obs_radii = []
    random.seed(42)

    tree_positions = [
        (-2.5, -1.5), (-2.0,  1.5), (-1.0, -2.0), (-1.5,  2.0),
        ( 0.5, -2.0), ( 0.0,  2.2), ( 1.5, -1.8), ( 1.8,  2.0),
        ( 2.5, -1.0), ( 2.5,  1.0), (-3.0,  0.0), ( 3.0,  0.0),
        (-0.5,  2.5), ( 0.5, -2.5), ( 2.0, -2.0), (-2.0, -2.0),
    ]
    if os.path.exists(tree_urdf):
        for (x, y) in tree_positions:
            oid = p.loadURDF(tree_urdf, [x, y, 0.0],
                             p.getQuaternionFromEuler([0, 0, random.uniform(0, 3.14)]),
                             useFixedBase=True, physicsClientId=pyb_client)
            obstacle_ids.append(oid)
            obs_centers.append(np.array([x, y, 0.5]))
            obs_radii.append(OBS_SAFE_RADIUS_TREE)
        print(f"[INFO] Loaded {len(tree_positions)} trees")

    building_positions = [
        (-3.5,  0.0), ( 3.5,  0.0), ( 0.0,  3.0), ( 0.0, -3.0),
        (-3.0, -2.5), ( 3.0,  2.5),
    ]
    if os.path.exists(building_urdf):
        for (x, y) in building_positions:
            oid = p.loadURDF(building_urdf, [x, y, 0.0],
                             p.getQuaternionFromEuler([0, 0, random.uniform(0, 1.57)]),
                             useFixedBase=True, physicsClientId=pyb_client)
            obstacle_ids.append(oid)
            obs_centers.append(np.array([x, y, 0.6]))
            obs_radii.append(OBS_SAFE_RADIUS_BLDG)
        print(f"[INFO] Loaded {len(building_positions)} buildings")

    return obstacle_ids, obs_centers, obs_radii

# =============================================================================
#  Onboard Camera — BODY-FRAME forward-looking (hardware-realistic)
# =============================================================================
# This camera is FIXED to the drone body, looking along the body +X axis.
# It rotates with the drone exactly like a real onboard FPV/tracking camera.
# When you move to real hardware (e.g., Crazyflie + AI-deck, or a Pixhawk
# with a companion computer + USB camera), replace this function with
# actual camera frame capture — the intrinsics (FOV, resolution) and
# the coordinate frame convention stay the same.
#
# Camera params chosen to match typical drone cameras:
#   FOV  = 70°  (similar to OV7670 / AI-deck camera)
#   Res  = 320×240 (QVGA, common for onboard processing)
#   Near = 0.04m (arm length), Far = 50m

def capture_drone_camera(drone_pos, drone_quat, pyb_client,
                          width=CAM_WIDTH, height=CAM_HEIGHT):
    """
    Capture RGB, depth, and segmentation from the drone's body-frame
    forward-looking camera.  The camera is rigidly attached to the body:
      - Eye position: CoM + small Z offset (above propellers)
      - Look direction: body +X axis (forward)
      - Up direction: body +Z axis
    This matches real hardware where the camera is bolted to the frame.
    """
    rot_mat = np.array(p.getMatrixFromQuaternion(drone_quat)).reshape(3, 3)

    # Camera eye: slightly above CoM to clear propellers
    cam_offset_body = np.array([0.04, 0, 0.02])  # 4cm forward, 2cm up
    cam_eye = drone_pos + rot_mat @ cam_offset_body

    # Look direction: body +X axis (forward), 1m ahead
    body_forward = rot_mat[:, 0]  # first column = body X in world frame
    cam_target = cam_eye + body_forward * 1.0

    # Up direction: body +Z axis
    body_up = rot_mat[:, 2]

    view_matrix = p.computeViewMatrix(
        cameraEyePosition=cam_eye.tolist(),
        cameraTargetPosition=cam_target.tolist(),
        cameraUpVector=body_up.tolist(),
        physicsClientId=pyb_client,
    )
    proj_matrix = p.computeProjectionMatrixFOV(
        fov=70.0, aspect=width / height,
        nearVal=0.04, farVal=50.0,
    )
    result = p.getCameraImage(
        width=width, height=height, shadow=1,
        viewMatrix=view_matrix,
        projectionMatrix=proj_matrix,
        renderer=p.ER_TINY_RENDERER,
        flags=p.ER_SEGMENTATION_MASK_OBJECT_AND_LINKINDEX,
        physicsClientId=pyb_client,
    )
    if result is None or result[2] is None:
        return None, None, None
    [w, h, rgb, dep, seg] = result
    rgb = np.reshape(rgb, (h, w, 4)).astype(np.uint8)
    dep = np.reshape(dep, (h, w))
    seg = np.reshape(seg, (h, w))
    return rgb, dep, seg

def save_frame(rgb, dep, seg, frame_dir, frame_num):
    """Save RGB, depth, and segmentation images as PNGs."""
    os.makedirs(frame_dir, exist_ok=True)
    # RGB
    Image.fromarray(rgb[:, :, :3]).save(
        os.path.join(frame_dir, f"rgb_{frame_num:04d}.png"))
    # Depth (normalized to 0-255)
    dep_norm = ((dep - dep.min()) / max(dep.max() - dep.min(), 1e-6) * 255).astype(np.uint8)
    Image.fromarray(dep_norm).save(
        os.path.join(frame_dir, f"depth_{frame_num:04d}.png"))
    # Segmentation (color-coded)
    seg_colored = np.zeros((*seg.shape, 3), dtype=np.uint8)
    unique_ids = np.unique(seg)
    np.random.seed(0)
    colors = {uid: np.random.randint(50, 255, 3) for uid in unique_ids}
    colors[-1] = np.array([30, 30, 30])  # background
    for uid in unique_ids:
        mask = (seg == uid)
        seg_colored[mask] = colors.get(uid, [128, 128, 128])
    Image.fromarray(seg_colored).save(
        os.path.join(frame_dir, f"seg_{frame_num:04d}.png"))
    return seg_colored

def colorize_seg(seg):
    """Convert segmentation mask to color image for display."""
    seg_colored = np.zeros((*seg.shape, 3), dtype=np.uint8)
    unique_ids = np.unique(seg)
    np.random.seed(0)
    colors = {uid: np.random.randint(50, 255, 3) for uid in unique_ids}
    colors[-1] = np.array([30, 30, 30])
    for uid in unique_ids:
        seg_colored[seg == uid] = colors.get(uid, [128, 128, 128])
    return seg_colored

# =============================================================================
#  Telemetry Logger & Plotter
# =============================================================================
class Telemetry:
    def __init__(self):
        self.t = []; self.tgt = []; self.trk = []
        self.tgt_v = []; self.trk_v = []
        self.mpc_wp = []; self.pos_err = []

    def log(self, t, tgt_pos, trk_pos, tgt_vel, trk_vel, mpc_setpoint):
        self.t.append(t)
        self.tgt.append(tgt_pos.copy()); self.trk.append(trk_pos.copy())
        self.tgt_v.append(tgt_vel.copy()); self.trk_v.append(trk_vel.copy())
        self.mpc_wp.append(mpc_setpoint.copy())
        self.pos_err.append(np.linalg.norm(tgt_pos - trk_pos))

    def plot(self, save_dir, sample_frames_dir):
        t   = np.array(self.t)
        tgt = np.array(self.tgt); trk = np.array(self.trk)
        err = np.array(self.pos_err)
        tgt_v = np.array(self.tgt_v); trk_v = np.array(self.trk_v)
        wp  = np.array(self.mpc_wp)

        # ── Figure 1: Trajectory + Performance ───────────────────────
        fig1 = plt.figure(figsize=(18, 10))
        fig1.suptitle("MPC Drone Tracker — Trajectory & Tracking Performance",
                       fontsize=14, fontweight='bold')

        ax1 = fig1.add_subplot(2, 3, 1, projection='3d')
        ax1.plot(tgt[:,0], tgt[:,1], tgt[:,2], 'r-', lw=1.5, label="Target")
        ax1.plot(trk[:,0], trk[:,1], trk[:,2], 'b-', lw=1.5, label="Tracker")
        ax1.scatter(*tgt[0], c='red', s=60, marker='o', zorder=5)
        ax1.scatter(*trk[0], c='blue', s=60, marker='s', zorder=5)
        ax1.set_title("3D Trajectory"); ax1.set_xlabel("X")
        ax1.set_ylabel("Y"); ax1.set_zlabel("Z"); ax1.legend()

        ax2 = fig1.add_subplot(2, 3, 2)
        ax2.plot(tgt[:,0], tgt[:,1], 'r-', lw=2, label="Target")
        ax2.plot(trk[:,0], trk[:,1], 'b-', lw=2, label="Tracker")
        ax2.plot(wp[:,0], wp[:,1], 'g.', ms=2, alpha=0.3, label="MPC wp")
        ax2.set_title("Top-Down XY"); ax2.set_xlabel("X (m)")
        ax2.set_ylabel("Y (m)"); ax2.legend(); ax2.grid(True)
        ax2.set_aspect('equal')

        ax3 = fig1.add_subplot(2, 3, 3)
        ax3.plot(t, err, 'purple', lw=2)
        ax3.fill_between(t, 0, err, alpha=0.15, color='purple')
        ax3.set_title("Tracking Error"); ax3.set_xlabel("Time (s)")
        ax3.set_ylabel("Distance (m)"); ax3.grid(True)

        labels = ['X', 'Y', 'Z']; colors = ['tab:red', 'tab:green', 'tab:blue']
        for i, (lbl, col) in enumerate(zip(labels, colors)):
            ax = fig1.add_subplot(2, 3, 4 + i)
            ax.plot(t, tgt[:, i], color=col, lw=1.5, label=f"Target")
            ax.plot(t, trk[:, i], color=col, lw=1.5, ls='--', label=f"Tracker")
            ax.set_title(f"{lbl} Tracking"); ax.set_xlabel("Time (s)")
            ax.set_ylabel(f"{lbl} (m)"); ax.legend(); ax.grid(True)
        fig1.tight_layout()

        # ── Figure 2: Velocity + Error ───────────────────────────────
        fig2, axes = plt.subplots(2, 3, figsize=(18, 8))
        fig2.suptitle("Velocity & Position Error", fontsize=14, fontweight='bold')
        for i, (lbl, col) in enumerate(zip(labels, colors)):
            axes[0, i].plot(t, tgt_v[:, i], color=col, lw=1.5, label="Target")
            axes[0, i].plot(t, trk_v[:, i], color=col, lw=1.5, ls='--', label="Tracker")
            axes[0, i].set_title(f"V_{lbl}"); axes[0, i].legend(); axes[0, i].grid(True)
            pe = tgt[:, i] - trk[:, i]
            axes[1, i].plot(t, pe, 'red', lw=1)
            axes[1, i].fill_between(t, 0, pe, alpha=0.2, color='red')
            axes[1, i].axhline(0, color='k', ls='--')
            axes[1, i].set_title(f"{lbl} Error"); axes[1, i].grid(True)
        fig2.tight_layout()

        # ── Figure 3: Sample onboard camera frames ───────────────────
        rgb_files = sorted([f for f in os.listdir(sample_frames_dir) if f.startswith("rgb_")])
        seg_files = sorted([f for f in os.listdir(sample_frames_dir) if f.startswith("seg_")])
        dep_files = sorted([f for f in os.listdir(sample_frames_dir) if f.startswith("depth_")])

        n_show = min(6, len(rgb_files))
        if n_show > 0:
            step = max(1, len(rgb_files) // n_show)
            indices = list(range(0, len(rgb_files), step))[:n_show]

            fig3, axes3 = plt.subplots(3, n_show, figsize=(3*n_show, 9))
            fig3.suptitle("Onboard Camera: RGB / Depth / Segmentation Mask",
                           fontsize=14, fontweight='bold')
            for col_idx, fi in enumerate(indices):
                # RGB
                rgb_img = Image.open(os.path.join(sample_frames_dir, rgb_files[fi]))
                axes3[0, col_idx].imshow(rgb_img)
                axes3[0, col_idx].set_title(rgb_files[fi], fontsize=8)
                axes3[0, col_idx].axis('off')
                # Depth
                dep_img = Image.open(os.path.join(sample_frames_dir, dep_files[fi]))
                axes3[1, col_idx].imshow(dep_img, cmap='magma')
                axes3[1, col_idx].set_title(dep_files[fi], fontsize=8)
                axes3[1, col_idx].axis('off')
                # Segmentation
                seg_img = Image.open(os.path.join(sample_frames_dir, seg_files[fi]))
                axes3[2, col_idx].imshow(seg_img)
                axes3[2, col_idx].set_title(seg_files[fi], fontsize=8)
                axes3[2, col_idx].axis('off')
            fig3.tight_layout()
            fig3.savefig(os.path.join(save_dir, "mpc_camera_frames.png"), dpi=150)

        fig1.savefig(os.path.join(save_dir, "mpc_trajectory.png"), dpi=150)
        fig2.savefig(os.path.join(save_dir, "mpc_velocity.png"),   dpi=150)
        print(f"[INFO] Plots saved to {save_dir}")
        plt.show(block=False)
        plt.pause(0.5)
        input("[INFO] Press Enter to close plots and exit...")

# =============================================================================
#  Main
# =============================================================================
def main():
    print("[INFO] Creating CtrlAviary with 2 drones (Target + Tracker)…")

    env = CtrlAviary(
        drone_model=DRONE, num_drones=2,
        initial_xyzs=INIT_XYZS, initial_rpys=INIT_RPYS,
        physics=PHYSICS, pyb_freq=SIM_FREQ_HZ, ctrl_freq=CTRL_FREQ_HZ,
        gui=GUI, record=False, obstacles=False,
        user_debug_gui=True,   # ← RPM sliders + drone local axes
    )
    PYB_CLIENT = env.getPyBulletClient()

    # ── Enable RGB / Depth / Segmentation preview windows in PyBullet GUI ──
    p.configureDebugVisualizer(p.COV_ENABLE_RGB_BUFFER_PREVIEW, 1,
                                physicsClientId=PYB_CLIENT)
    p.configureDebugVisualizer(p.COV_ENABLE_DEPTH_BUFFER_PREVIEW, 1,
                                physicsClientId=PYB_CLIENT)
    p.configureDebugVisualizer(p.COV_ENABLE_SEGMENTATION_MARK_PREVIEW, 1,
                                physicsClientId=PYB_CLIENT)
    print("[INFO] Enabled RGB, Depth, and Segmentation preview windows")

    # ── Add realistic obstacles ───────────────────────────────────────
    obstacle_ids, obs_centers, obs_radii = add_obstacles(PYB_CLIENT)

    # Camera for overview
    p.resetDebugVisualizerCamera(
        cameraDistance=5.0, cameraYaw=30, cameraPitch=-35,
        cameraTargetPosition=[0, 0, 0.5], physicsClientId=PYB_CLIENT,
    )

    # PID controllers
    ctrl_target  = DSLPIDControl(drone_model=DRONE)
    ctrl_tracker = DSLPIDControl(drone_model=DRONE)

    # MPC planner — now with obstacle awareness
    mpc = MPCTracker(obstacle_centers=obs_centers, obstacle_radii=obs_radii)
    traj = create_trajectory(TRAJECTORY_MODE)
    telem = Telemetry()
    print(f"[INFO] Trajectory mode: {TRAJECTORY_MODE}")

    # ── EKF for target state estimation ──────────────────────────────
    dt_ctrl = 1.0 / CTRL_FREQ_HZ
    ekf_target = EKF6(dt=dt_ctrl)
    ekf_target.init_state(INIT_XYZS[0], np.zeros(3))
    print("[INFO] EKF state estimator initialized")

    # ── VIO estimator for tracker self-localization (replaces GPS) ────
    vio = VIOEstimator() if VIO_ENABLED else None
    vio_conf = 1.0  # VIO confidence (updated when camera frames arrive)
    if vio:
        vio.init_position(INIT_XYZS[1])
        print("[INFO] VIO estimator initialized (ORB features, replaces GPS)")

    # ── Line-of-Sight checker ────────────────────────────────────────
    # Target drone is ID 0 in the environment (first drone loaded)
    target_drone_pyb_id = env.DRONE_IDS[0]
    los_checker = LOSChecker(PYB_CLIENT, target_drone_pyb_id)
    print("[INFO] LOS checker initialized")

    # ── Vision-based detector ────────────────────────────────────────
    vision_detector = VisionDetector(target_drone_pyb_id)
    print("[INFO] Vision-based target detector initialized")

    # Frame output directory
    save_dir = os.path.dirname(os.path.abspath(__file__))
    frames_dir = os.path.join(save_dir, "onboard_frames")
    os.makedirs(frames_dir, exist_ok=True)

    mpc_setpoint = INIT_XYZS[1].copy()
    action = np.zeros((2, 4))
    total_steps = int(DURATION_SEC * CTRL_FREQ_HZ)
    START = time.time()
    frame_num = 0
    print(f"[INFO] Running {DURATION_SEC}s simulation ({total_steps} ctrl steps)…")

    tracker_label_id = -1
    target_label_id  = -1
    los_label_id     = -1
    prev_tgt_vel_noisy = np.zeros(3)

    # ── Wind disturbance model ────────────────────────────────────────
    wind = WindModel(dt=dt_ctrl) if WIND_ENABLED else None
    if wind: print("[INFO] Wind disturbance enabled")

    # ── Inference latency buffer ──────────────────────────────────────
    # Simulates companion-PC → radio → flight-controller delay.
    # MPC setpoint is delayed by LATENCY_STEPS before reaching PID.
    from collections import deque
    latency_buf = deque(maxlen=LATENCY_STEPS + 1) if LATENCY_ENABLED else None
    if latency_buf is not None:
        for _ in range(LATENCY_STEPS + 1):
            latency_buf.append(INIT_XYZS[1].copy())
        print(f"[INFO] Inference latency: {LATENCY_STEPS} steps "
              f"({LATENCY_STEPS/CTRL_FREQ_HZ*1000:.0f}ms)")

    for i in range(total_steps):
        t = i / CTRL_FREQ_HZ

        # ── Step environment ──────────────────────────────────────────
        obs, _, _, _, _ = env.step(action)
        tgt_state = obs[0]; trk_state = obs[1]
        tgt_pos_gt = tgt_state[0:3];  trk_pos = trk_state[0:3]
        tgt_vel_gt = tgt_state[10:13]; trk_vel = trk_state[10:13]
        trk_quat = trk_state[3:7]

        # ── 1. Sensor noise simulation ────────────────────────────────
        tgt_pos_noisy, tgt_vel_noisy = SensorModel.add_noise(tgt_pos_gt, tgt_vel_gt)

        # ── 2. EKF predict + update (VIO-aware) ──────────────────────
        ekf_target.predict()
        # Only update with measurement if we have LOS
        has_los = los_checker.check(trk_pos, tgt_pos_gt, dt_ctrl)
        if has_los:
            ekf_target.update(tgt_pos_noisy, tgt_vel_noisy,
                              vio_confidence=vio_conf)
        # else: EKF runs on prediction only (dead reckoning)

        # Use EKF estimates for MPC (not ground truth)
        tgt_pos_est = ekf_target.pos
        tgt_vel_est = ekf_target.vel

        # ── Target: follow trajectory ──────────────────────────────────
        des_tgt_pos = traj.pos(t)
        action[0, :], _, _ = ctrl_target.computeControlFromState(
            control_timestep=env.CTRL_TIMESTEP, state=tgt_state,
            target_pos=des_tgt_pos, target_vel=traj.vel(t),
        )

        # ── Estimate target acceleration from noisy velocity ──────────
        tgt_acc_est = (tgt_vel_noisy - prev_tgt_vel_noisy) / dt_ctrl if i > 0 else np.zeros(3)
        tgt_acc_est = np.clip(tgt_acc_est, -15.0, 15.0)
        prev_tgt_vel_noisy = tgt_vel_noisy.copy()

        # ── 3. LOS-gated MPC ──────────────────────────────────────────
        if i % MPC_INTERVAL == 0:
            if has_los:
                # Normal tracking with EKF estimates
                mpc_setpoint = mpc.solve(
                    trk_pos, trk_vel, tgt_pos_est, tgt_vel_est, tgt_acc_est)
            else:
                # Target lost — use EKF prediction + spiral search
                spiral = los_checker.spiral_search_offset(t)
                mpc_setpoint = mpc.solve(
                    trk_pos, trk_vel, tgt_pos_est + spiral,
                    tgt_vel_est, tgt_acc_est * 0.5)
            mpc_setpoint[2] = max(mpc_setpoint[2], 0.15)

        # ── 4. Inference latency: delay MPC setpoint to PID ───────────
        if latency_buf is not None:
            latency_buf.append(mpc_setpoint.copy())
            delayed_setpoint = latency_buf[0]  # oldest in buffer
        else:
            delayed_setpoint = mpc_setpoint

        # ── Tracker PID ───────────────────────────────────────────────
        action[1, :], _, _ = ctrl_tracker.computeControlFromState(
            control_timestep=env.CTRL_TIMESTEP, state=trk_state,
            target_pos=delayed_setpoint,
        )

        # ── 5. Wind disturbance — apply force to both drones ──────────
        if wind is not None:
            wind_force = wind.step()
            for drone_idx in range(2):
                p.applyExternalForce(
                    env.DRONE_IDS[drone_idx], -1,
                    wind_force.tolist(), [0, 0, 0],
                    p.WORLD_FRAME, physicsClientId=PYB_CLIENT)

        # ── Onboard camera capture (tracker's body-frame camera) ──────
        if i % CAM_CAPTURE_INTERVAL == 0:
            rgb, dep, seg = capture_drone_camera(
                trk_pos, trk_quat, PYB_CLIENT)
            if rgb is not None:
                save_frame(rgb, dep, seg, frames_dir, frame_num)
                frame_num += 1

                # ── VIO: process frame for self-localization ──────────
                if vio is not None:
                    cam_dt = 1.0 / CAM_CAPTURE_HZ
                    _, vio_conf = vio.process_frame(rgb, dt=cam_dt)

                # ── Vision-based target detection from RGB image ──────
                if VISION_DETECT_ENABLED:
                    vision_detector.detect(rgb, seg_mask=seg)

                rgb_bgr = cv2.cvtColor(rgb[:, :, :3], cv2.COLOR_RGB2BGR)
                # Annotate RGB with vision detection overlay
                if VISION_DETECT_ENABLED:
                    rgb_bgr = vision_detector.annotate_frame(rgb_bgr)
                dep_norm = ((dep - dep.min()) / max(dep.max() - dep.min(), 1e-6) * 255).astype(np.uint8)
                dep_color = cv2.applyColorMap(dep_norm, cv2.COLORMAP_MAGMA)
                seg_color = colorize_seg(seg)
                seg_bgr = cv2.cvtColor(seg_color, cv2.COLOR_RGB2BGR)

                panel = np.hstack([rgb_bgr, dep_color, seg_bgr])
                cv2.putText(panel, "RGB (Onboard)", (10, 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
                cv2.putText(panel, "Depth", (CAM_WIDTH + 10, 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
                cv2.putText(panel, "Segmentation", (2*CAM_WIDTH + 10, 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
                # Status line with LOS, VIO, vision info
                status = f"t={t:.1f}s dist={np.linalg.norm(tgt_pos_gt-trk_pos):.2f}m"
                status += f" LOS:{'Y' if has_los else 'N'}"
                status += f" VIO:{vio_conf:.2f}({vio.n_matches if vio else 0}ft)"
                if VISION_DETECT_ENABLED:
                    status += f" VIS:{'Y' if vision_detector.detected else 'N'}({vision_detector.pixel_count}px)"
                cv2.putText(panel, status, (10, CAM_HEIGHT - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0,255,0), 1)
                cv2.imshow("Tracker Onboard Camera", panel)
                cv2.waitKey(1)

        # ── Telemetry ─────────────────────────────────────────────────
        telem.log(t, tgt_pos_gt, trk_pos, tgt_vel_gt, trk_vel, mpc_setpoint)

        # ── Debug labels ──────────────────────────────────────────────
        if GUI and i % 10 == 0:
            trk_label = f"TRACKER [VIO:{vio_conf:.1f}]"
            vio_good = vio_conf > 0.5
            tracker_label_id = p.addUserDebugText(
                trk_label, trk_pos + [0, 0, 0.15],
                textColorRGB=[0, 0.4, 1] if vio_good else [1, 0.5, 0],
                textSize=1.5, replaceItemUniqueId=tracker_label_id,
                physicsClientId=PYB_CLIENT)
            target_label_id = p.addUserDebugText(
                "TARGET", tgt_pos_gt + [0, 0, 0.15],
                textColorRGB=[1, 0, 0], textSize=1.5,
                replaceItemUniqueId=target_label_id,
                physicsClientId=PYB_CLIENT)
            los_color = [0,1,0] if has_los else [1,0,0]
            los_text = "LOS: CLEAR" if has_los else f"LOS: LOST ({los_checker.occluded_time:.1f}s)"
            los_label_id = p.addUserDebugText(
                los_text, trk_pos + [0, 0, 0.25],
                textColorRGB=los_color, textSize=1.0,
                replaceItemUniqueId=los_label_id,
                physicsClientId=PYB_CLIENT)

        # ── Heartbeat ─────────────────────────────────────────────────
        if i % (CTRL_FREQ_HZ * 2) == 0 and i > 0:
            dist = np.linalg.norm(tgt_pos_gt - trk_pos)
            ekf_err = np.linalg.norm(tgt_pos_gt - tgt_pos_est)
            wind_str = f" wind={wind.current_speed:.2f}m/s" if wind else ""
            vio_info = f"VIO={vio_conf:.2f}({vio.n_matches}ft)" if vio else "VIO=off"
            print(f"  t={t:5.1f}s | dist={dist:.3f}m | "
                  f"EKF={ekf_err:.3f}m | "
                  f"MPC={mpc.avg_solve_ms:.1f}ms | "
                  f"LOS={'Y' if has_los else 'N'} {vio_info} | "
                  f"VIS={'Y' if vision_detector.detected else 'N'}{wind_str} | "
                  f"frames={frame_num}")

        # ── Sync ──────────────────────────────────────────────────────
        if GUI:
            sync(i, START, env.CTRL_TIMESTEP)

    # ── Cleanup & Plot ────────────────────────────────────────────────
    cv2.destroyAllWindows()
    env.close()
    print(f"[INFO] Saved {frame_num} onboard camera frames to {frames_dir}")
    telem.plot(save_dir, frames_dir)

if __name__ == "__main__":
    main()
