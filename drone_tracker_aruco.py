"""
=============================================================================
  ArUco Marker-Based Drone Tracking — Scaled Simulation
=============================================================================
  Scaled-up simulation so ArUco detection works:
    - Camera: 640×480 (from 320×240)
    - 25cm ArUco billboard attached to target drone (visible from behind)
    - Standoff: 3m → marker ≈ 38 pixels (detectable)
    - Trajectory: wider figure-8 (amp 5m×3m), altitude 3m
    - Velocities/accelerations scaled proportionally

  On real hardware: print a 5-10cm marker, use a 640×480+ camera.
=============================================================================
"""

import os, sys, random, time
import numpy as np
import pybullet as p
import casadi as ca
import matplotlib.pyplot as plt
import pkg_resources
from PIL import Image
import cv2

from gym_pybullet_drones.utils.enums import DroneModel, Physics
from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary
from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl
from gym_pybullet_drones.utils.utils import sync

from drone_tracker_mpc import (
    DRONE, PHYSICS, GUI, SIM_FREQ_HZ, CTRL_FREQ_HZ, DURATION_SEC,
    MPC_HZ, MPC_INTERVAL, POS_NOISE_STD, VEL_NOISE_STD,
    MAX_DETECT_RANGE, OCCLUSION_TIMEOUT, GPS_BLACKOUT_ZONES,
    OBS_SAFE_RADIUS_TREE, OBS_SAFE_RADIUS_BLDG, MPC_OBS_WEIGHT,
    JERK_MAX,
    EKF6, SensorModel, LOSChecker, MPCTracker,
    add_obstacles, save_frame, colorize_seg, Telemetry,
)

# =============================================================================
#  SCALED Configuration — everything proportional for ArUco visibility
# =============================================================================
# Camera — higher res for marker detection
S_CAM_WIDTH  = 640
S_CAM_HEIGHT = 480
S_CAM_FOV    = 70.0
S_CAM_CAPTURE_HZ = 4
S_CAM_INTERVAL   = CTRL_FREQ_HZ // S_CAM_CAPTURE_HZ

# Scaled flight parameters
S_STANDOFF   = 3.0       # 3m standoff (marker ≈ 38px)
S_V_MAX      = 5.0       # m/s — realistic for larger drone
S_ALT        = 3.0       # 3m flight altitude
S_TRAJ_AX    = 5.0       # figure-8 X amplitude
S_TRAJ_AY    = 3.0       # figure-8 Y amplitude
S_TRAJ_PERIOD = 14.0     # slower period for wider path

S_INIT_XYZS = np.array([
    [0.0,  0.0, S_ALT],       # TARGET
    [S_STANDOFF, 0.0, S_ALT], # TRACKER
])
S_INIT_RPYS = np.array([[0,0,0], [0,0,0]])

# ArUco
ARUCO_DICT_TYPE   = cv2.aruco.DICT_4X4_50
ARUCO_MARKER_ID   = 0
ARUCO_MARKER_SIZE = 0.25  # 25cm physical marker
CAM_FX = S_CAM_WIDTH / (2.0 * np.tan(np.radians(S_CAM_FOV / 2.0)))
CAM_FY = CAM_FX
CAMERA_MATRIX = np.array([
    [CAM_FX, 0, S_CAM_WIDTH/2],
    [0, CAM_FY, S_CAM_HEIGHT/2],
    [0, 0, 1.0],
], dtype=np.float64)
DIST_COEFFS = np.zeros(5)

# =============================================================================
#  Scaled Figure-8 Trajectory
# =============================================================================
class ScaledFigure8:
    def __init__(self):
        self.Ax, self.Ay = S_TRAJ_AX, S_TRAJ_AY
        self.w = 2.0 * np.pi / S_TRAJ_PERIOD
        self.z0 = S_ALT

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

# =============================================================================
#  ArUco Billboard — large marker plane attached to target drone
# =============================================================================
def create_aruco_billboard(pyb_client, marker_size=ARUCO_MARKER_SIZE):
    """Create a large visual-only ArUco marker plane."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    marker_path = os.path.join(script_dir, "aruco_marker_0.png")

    if not os.path.exists(marker_path):
        d = cv2.aruco.getPredefinedDictionary(ARUCO_DICT_TYPE)
        img = cv2.aruco.generateImageMarker(d, ARUCO_MARKER_ID, 400)
        cv2.imwrite(marker_path, img)

    half = marker_size / 2.0
    vis = p.createVisualShape(
        p.GEOM_BOX, halfExtents=[half, half, 0.002],
        physicsClientId=pyb_client)
    body = p.createMultiBody(
        baseMass=0, baseCollisionShapeIndex=-1,
        baseVisualShapeIndex=vis, basePosition=[0, 0, 10],
        physicsClientId=pyb_client)

    tex = p.loadTexture(marker_path, physicsClientId=pyb_client)
    if tex >= 0:
        p.changeVisualShape(body, -1, textureUniqueId=tex,
                            rgbaColor=[1,1,1,1], physicsClientId=pyb_client)
        print(f"[ARUCO] Created {marker_size*100:.0f}cm billboard (body {body})")
    return body

def update_billboard(pyb_client, billboard_id, drone_pos, drone_quat):
    """Move billboard to sit on top of the drone, facing outward."""
    rot = np.array(p.getMatrixFromQuaternion(drone_quat)).reshape(3, 3)
    offset = rot @ np.array([0, 0, 0.04])  # 4cm above drone
    pos = drone_pos + offset
    # Tilt marker to face backward (toward tracker)
    p.resetBasePositionAndOrientation(
        billboard_id, pos.tolist(), drone_quat,
        physicsClientId=pyb_client)

# =============================================================================
#  Scaled Camera Capture
# =============================================================================
def capture_scaled_camera(drone_pos, drone_quat, pyb_client):
    rot = np.array(p.getMatrixFromQuaternion(drone_quat)).reshape(3, 3)
    cam_eye = drone_pos + rot @ np.array([0.04, 0, 0.02])
    cam_target = cam_eye + rot[:, 0] * 1.0
    body_up = rot[:, 2]
    vm = p.computeViewMatrix(cam_eye.tolist(), cam_target.tolist(),
                              body_up.tolist(), physicsClientId=pyb_client)
    pm = p.computeProjectionMatrixFOV(S_CAM_FOV, S_CAM_WIDTH/S_CAM_HEIGHT,
                                       0.04, 100.0)
    result = p.getCameraImage(S_CAM_WIDTH, S_CAM_HEIGHT, shadow=1,
                               viewMatrix=vm, projectionMatrix=pm,
                               renderer=p.ER_TINY_RENDERER,
                               flags=p.ER_SEGMENTATION_MASK_OBJECT_AND_LINKINDEX,
                               physicsClientId=pyb_client)
    if result is None or result[2] is None:
        return None, None, None
    w, h, rgb, dep, seg = result
    return (np.reshape(rgb, (h, w, 4)).astype(np.uint8),
            np.reshape(dep, (h, w)),
            np.reshape(seg, (h, w)))

# =============================================================================
#  ArUco Detector
# =============================================================================
class ArucoDetector:
    def __init__(self, marker_id=ARUCO_MARKER_ID, marker_size=ARUCO_MARKER_SIZE):
        self.marker_id = marker_id
        self.marker_size = marker_size
        self.aruco_dict = cv2.aruco.getPredefinedDictionary(ARUCO_DICT_TYPE)
        self.detector = cv2.aruco.ArucoDetector(
            self.aruco_dict, cv2.aruco.DetectorParameters())
        self.detected = False
        self.corners = None
        self.centroid_uv = (0, 0)
        self.bearing = np.zeros(2)
        self.rvec = None; self.tvec = None
        self.est_range = -1.0
        self.marker_area = 0

    def detect(self, rgb_image):
        if rgb_image is None:
            self.detected = False; return False
        gray = cv2.cvtColor(rgb_image[:, :, :3], cv2.COLOR_RGB2GRAY)
        corners, ids, _ = self.detector.detectMarkers(gray)
        if ids is not None:
            for i, mid in enumerate(ids.flatten()):
                if mid == self.marker_id:
                    self.detected = True
                    self.corners = corners[i][0]
                    cx = np.mean(self.corners[:, 0])
                    cy = np.mean(self.corners[:, 1])
                    self.centroid_uv = (int(cx), int(cy))
                    self.bearing = np.array([
                        (cx / S_CAM_WIDTH - 0.5) * 2.0,
                        (cy / S_CAM_HEIGHT - 0.5) * 2.0])
                    self.marker_area = cv2.contourArea(
                        self.corners.astype(np.int32))
                    obj_pts = np.array([
                        [-self.marker_size/2,  self.marker_size/2, 0],
                        [ self.marker_size/2,  self.marker_size/2, 0],
                        [ self.marker_size/2, -self.marker_size/2, 0],
                        [-self.marker_size/2, -self.marker_size/2, 0],
                    ], dtype=np.float64)
                    ok, rv, tv = cv2.solvePnP(
                        obj_pts, self.corners.astype(np.float64),
                        CAMERA_MATRIX, DIST_COEFFS)
                    if ok:
                        self.rvec = rv; self.tvec = tv.flatten()
                        self.est_range = np.linalg.norm(self.tvec)
                    return True
        self.detected = False; self.corners = None
        self.centroid_uv = (0,0); self.bearing = np.zeros(2)
        self.rvec = None; self.tvec = None
        self.est_range = -1.0; self.marker_area = 0
        return False

    def annotate_frame(self, rgb_bgr):
        if not self.detected or self.corners is None:
            cv2.putText(rgb_bgr, "ARUCO: SEARCHING", (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)
            return rgb_bgr
        pts = self.corners.astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(rgb_bgr, [pts], True, (0, 255, 0), 2)
        for corner in self.corners.astype(int):
            cv2.circle(rgb_bgr, tuple(corner), 4, (0, 0, 255), -1)
        cx, cy = self.centroid_uv
        cv2.drawMarker(rgb_bgr, (cx, cy), (0,255,0), cv2.MARKER_CROSS, 24, 2)
        if self.rvec is not None:
            try:
                cv2.drawFrameAxes(rgb_bgr, CAMERA_MATRIX, DIST_COEFFS,
                                  self.rvec, self.tvec.reshape(3,1),
                                  self.marker_size * 0.5)
            except: pass
        c = (0, 255, 0)
        cv2.putText(rgb_bgr, f"ARUCO ID:{self.marker_id} LOCKED",
                    (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 1)
        rng = f"{self.est_range:.2f}m" if self.est_range > 0 else "?"
        cv2.putText(rgb_bgr, f"rng={rng} area={self.marker_area:.0f}px",
                    (10, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.4, c, 1)
        cv2.putText(rgb_bgr, f"brg=({self.bearing[0]:.2f},{self.bearing[1]:.2f})",
                    (10, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.4, c, 1)
        if self.tvec is not None:
            cv2.putText(rgb_bgr,
                f"tvec=[{self.tvec[0]:.2f},{self.tvec[1]:.2f},{self.tvec[2]:.2f}]",
                (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0,200,255), 1)
        return rgb_bgr

# =============================================================================
#  Main
# =============================================================================
def main():
    print("=" * 60)
    print("  ArUco Marker Tracking — Scaled Simulation")
    print("=" * 60)
    print(f"  Camera: {S_CAM_WIDTH}×{S_CAM_HEIGHT}")
    print(f"  Marker: {ARUCO_MARKER_SIZE*100:.0f}cm")
    print(f"  Standoff: {S_STANDOFF}m -> ~{(ARUCO_MARKER_SIZE/S_STANDOFF)*CAM_FX:.0f}px")
    print(f"  Altitude: {S_ALT}m, Traj: {S_TRAJ_AX}×{S_TRAJ_AY}m")
    print("=" * 60)

    env = CtrlAviary(
        drone_model=DRONE, num_drones=2,
        initial_xyzs=S_INIT_XYZS, initial_rpys=S_INIT_RPYS,
        physics=PHYSICS, pyb_freq=SIM_FREQ_HZ, ctrl_freq=CTRL_FREQ_HZ,
        gui=GUI, record=False, obstacles=False, user_debug_gui=True)
    PYB_CLIENT = env.getPyBulletClient()

    p.configureDebugVisualizer(p.COV_ENABLE_RGB_BUFFER_PREVIEW, 1,
                                physicsClientId=PYB_CLIENT)
    p.configureDebugVisualizer(p.COV_ENABLE_DEPTH_BUFFER_PREVIEW, 1,
                                physicsClientId=PYB_CLIENT)
    p.configureDebugVisualizer(p.COV_ENABLE_SEGMENTATION_MARK_PREVIEW, 1,
                                physicsClientId=PYB_CLIENT)

    # ArUco billboard on target drone
    target_id = env.DRONE_IDS[0]
    billboard = create_aruco_billboard(PYB_CLIENT)

    # Obstacles
    obs_ids, obs_centers, obs_radii = add_obstacles(PYB_CLIENT)

    p.resetDebugVisualizerCamera(
        cameraDistance=10.0, cameraYaw=30, cameraPitch=-35,
        cameraTargetPosition=[0, 0, S_ALT/2], physicsClientId=PYB_CLIENT)

    # Controllers & MPC (with scaled standoff)
    ctrl_target  = DSLPIDControl(drone_model=DRONE)
    ctrl_tracker = DSLPIDControl(drone_model=DRONE)

    # Override standoff for scaled simulation (used at solve-time)
    import drone_tracker_mpc as dtm
    dtm.STANDOFF_DIST = S_STANDOFF
    mpc = MPCTracker(obstacle_centers=obs_centers, obstacle_radii=obs_radii)

    traj = ScaledFigure8()
    telem = Telemetry()

    dt_ctrl = 1.0 / CTRL_FREQ_HZ
    ekf = EKF6(dt=dt_ctrl)
    ekf.init_state(S_INIT_XYZS[0], np.zeros(3))
    los = LOSChecker(PYB_CLIENT, target_id)
    aruco = ArucoDetector()
    print("[INFO] All systems initialized")

    save_dir = os.path.dirname(os.path.abspath(__file__))
    frames_dir = os.path.join(save_dir, "onboard_frames_aruco")
    os.makedirs(frames_dir, exist_ok=True)

    mpc_setpoint = S_INIT_XYZS[1].copy()
    action = np.zeros((2, 4))
    total_steps = int(DURATION_SEC * CTRL_FREQ_HZ)
    START = time.time()
    frame_num = 0; aruco_count = 0
    prev_vel_n = np.zeros(3)
    tracker_label = -1; target_label = -1; los_label = -1

    for i in range(total_steps):
        t = i / CTRL_FREQ_HZ
        obs, _, _, _, _ = env.step(action)
        tgt_s = obs[0]; trk_s = obs[1]
        tgt_pos = tgt_s[0:3]; trk_pos = trk_s[0:3]
        tgt_vel = tgt_s[10:13]; trk_vel = trk_s[10:13]
        trk_quat = trk_s[3:7]; tgt_quat = tgt_s[3:7]

        # Move billboard with target drone
        update_billboard(PYB_CLIENT, billboard, tgt_pos, tgt_quat)

        # Sensor noise + EKF
        pos_n, vel_n = SensorModel.add_noise(tgt_pos, tgt_vel)
        gps_ok = SensorModel.is_gps_available(trk_pos)
        ekf.predict()
        has_los = los.check(trk_pos, tgt_pos, dt_ctrl)
        if has_los:
            ekf.update(pos_n, vel_n, gps_available=gps_ok)
        pos_est = ekf.pos; vel_est = ekf.vel

        # Target trajectory
        action[0, :], _, _ = ctrl_target.computeControlFromState(
            control_timestep=env.CTRL_TIMESTEP, state=tgt_s,
            target_pos=traj.pos(t), target_vel=traj.vel(t))

        # Acceleration estimate
        acc_est = (vel_n - prev_vel_n) / dt_ctrl if i > 0 else np.zeros(3)
        acc_est = np.clip(acc_est, -15.0, 15.0)
        prev_vel_n = vel_n.copy()

        # MPC
        if i % MPC_INTERVAL == 0:
            if has_los:
                mpc_setpoint = mpc.solve(trk_pos, trk_vel, pos_est, vel_est, acc_est)
            else:
                sp = los.spiral_search_offset(t)
                mpc_setpoint = mpc.solve(trk_pos, trk_vel, pos_est + sp,
                                          vel_est, acc_est * 0.5)
            mpc_setpoint[2] = max(mpc_setpoint[2], 0.15)

        action[1, :], _, _ = ctrl_tracker.computeControlFromState(
            control_timestep=env.CTRL_TIMESTEP, state=trk_s,
            target_pos=mpc_setpoint)

        # Camera + ArUco detection
        if i % S_CAM_INTERVAL == 0:
            rgb, dep, seg = capture_scaled_camera(trk_pos, trk_quat, PYB_CLIENT)
            if rgb is not None:
                frame_num += 1
                found = aruco.detect(rgb)
                if found: aruco_count += 1

                rgb_bgr = cv2.cvtColor(rgb[:, :, :3], cv2.COLOR_RGB2BGR)
                rgb_bgr = aruco.annotate_frame(rgb_bgr)
                dep_norm = ((dep - dep.min()) / max(dep.max()-dep.min(), 1e-6) * 255).astype(np.uint8)
                dep_color = cv2.applyColorMap(dep_norm, cv2.COLORMAP_MAGMA)

                panel = np.hstack([rgb_bgr, dep_color])
                cv2.putText(panel, "RGB + ArUco", (10, 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1)
                cv2.putText(panel, "Depth", (S_CAM_WIDTH+10, 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1)
                dist = np.linalg.norm(tgt_pos - trk_pos)
                st = f"t={t:.1f}s d={dist:.1f}m LOS:{'Y' if has_los else 'N'} "
                st += f"ARUCO:{'LOCKED' if found else 'SEARCH'}"
                if aruco.est_range > 0: st += f" rng={aruco.est_range:.1f}m"
                cv2.putText(panel, st, (10, S_CAM_HEIGHT-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0,255,0), 1)
                cv2.imshow("ArUco Tracker", panel)
                cv2.waitKey(1)

        telem.log(t, tgt_pos, trk_pos, tgt_vel, trk_vel, mpc_setpoint)

        if GUI and i % 10 == 0:
            tracker_label = p.addUserDebugText(
                "TRACKER", trk_pos + [0,0,0.15], [0,0.4,1], 1.5,
                replaceItemUniqueId=tracker_label, physicsClientId=PYB_CLIENT)
            target_label = p.addUserDebugText(
                "TARGET [ArUco]", tgt_pos + [0,0,0.15], [1,0,0], 1.5,
                replaceItemUniqueId=target_label, physicsClientId=PYB_CLIENT)

        if i % (CTRL_FREQ_HZ * 2) == 0 and i > 0:
            dist = np.linalg.norm(tgt_pos - trk_pos)
            ekf_e = np.linalg.norm(tgt_pos - pos_est)
            rate = aruco_count / max(frame_num, 1) * 100
            print(f"  t={t:5.1f}s | dist={dist:.2f}m | EKF={ekf_e:.3f}m | "
                  f"MPC={mpc.avg_solve_ms:.1f}ms | "
                  f"ArUco:{'Y' if aruco.detected else 'N'} ({rate:.0f}%) | "
                  f"frames={frame_num}")

        if GUI: sync(i, START, env.CTRL_TIMESTEP)

    cv2.destroyAllWindows(); env.close()
    rate = aruco_count / max(frame_num, 1) * 100
    print(f"\n[RESULTS] ArUco: {aruco_count}/{frame_num} ({rate:.1f}%)")
    telem.plot(save_dir, frames_dir)

if __name__ == "__main__":
    main()
