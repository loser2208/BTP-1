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
CAM_CAPTURE_HZ = 4          # capture frames at 4 Hz (every 12 ctrl steps)
CAM_CAPTURE_INTERVAL = CTRL_FREQ_HZ // CAM_CAPTURE_HZ
CAM_WIDTH  = 320
CAM_HEIGHT = 240

INIT_XYZS = np.array([
    [0.0,  0.0, 0.5],    # Drone 0 = TARGET
    [2.0,  0.0, 0.5],    # Drone 1 = TRACKER
])
INIT_RPYS = np.zeros((2, 3))

# =============================================================================
#  Target Trajectory — Figure-8 (Lissajous)
# =============================================================================
class TargetTrajectory:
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

# =============================================================================
#  MPC Controller  (CasADi / IPOPT)
# =============================================================================
class MPCTracker:
    """
    MPC that plans the ABSOLUTE position trajectory for the tracker drone.
    Minimises (tracker_pos - target_pos)^2 + control effort.
    Returns the optimal look-ahead position as the PID setpoint.
    """

    N   = 15
    DT  = 1.0 / MPC_HZ
    A_MAX = 8.0

    def __init__(self):
        opti = ca.Opti()
        X  = opti.variable(6, self.N + 1)
        U  = opti.variable(3, self.N)
        x0 = opti.parameter(6)
        ref = opti.parameter(3)

        Q_pos = 200.0; Q_vel = 2.0; R_u = 0.3
        Q  = np.diag([Q_pos]*3 + [Q_vel]*3)
        R  = np.diag([R_u]*3)
        Qf = Q * 4.0

        cost = 0; dt = self.DT
        for k in range(self.N):
            err = ca.vertcat(X[0:3, k] - ref, X[3:6, k])
            uk  = U[:, k]
            cost += ca.mtimes([err.T, Q, err]) + ca.mtimes([uk.T, R, uk])
            opti.subject_to(X[0:3, k+1] == X[0:3, k] + X[3:6, k]*dt + 0.5*uk*dt**2)
            opti.subject_to(X[3:6, k+1] == X[3:6, k] + uk*dt)

        err_f = ca.vertcat(X[0:3, self.N] - ref, X[3:6, self.N])
        cost += ca.mtimes([err_f.T, Qf, err_f])
        opti.minimize(cost)

        opti.subject_to(X[:, 0] == x0)
        for k in range(self.N):
            for j in range(3):
                opti.subject_to(opti.bounded(-self.A_MAX, U[j, k], self.A_MAX))

        opti.solver("ipopt", {"expand": True}, {
            "max_iter": 80, "print_level": 0, "sb": "yes",
            "print_timing_statistics": "no",
            "acceptable_tol": 1e-4, "acceptable_obj_change_tol": 1e-4,
        })

        self._opti = opti
        self._X = X; self._U = U; self._x0 = x0; self._ref = ref
        self._prev_X = None; self._prev_U = None

    def solve(self, trk_pos, trk_vel, tgt_pos):
        x0 = np.concatenate([trk_pos, trk_vel])
        self._opti.set_value(self._x0, x0)
        self._opti.set_value(self._ref, tgt_pos)

        if self._prev_X is not None:
            Xi = np.zeros((6, self.N+1))
            Xi[:, :-1] = self._prev_X[:, 1:]; Xi[:, -1] = self._prev_X[:, -1]
            Ui = np.zeros((3, self.N))
            Ui[:, :-1] = self._prev_U[:, 1:]; Ui[:, -1] = self._prev_U[:, -1]
            self._opti.set_initial(self._X, Xi)
            self._opti.set_initial(self._U, Ui)
        else:
            for k in range(self.N + 1):
                alpha = k / self.N
                interp = trk_pos * (1 - alpha) + tgt_pos * alpha
                self._opti.set_initial(self._X[0:3, k], interp)
                self._opti.set_initial(self._X[3:6, k], trk_vel * (1 - alpha))
            self._opti.set_initial(self._U, 0.0)

        try:
            with open(os.devnull, 'w') as devnull:
                old = sys.stdout; sys.stdout = devnull
                sol = self._opti.solve()
                sys.stdout = old
            self._prev_X = np.array(sol.value(self._X))
            self._prev_U = np.array(sol.value(self._U))
            look_ahead = min(2, self.N)
            return np.array(self._prev_X[0:3, look_ahead]).flatten()
        except RuntimeError:
            sys.stdout = sys.__stdout__
            return tgt_pos.copy()

# =============================================================================
#  Obstacle Spawner
# =============================================================================
def add_obstacles(pyb_client):
    """Add trees and buildings around the flight area."""
    base_path = pkg_resources.resource_filename('gym_pybullet_drones', 'assets')
    tree_urdf     = os.path.join(base_path, "simple_tree.urdf")
    building_urdf = os.path.join(base_path, "simple_building.urdf")
    obstacle_ids = []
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
        print(f"[INFO] Loaded {len(building_positions)} buildings")

    return obstacle_ids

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
    obstacle_ids = add_obstacles(PYB_CLIENT)

    # Camera for overview
    p.resetDebugVisualizerCamera(
        cameraDistance=5.0, cameraYaw=30, cameraPitch=-35,
        cameraTargetPosition=[0, 0, 0.5], physicsClientId=PYB_CLIENT,
    )

    # PID controllers
    ctrl_target  = DSLPIDControl(drone_model=DRONE)
    ctrl_tracker = DSLPIDControl(drone_model=DRONE)

    # MPC planner
    mpc = MPCTracker()
    traj = TargetTrajectory(amp_x=1.5, amp_y=1.0, period=10.0, alt=1.0)
    telem = Telemetry()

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

    for i in range(total_steps):
        t = i / CTRL_FREQ_HZ

        # ── Step environment ──────────────────────────────────────────
        obs, _, _, _, _ = env.step(action)
        tgt_state = obs[0]; trk_state = obs[1]
        tgt_pos = tgt_state[0:3];  trk_pos = trk_state[0:3]
        tgt_vel = tgt_state[10:13]; trk_vel = trk_state[10:13]
        trk_quat = trk_state[3:7]

        # ── Target: follow figure-8 ───────────────────────────────────
        des_tgt_pos = traj.pos(t)
        action[0, :], _, _ = ctrl_target.computeControlFromState(
            control_timestep=env.CTRL_TIMESTEP, state=tgt_state,
            target_pos=des_tgt_pos, target_vel=traj.vel(t),
        )

        # ── MPC: solve for optimal tracker trajectory ─────────────────
        if i % MPC_INTERVAL == 0:
            mpc_setpoint = mpc.solve(trk_pos, trk_vel, tgt_pos)
            mpc_setpoint[2] = max(mpc_setpoint[2], 0.15)

        # ── Tracker PID ───────────────────────────────────────────────
        action[1, :], _, _ = ctrl_tracker.computeControlFromState(
            control_timestep=env.CTRL_TIMESTEP, state=trk_state,
            target_pos=mpc_setpoint,
        )

        # ── Onboard camera capture (tracker's body-frame camera) ──────
        if i % CAM_CAPTURE_INTERVAL == 0:
            rgb, dep, seg = capture_drone_camera(
                trk_pos, trk_quat, PYB_CLIENT)
            if rgb is not None:
                save_frame(rgb, dep, seg, frames_dir, frame_num)
                frame_num += 1

                # ── Live OpenCV display ───────────────────────────────
                # RGB (convert RGBA→BGR for OpenCV)
                rgb_bgr = cv2.cvtColor(rgb[:, :, :3], cv2.COLOR_RGB2BGR)
                # Depth (normalised + colormapped)
                dep_norm = ((dep - dep.min()) / max(dep.max() - dep.min(), 1e-6) * 255).astype(np.uint8)
                dep_color = cv2.applyColorMap(dep_norm, cv2.COLORMAP_MAGMA)
                # Segmentation (color-coded)
                seg_color = colorize_seg(seg)
                seg_bgr = cv2.cvtColor(seg_color, cv2.COLOR_RGB2BGR)

                # Stack side by side: RGB | Depth | Segmentation
                panel = np.hstack([rgb_bgr, dep_color, seg_bgr])
                # Add labels
                cv2.putText(panel, "RGB (Onboard)", (10, 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
                cv2.putText(panel, "Depth", (CAM_WIDTH + 10, 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
                cv2.putText(panel, "Segmentation", (2*CAM_WIDTH + 10, 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
                cv2.putText(panel, f"t={t:.1f}s  dist={np.linalg.norm(tgt_pos-trk_pos):.2f}m",
                            (10, CAM_HEIGHT - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)
                cv2.imshow("Tracker Onboard Camera", panel)
                cv2.waitKey(1)

        # ── Telemetry ─────────────────────────────────────────────────
        telem.log(t, tgt_pos, trk_pos, tgt_vel, trk_vel, mpc_setpoint)

        # ── Debug labels ──────────────────────────────────────────────
        if GUI and i % 10 == 0:
            tracker_label_id = p.addUserDebugText(
                "TRACKER", trk_pos + [0, 0, 0.15],
                textColorRGB=[0, 0.4, 1], textSize=1.5,
                replaceItemUniqueId=tracker_label_id,
                physicsClientId=PYB_CLIENT)
            target_label_id = p.addUserDebugText(
                "TARGET", tgt_pos + [0, 0, 0.15],
                textColorRGB=[1, 0, 0], textSize=1.5,
                replaceItemUniqueId=target_label_id,
                physicsClientId=PYB_CLIENT)

        # ── Heartbeat ─────────────────────────────────────────────────
        if i % (CTRL_FREQ_HZ * 2) == 0 and i > 0:
            dist = np.linalg.norm(tgt_pos - trk_pos)
            print(f"  t={t:5.1f}s | dist={dist:.3f}m | "
                  f"frames_saved={frame_num}")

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
