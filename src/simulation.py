import math
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Must come before pyplot on macOS so FuncAnimation renders every frame
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Circle

# =========================================================
# 1. EXACT PARAMETERS FROM YOUR CONTROLLER
# =========================================================
G_CM_S2 = 981.0
HOLLOW_FACTOR = 3.0 / 5.0       # Hollow ping-pong ball: (3/5) * g * sin(theta)
DT = 0.04                       # 25 Hz step (exact 40 ms GIF frame delay)
T_MAX = 2.6                     # Seconds per loop
PLATE_RADIUS_CM = 7.0           # r_plat = 0.070 m
MAX_TILT_DEG = 4.0              # MAX_TILT_DEG = 4.0
DEADBAND_CM = 0.4               # DEADBAND_CM = 0.4
START_POS_CM = (-5.5, -2.2)     # 2D starting position on the plate

NAVY = "#253240"
ORANGE = "#D96B16"
TEAL = "#0F766E"


def run_2d_simulation(kp, ki, kd, use_filters_and_deadband=True):
    steps = int(T_MAX / DT) + 1
    t_hist = np.linspace(0.0, T_MAX, steps)
    pos_hist = np.zeros((steps, 2))
    tilt_hist = np.zeros((steps, 2))

    x, y = START_POS_CM
    vx, vy = 0.0, 0.0
    delayed_x, delayed_y = x, y

    smooth_x, smooth_y = x, y
    prev_sx, prev_sy = x, y
    vfilt_x, vfilt_y = 0.0, 0.0
    int_x, int_y = 0.0, 0.0

    for i in range(steps):
        pos_hist[i] = [x, y]

        meas_x, meas_y = delayed_x, delayed_y
        delayed_x, delayed_y = x, y

        if use_filters_and_deadband:
            smooth_x = 0.85 * meas_x + 0.15 * smooth_x
            smooth_y = 0.85 * meas_y + 0.15 * smooth_y
        else:
            smooth_x, smooth_y = meas_x, meas_y

        err_x = 0.0 - smooth_x
        err_y = 0.0 - smooth_y

        raw_vx = 0.0 if i == 0 else (smooth_x - prev_sx) / DT
        raw_vy = 0.0 if i == 0 else (smooth_y - prev_sy) / DT
        prev_sx, prev_sy = smooth_x, smooth_y

        if use_filters_and_deadband:
            vfilt_x = 0.8 * raw_vx + 0.2 * vfilt_x
            vfilt_y = 0.8 * raw_vy + 0.2 * vfilt_y
        else:
            vfilt_x, vfilt_y = raw_vx, raw_vy

        dist = math.hypot(err_x, err_y)
        speed = math.hypot(vfilt_x, vfilt_y)

        if use_filters_and_deadband and dist < DEADBAND_CM and speed < 0.8:
            int_x = int_y = 0.0
            tx_deg = ty_deg = 0.0
        else:
            if use_filters_and_deadband and dist < DEADBAND_CM * 2.0:
                scale = max(0.0, (dist - DEADBAND_CM) / DEADBAND_CM)
                err_x *= scale
                err_y *= scale
                if speed < 0.8:
                    vfilt_x = vfilt_y = 0.0

            int_x = np.clip(int_x + err_x * DT, -15.0, 15.0)
            int_y = np.clip(int_y + err_y * DT, -15.0, 15.0)
            tx_deg = float(np.clip(kp * err_x + ki * int_x - kd * vfilt_x, -MAX_TILT_DEG, MAX_TILT_DEG))
            ty_deg = float(np.clip(kp * err_y + ki * int_y - kd * vfilt_y, -MAX_TILT_DEG, MAX_TILT_DEG))

        tilt_hist[i] = [tx_deg, ty_deg]

        ax = HOLLOW_FACTOR * G_CM_S2 * math.sin(math.radians(tx_deg))
        ay = HOLLOW_FACTOR * G_CM_S2 * math.sin(math.radians(ty_deg))
        for _ in range(10):
            vx += ax * (DT / 10.0)
            vy += ay * (DT / 10.0)
            x += vx * (DT / 10.0)
            y += vy * (DT / 10.0)

    return t_hist, pos_hist, tilt_hist


t, pos_late, tilt_late = run_2d_simulation(kp=0.6, ki=0.0, kd=0.04, use_filters_and_deadband=False)
_, pos_damped, tilt_damped = run_2d_simulation(kp=0.6, ki=0.1, kd=0.6, use_filters_and_deadband=True)

# =========================================================
# 2. BUILD SIDE-BY-SIDE ANIMATION (GIF)
# =========================================================
fig = plt.figure(figsize=(8.6, 5.4), dpi=150)
fig.patch.set_facecolor("white")
gs = fig.add_gridspec(2, 2, height_ratios=[1.45, 1.0], hspace=0.35, wspace=0.22)

ax_left = fig.add_subplot(gs[0, 0])
ax_right = fig.add_subplot(gs[0, 1])
ax_err = fig.add_subplot(gs[1, :])

for ax, title, accent in [
    (ax_left, "Before: Position-Led (Late Braking)", ORANGE),
    (ax_right, "After: Velocity-Damped (Early Counter-Tilt)", NAVY),
]:
    ax.set_aspect("equal")
    ax.set_xlim(-8.2, 8.2)
    ax.set_ylim(-8.2, 8.2)
    ax.axis("off")
    ax.set_title(title, fontsize=10.5, fontweight="bold", color=accent, pad=6)
    ax.add_patch(Circle((0, 0), PLATE_RADIUS_CM, facecolor="#F8FAFC", edgecolor="#94A3B8", lw=1.8))
    ax.add_patch(Circle((0, 0), DEADBAND_CM, facecolor="#E2E8F0", edgecolor="#64748B", lw=1.0, ls="--"))
    ax.plot(0, 0, "+", color="#475569", markersize=7, markeredgewidth=1.3)

trail_l, = ax_left.plot([], [], "--", color=ORANGE, lw=1.5, alpha=0.75)
trail_r, = ax_right.plot([], [], "-", color=NAVY, lw=1.8, alpha=0.8)
ball_l = Circle(START_POS_CM, 0.55, facecolor=ORANGE, edgecolor="white", lw=1.2, zorder=5)
ball_r = Circle(START_POS_CM, 0.55, facecolor=ORANGE, edgecolor=NAVY, lw=1.5, zorder=5)
ax_left.add_patch(ball_l)
ax_right.add_patch(ball_r)

quiv_l = ax_left.quiver([START_POS_CM[0]], [START_POS_CM[1]], [0], [0], color=ORANGE, scale=10, width=0.014, zorder=6)
quiv_r = ax_right.quiver([START_POS_CM[0]], [START_POS_CM[1]], [0], [0], color=TEAL, scale=10, width=0.014, zorder=6)
status_l = ax_left.text(0, -7.8, "", ha="center", fontsize=8.5, color="#334155", fontweight="bold")
status_r = ax_right.text(0, -7.8, "", ha="center", fontsize=8.5, color="#334155", fontweight="bold")

dist_late = np.hypot(pos_late[:, 0], pos_late[:, 1])
dist_damped = np.hypot(pos_damped[:, 0], pos_damped[:, 1])

ax_err.axhspan(0, DEADBAND_CM, color="#E2E8F0", alpha=0.8, label="0.4 cm Deadband")
ax_err.plot(t, dist_late, "--", color=ORANGE, lw=1.8, alpha=0.35)
ax_err.plot(t, dist_damped, "-", color=NAVY, lw=1.8, alpha=0.35)
line_l, = ax_err.plot([], [], "--", color=ORANGE, lw=2.2, label="Before (Overshoots Center)")
line_r, = ax_err.plot([], [], "-", color=NAVY, lw=2.4, label="After (Counter-Tilts & Settles)")

ax_err.set_xlim(0, T_MAX)
ax_err.set_ylim(0, 6.8)
ax_err.set_xlabel("Time (s)", fontsize=9.5, fontweight="bold", color="#1E293B")
ax_err.set_ylabel("Distance to Target (cm)", fontsize=9.5, fontweight="bold", color="#1E293B")
ax_err.grid(True, color="#E2E8F0", lw=0.8)
ax_err.spines["top"].set_visible(False)
ax_err.spines["right"].set_visible(False)
ax_err.legend(loc="upper right", fontsize=8.2, frameon=True, facecolor="white")


def update(frame):
    trail_l.set_data(pos_late[: frame + 1, 0], pos_late[: frame + 1, 1])
    trail_r.set_data(pos_damped[: frame + 1, 0], pos_damped[: frame + 1, 1])

    bx_l, by_l = pos_late[frame]
    bx_r, by_r = pos_damped[frame]
    ball_l.center = (bx_l, by_l)
    ball_r.center = (bx_r, by_r)

    quiv_l.set_offsets([[bx_l, by_l]])
    quiv_l.set_UVC([tilt_late[frame, 0]], [tilt_late[frame, 1]])

    quiv_r.set_offsets([[bx_r, by_r]])
    quiv_r.set_UVC([tilt_damped[frame, 0]], [tilt_damped[frame, 1]])

    status_l.set_text(f"t = {t[frame]:.2f}s | err = {dist_late[frame]:.1f} cm")
    status_r.set_text(f"t = {t[frame]:.2f}s | err = {dist_damped[frame]:.1f} cm")

    line_l.set_data(t[: frame + 1], dist_late[: frame + 1])
    line_r.set_data(t[: frame + 1], dist_damped[: frame + 1])

    fig.canvas.draw()
    return trail_l, trail_r, ball_l, ball_r, quiv_l, quiv_r, status_l, status_r, line_l, line_r


anim = FuncAnimation(fig, update, frames=len(t), interval=40, blit=False)
anim.save("plate_sim_comparison.gif", writer=PillowWriter(fps=25))
print("Saved plate_sim_comparison.gif")