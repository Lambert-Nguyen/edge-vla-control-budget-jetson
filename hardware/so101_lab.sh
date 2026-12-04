#!/usr/bin/env bash
# One SO-101 lab session on the Jetson: check the hardware, calibrate,
# teleoperate, record demos, and let a SmolVLA policy drive the follower.
#
#   bash hardware/so101_lab.sh check                    # env, model cache, serial ports, cameras
#   bash hardware/so101_lab.sh ports                    # which /dev/ttyACM* is which arm
#   bash hardware/so101_lab.sh motors follower          # or leader: do all 6 servos answer? read-only
#   bash hardware/so101_lab.sh calibrate follower       # or leader
#   bash hardware/so101_lab.sh teleop                   # leader drives follower, no cameras
#   bash hardware/so101_lab.sh preview [DEVICE]         # live view of one camera, to aim it (default CAM1)
#   bash hardware/so101_lab.sh record NAME [EPISODES]   # teleop demos with cameras, saved on the board
#   bash hardware/so101_lab.sh policy NAME [POLICY]     # SmolVLA drives the follower for one episode
#   bash hardware/so101_lab.sh rest-pose                # save the follower's rest pose in its safety config
#
# Settings are environment variables, so the script itself never needs editing:
#
#   FOLLOWER_PORT  follower serial port (default /dev/ttyACM0)
#   LEADER_PORT    leader serial port (default /dev/ttyACM1)
#   FOLLOWER_ID    calibration name of the follower (default lab_follower)
#   LEADER_ID      calibration name of the leader (default lab_leader)
#   CAM1           front camera: the Logitech Brio 4K on its stand. Needed for record and policy
#   CAM2           wrist camera: the innomaker USB 3.0 module on the follower. Optional. Without
#                  it the policy sees camera1 only
#                  Both are /dev/v4l/by-id/...-video-index0 paths, listed by `check`. Plug each
#                  camera straight into a USB 3 port on the Jetson, not a hub: `check` should
#                  show 5000M for it, not 480M
#   CAM_W, CAM_H, CAM_FPS   camera mode (default 640x480 at 30)
#   CAM1_W, CAM1_H size of CAM1 only (default CAM_W x CAM_H). The Brio crops 640x480
#                  from its 16:9 sensor. 640x360 is 16:9 and shows about a third more
#                  width. The Brio has no 60 fps mode at 640x360, so also set CAM1_FPS=30
#   CAM1_FPS       frame rate of CAM1 only (default 60, in MJPG). Our Brio gives about 88%
#                  of the rate it is set to: about 26 fps when set to 30, and about 54 when
#                  set to 60. At 60 a new frame is always ready for each 30 Hz step. Set
#                  CAM1_FPS=30 for a camera that cannot do 60
#   FPS            control rate for demos and policy runs (default 30, the team's control
#                  rate). Demos and the policy that learns from them must share it
#   TASK           the instruction, the same for every demo and for the policy
#   EPISODE_S      seconds per episode (default 20), RESET_S between them (default 10)
#   MAX_STEP       largest joint move per step when a policy drives, in degrees (default 3)
#   POLICY_EPISODES  attempts in one policy run (default 1). The policy starts fresh each time
#   POLICY_RESET_S   seconds between attempts to put the scene back (default 5). The arm
#                  holds its pose during this time, because no actions are sent
#   SAFETY         safety config of the follower (default configs/safety/FOLLOWER_ID.yaml).
#                  A policy drives the arm only through the safety layer, the robot type
#                  so101_safe_follower. MAX_STEP overrides its max_step_deg. Install the layer
#                  once: pip install -e hardware/lerobot_robot_so101_safe (in the CUDA venv)
#   RESUME=1       add episodes to an existing dataset instead of refusing the NAME
#   STEPS          denoising steps for the policy (default: the checkpoint's, 10). On this board
#                  each step costs about 90 ms, and the arm pauses while a chunk is computed,
#                  so STEPS=5 roughly halves the pause (1.1 s to 0.7 s with two cameras)
#
# Example:
#   CAM1=/dev/v4l/by-id/usb-046d_Logitech_BRIO_<serial>-video-index0 \
#   CAM2=/dev/v4l/by-id/usb-<wrist camera>-video-index0 \
#   TASK="Put the red cube in the box." bash hardware/so101_lab.sh record cube_box 50
#
# Cameras are named camera1 and camera2 because those are the keys lerobot/smolvla_base
# expects, so demos, fine-tuning and the policy all use the same keys. In its training
# data camera1 is a top view and camera2 a wrist view, so CAM1 is the front camera and
# CAM2 the wrist camera. Datasets stay on the board under ~/.cache/huggingface/lerobot/local/
# and are never uploaded. The policy runs offline from the local model cache.
#
# The Logitech Brio 4K as the front camera:
#   - Put it high on its stand, looking down at the table, and mark where the stand sits.
#     The view must be the same for the demos and for every policy run.
#   - It shows up as four devices. Use the -video-index0 one, which is the color stream.
#     If two Brios are connected, the serial number in the path tells them apart.
#   - Turn off its autofocus, auto exposure and auto white balance before recording, or
#     the picture changes from one episode to the next. The settings last until the camera
#     is unplugged, so set them again after a replug. This needs v4l-utils
#     (sudo apt install v4l-utils). Turn the automatic modes off first, then set values:
#       v4l2-ctl -d "$CAM1" -c focus_automatic_continuous=0 -c auto_exposure=1 -c white_balance_automatic=0
#       v4l2-ctl -d "$CAM1" -c focus_absolute=30 -c exposure_time_absolute=160 -c gain=80 -c white_balance_temperature=6000
#     These are the values for our desk lamp setup (Nov 20). With 4000 K and no gain the
#     picture was dark and blue. Use more gain, not more exposure, to make it brighter. Adjust them while `preview` runs, and keep exposure_time_absolute
#     at 166 or less (in 100 us units, so 16.6 ms), or the camera cannot reach 60 fps.
#     `v4l2-ctl -d "$CAM1" -L` lists every control with its range.

set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="$HOME/lerobot-py310-cuda"
BIN="$VENV/bin"
export PYTHONNOUSERSITE=1
export LD_LIBRARY_PATH="$VENV/cudss-lib:${LD_LIBRARY_PATH:-}"
# Everything needed is cached, so never wait on a lab network. HF_HUB_OFFLINE=0 to override.
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"

FOLLOWER_PORT="${FOLLOWER_PORT:-/dev/ttyACM0}"
LEADER_PORT="${LEADER_PORT:-/dev/ttyACM1}"
FOLLOWER_ID="${FOLLOWER_ID:-lab_follower}"
LEADER_ID="${LEADER_ID:-lab_leader}"
CAM_W="${CAM_W:-640}"
CAM_H="${CAM_H:-480}"
CAM_FPS="${CAM_FPS:-30}"
CAM1_W="${CAM1_W:-$CAM_W}"
CAM1_H="${CAM1_H:-$CAM_H}"
CAM1_FPS="${CAM1_FPS:-60}"
FPS="${FPS:-30}"
TASK="${TASK:-Pick up the cube and put it in the box.}"
EPISODE_S="${EPISODE_S:-20}"
RESET_S="${RESET_S:-10}"
MAX_STEP="${MAX_STEP:-3}"
POLICY_EPISODES="${POLICY_EPISODES:-1}"
POLICY_RESET_S="${POLICY_RESET_S:-5}"
STEPS="${STEPS:-}"
DATA="$HOME/.cache/huggingface/lerobot/local"
SAFETY="${SAFETY:-$REPO/configs/safety/$FOLLOWER_ID.yaml}"

say() { printf '%s\n' "$*"; }
die() { say "$*"; exit 1; }
quiet() { grep -v -i -E "scipy|warnings.warn" || true; }  # drop a harmless numpy/scipy warning

follower=(--robot.type=so101_follower --robot.port="$FOLLOWER_PORT" --robot.id="$FOLLOWER_ID")
leader=(--teleop.type=so101_leader --teleop.port="$LEADER_PORT" --teleop.id="$LEADER_ID")

cameras() {  # the --robot.cameras argument, from CAM1 and CAM2
  [ -n "${CAM1:-}" ] || die "Set CAM1 to a camera, e.g. CAM1=/dev/v4l/by-id/...-video-index0. See: $0 check"
  # MJPG, because the Brio sends 640x480 above 30 fps only in MJPG.
  # warmup_s 3, because the Brio takes about 1.15 s to send its first frame.
  # lerobot waits only 1 s by default, so connect() fails.
  local spec="camera1: {type: opencv, index_or_path: $CAM1, width: $CAM1_W, height: $CAM1_H, fps: $CAM1_FPS, fourcc: MJPG, warmup_s: 3}"
  if [ -n "${CAM2:-}" ]; then
    spec="$spec, camera2: {type: opencv, index_or_path: $CAM2, width: $CAM_W, height: $CAM_H, fps: $CAM_FPS}"
  fi
  printf '%s' "--robot.cameras={$spec}"
}

can_open() {  # serial port exists and this user may open it
  [ -e "$1" ] || { say "   $1: not present. Is the arm's USB plugged in? Try: $0 ports"; return 1; }
  [ -r "$1" ] && [ -w "$1" ] && return 0
  say "   $1: permission denied. Needs one of (sudo):"
  say "      sudo usermod -aG dialout $USER    # permanent, then log out and back in"
  say "      sudo chmod 666 $1             # until the arm is unplugged"
  return 1
}

fresh() {  # refuse to overwrite an earlier dataset
  [ ! -e "$DATA/$1" ] || die "$DATA/$1 already exists. Pick another NAME, or RESUME=1 to add to it."
}

limp_warning() {
  say "When this stops (time up or Ctrl-C), the follower's motors switch off and the arm drops."
  say "Hold the follower, or rest it on the table, before it ends."
}

case "${1:-}" in
  check)
    say "== python env"
    "$BIN/python" - <<'PYEOF' 2>&1 | quiet
import torch, lerobot, transformers
from huggingface_hub import snapshot_download
print(f"   torch {torch.__version__}, cuda {torch.cuda.is_available()}, lerobot {lerobot.__version__}, transformers {transformers.__version__}")
for repo in ["lerobot/smolvla_base", "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"]:
    try:
        snapshot_download(repo, local_files_only=True, ignore_patterns=["onnx/*", "*.gif", "*.ipynb"])
        print(f"   cached: {repo}")
    except Exception as e:
        print(f"   NOT CACHED: {repo} ({type(e).__name__}). Run hardware/hello_smolvla.py once with a network.")
PYEOF
    say "== serial ports"
    ports_found="$(ls /dev/ttyACM* /dev/ttyUSB* 2>/dev/null || true)"
    if [ -n "$ports_found" ]; then printf '%s\n' "$ports_found" | sed 's/^/   /'; else say "   none. Plug in the arm's USB cable."; fi
    if [ -d /dev/serial/by-id ]; then
      for link in /dev/serial/by-id/*; do say "   $link -> $(readlink -f "$link")"; done
    fi
    id -nG | grep -qw dialout && say "   $USER is in dialout" || say "   $USER is NOT in dialout"
    for p in "$FOLLOWER_PORT" "$LEADER_PORT"; do can_open "$p" && say "   $p: OK" || true; done
    say "== cameras (CAM1 = front camera, the Brio; CAM2 = wrist camera)"
    found_cam=0
    for cam in /dev/v4l/by-id/*-video-index0; do
      [ -e "$cam" ] || continue
      found_cam=1
      node="$(basename "$(readlink -f "$cam")")"
      speed="$(cat "/sys/class/video4linux/$node/device/../speed" 2>/dev/null || echo '?')"
      case "$speed" in
        5000|10000|20000) note="USB 3, good" ;;
        480) note="USB 2: use one of the board's own ports, or the camera or cable is USB 2" ;;
        *) note="unknown speed" ;;
      esac
      say "   $cam"
      say "      ${speed}M, $note"
    done
    [ "$found_cam" -eq 1 ] || say "   none"
    say "   Use project cameras only. A monitor with a built-in webcam shows up here too, and"
    say "   two Brios differ only in the serial number in the path."
    say "== board"
    say "   $(nvpmodel -q 2>/dev/null | head -1), $(awk '/MemAvailable/ {printf "%.1f GiB RAM free", $2/1048576}' /proc/meminfo)"
    ;;
  ports)
    "$BIN/lerobot-find-port"
    ;;
  motors)
    case "${2:-}" in
      follower) port="$FOLLOWER_PORT" ;;
      leader) port="$LEADER_PORT" ;;
      *) die "usage: $0 motors follower|leader" ;;
    esac
    can_open "$port" || exit 1
    # Read-only: pings the bus and reads a few registers. Writes nothing, moves nothing,
    # and needs no calibration.
    "$BIN/python" - "$port" <<'PYEOF' 2>&1 | quiet
import sys
from lerobot.motors import Motor, MotorNormMode
from lerobot.motors.feetech import FeetechMotorsBus

port = sys.argv[1]
names = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
bus = FeetechMotorsBus(port, {n: Motor(i, "sts3215", MotorNormMode.RANGE_M100_100)
                              for i, n in enumerate(names, start=1)})
bus.connect(handshake=False)
found = bus.broadcast_ping(num_retry=2) or {}
print(f"   {port}")
if not found:
    print("   No servo answers. Check, in order:")
    print("   - the arm's power supply is plugged into the wall and into the driver board. USB alone does not power the servos")
    print("   - the 3-wire cable from the driver board to the first servo is seated")
    print("   - on a Waveshare driver board, both jumpers sit on B (USB)")
    bus.disconnect(disable_torque=False)
    sys.exit(1)
volts = []
for i, name in enumerate(names, start=1):
    if i not in found:
        print(f"   ID {i} {name:<14} MISSING")
        continue
    try:
        pos = bus.read("Present_Position", name, normalize=False, num_retry=2)
        volt = bus.read("Present_Voltage", name, normalize=False, num_retry=2) / 10
        temp = bus.read("Present_Temperature", name, normalize=False, num_retry=2)
        torque = bus.read("Torque_Enable", name, normalize=False, num_retry=2)
    except Exception as e:
        print(f"   ID {i} {name:<14} answers, but a read failed: {e}")
        continue
    volts.append(volt)
    kind = "STS3215" if found[i] == 777 else f"model {found[i]}, NOT an STS3215"
    print(f"   ID {i} {name:<14} {kind}   position {pos:4d} of 4095   {volt:4.1f} V   {temp:2d} C   "
          f"torque {'on' if torque else 'off'}")
extra = sorted(set(found) - set(range(1, 7)))
if extra:
    print(f"   unexpected IDs on the bus: {extra}")
n = sum(1 for i in range(1, 7) if i in found)
print(f"   {n} of 6 servos answer")
if n < 6:
    print("   The servos are chained one to the next. Check the cable going into the first MISSING one.")
if volts:
    v = max(volts)
    if v < 4.5:
        msg = "too low. The supply is off, too weak, or not plugged into the driver board"
    elif v < 9:
        msg = "a 5 V class supply. Right for 7.4 V servos, wrong for 12 V servos"
    else:
        msg = "a 12 V supply. Right only if the servo labels say 12 V"
    print(f"   supply about {v:.1f} V: {msg}")
bus.disconnect(disable_torque=False)
sys.exit(0 if n == 6 else 1)
PYEOF
    ;;
  calibrate)
    case "${2:-}" in
      follower) can_open "$FOLLOWER_PORT" || exit 1; "$BIN/lerobot-calibrate" "${follower[@]}" ;;
      leader) can_open "$LEADER_PORT" || exit 1
              "$BIN/lerobot-calibrate" --teleop.type=so101_leader --teleop.port="$LEADER_PORT" --teleop.id="$LEADER_ID" ;;
      *) die "usage: $0 calibrate follower|leader" ;;
    esac
    ;;
  teleop)
    can_open "$FOLLOWER_PORT" && can_open "$LEADER_PORT" || exit 1
    limp_warning
    "$BIN/lerobot-teleoperate" "${follower[@]}" "${leader[@]}"
    ;;
  preview)
    dev="${2:-${CAM1:-}}"
    [ -n "$dev" ] || die "usage: $0 preview DEVICE, or set CAM1. Devices: $0 check"
    say "Live view of $dev. Close the window or press Ctrl-C to stop."
    gst-launch-1.0 -q v4l2src device="$dev" ! decodebin ! videoconvert ! autovideosink sync=false
    ;;
  record)
    name="${2:?usage: $0 record NAME [EPISODES]}"
    resume=()
    if [ "${RESUME:-0}" = 1 ]; then resume=(--resume=true); else fresh "$name"; fi
    can_open "$FOLLOWER_PORT" && can_open "$LEADER_PORT" || exit 1
    say "Recording ${3:-10} episodes of ${EPISODE_S}s: \"$TASK\""
    say "Right arrow ends an episode early, left arrow redoes it, Esc stops. Saving takes about half a minute."
    limp_warning
    "$BIN/lerobot-record" "${follower[@]}" "$(cameras)" "${leader[@]}" \
      --dataset.repo_id="local/$name" --dataset.single_task="$TASK" --dataset.fps="$FPS" \
      --dataset.num_episodes="${3:-10}" --dataset.episode_time_s="$EPISODE_S" \
      --dataset.reset_time_s="$RESET_S" --dataset.push_to_hub=false --play_sounds=false "${resume[@]}"
    ;;
  policy)
    name="eval_${2:?usage: $0 policy NAME [POLICY]}"
    policy="${3:-lerobot/smolvla_base}"
    fresh "$name"
    can_open "$FOLLOWER_PORT" || exit 1
    [ -f "$SAFETY" ] || die "No safety config $SAFETY. Set SAFETY, or copy one in configs/safety/."
    "$BIN/python" -c "import lerobot_robot_so101_safe" 2>/dev/null \
      || die "The safety layer is not installed: $BIN/pip install -e $REPO/hardware/lerobot_robot_so101_safe"
    say "Policy $policy drives the follower: $POLICY_EPISODES attempt(s) of ${EPISODE_S}s, ${POLICY_RESET_S}s to reset between them: \"$TASK\""
    say "Safety layer: $SAFETY. Pass the E-8 bench test (hardware/safety_test.py) on this arm first."
    say "Joints are capped at ${MAX_STEP} degrees per step. Loading takes about 15 s."
    say "Clear the table around the arm. To stop it at once, unplug the follower's power supply."
    limp_warning
    read -r -p "Press Enter to start, Ctrl-C to cancel: "
    "$BIN/lerobot-record" --robot.type=so101_safe_follower --robot.port="$FOLLOWER_PORT" \
      --robot.id="$FOLLOWER_ID" --robot.safety_config="$SAFETY" --robot.max_step_deg="$MAX_STEP" \
      --robot.log_dir="$REPO/logs/safety" --robot.run_name="$name" "$(cameras)" \
      --policy.path="$policy" --policy.device=cuda ${STEPS:+--policy.num_steps="$STEPS"} \
      --dataset.repo_id="local/$name" --dataset.single_task="$TASK" --dataset.fps="$FPS" \
      --dataset.num_episodes="$POLICY_EPISODES" --dataset.episode_time_s="$EPISODE_S" --dataset.reset_time_s="$POLICY_RESET_S" \
      --dataset.push_to_hub=false --play_sounds=false
    ;;
  rest-pose)
    can_open "$FOLLOWER_PORT" || exit 1
    [ -f "$SAFETY" ] || die "No safety config $SAFETY."
    say "Put the follower by hand in its rest pose: folded and resting, so it can lose torque safely."
    say "The torque must be off (stop teleop first). This only reads the joints."
    read -r -p "Press Enter to read the pose, Ctrl-C to cancel: "
    "$BIN/python" -m lerobot_robot_so101_safe.rest_pose --port "$FOLLOWER_PORT" --id "$FOLLOWER_ID" \
      --config "$SAFETY" 2>&1 | quiet
    ;;
  *)
    sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'
    exit 1
    ;;
esac
