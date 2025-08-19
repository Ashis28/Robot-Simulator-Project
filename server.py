import asyncio
import json
import websockets
from flask import Flask, request, jsonify
import threading
import time
import base64
import io
from typing import Optional, Tuple

try:
    import numpy as np  # type: ignore
    import cv2  # type: ignore
except Exception:
    # OpenCV/Numpy are optional until autopilot runs; we'll guard usage.
    np = None  # type: ignore
    cv2 = None  # type: ignore

app = Flask(__name__)

# --- CORS: allow simple cross-origin calls from control page ---
@app.after_request
def add_cors_headers(resp):
    resp.headers['Access-Control-Allow-Origin'] = '*'
    resp.headers['Access-Control-Allow-Methods'] = 'GET,POST,OPTIONS'
    resp.headers['Access-Control-Allow-Headers'] = 'Content-Type'
    return resp

# ---------------------------
# Globals
# ---------------------------
connected = set()
async_loop = None
collision_count = 0  # <-- new: server-tracked collisions

# Autopilot shared state
latest_capture_image_bgr = None  # type: ignore
latest_capture_position = None  # type: ignore
capture_cv = threading.Condition()
goal_reached_event = threading.Event()
autopilot_enabled = True
autopilot_thread_ref = None  # type: ignore
FLOOR_HALF = 50  # index.html uses PlaneGeometry(100, 100) centered at origin

# Run counters
runs_completed_total = 0
runs_completed_this_cycle = 0

def corner_to_coords(corner: str, margin=5):
    c = corner.upper()
    x = FLOOR_HALF - margin if "E" in c else -(FLOOR_HALF - margin)
    z = FLOOR_HALF - margin if ("S" in c or "B" in c) else -(FLOOR_HALF - margin)
    if c in ("NE", "EN", "TR"): x, z = (FLOOR_HALF - margin, -(FLOOR_HALF - margin))
    if c in ("NW", "WN", "TL"): x, z = (-(FLOOR_HALF - margin), -(FLOOR_HALF - margin))
    if c in ("SE", "ES", "BR"): x, z = (FLOOR_HALF - margin, (FLOOR_HALF - margin))
    if c in ("SW", "WS", "BL"): x, z = (-(FLOOR_HALF - margin), (FLOOR_HALF - margin))
    return {"x": x, "y": 0, "z": z}


def decode_data_url_to_bgr(data_url: str):
    """Decode a data:image/png;base64,... URL to a BGR numpy image."""
    if (np is None) or (cv2 is None):
        return None
    prefix = "data:image/png;base64,"
    if data_url.startswith(prefix):
        b64 = data_url[len(prefix):]
    else:
        # try to split on comma
        try:
            b64 = data_url.split(",", 1)[1]
        except Exception:
            return None
    try:
        binary = base64.b64decode(b64)
        arr = np.frombuffer(binary, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        return img
    except Exception:
        return None


def compute_avoidance_from_image(image_bgr) -> float:
    """Return avoidance bias in range [-1, 1]: negative => steer left, positive => steer right.
    Uses green obstacle segmentation heavier near bottom of image.
    """
    if (np is None) or (cv2 is None) or image_bgr is None:
        return 0.0
    h, w = image_bgr.shape[:2]
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    # Green mask (tuned for simulator green 0x00ff00)
    lower = np.array([35, 80, 60])
    upper = np.array([85, 255, 255])
    mask = cv2.inRange(hsv, lower, upper)
    # Consider bottom half more important
    bottom = mask[h // 2 : , :]
    # Column-wise sum weighted by vertical proximity (already cropped)
    col_sum = bottom.sum(axis=0).astype(np.float64)
    # Split into left/right halves and compute normalized difference
    left_sum = col_sum[: w // 2].sum()
    right_sum = col_sum[w // 2 :].sum()
    total = left_sum + right_sum
    if total <= 0:
        return 0.0
    # If right has more green, bias negative (steer left), hence sign = (right-left)/total
    bias = (right_sum - left_sum) / total
    # Clip to [-1,1]
    bias = float(max(-1.0, min(1.0, bias)))
    return bias


def normalize_vec2(x: float, z: float) -> Tuple[float, float]:
    mag = (x * x + z * z) ** 0.5
    if mag == 0:
        return 0.0, 0.0
    return x / mag, z / mag

# ---------------------------
# WebSocket Handler
# ---------------------------
async def ws_handler(websocket, path=None):
    global collision_count, runs_completed_total, runs_completed_this_cycle
    print("Client connected via WebSocket")
    connected.add(websocket)
    try:
        async for message in websocket:
            # Record any simulator messages and increment collision_count on "collision"
            try:
                data = json.loads(message)
                if isinstance(data, dict) and data.get("type") == "collision" and data.get("collision"):
                    collision_count += 1
                # Capture image response from simulator
                if isinstance(data, dict) and data.get("type") == "capture_image_response":
                    img_bgr = decode_data_url_to_bgr(data.get("image", ""))
                    pos = data.get("position")
                    with capture_cv:
                        global latest_capture_image_bgr, latest_capture_position
                        latest_capture_image_bgr = img_bgr
                        latest_capture_position = pos
                        capture_cv.notify_all()
                # Goal reached notification
                if isinstance(data, dict) and data.get("type") == "goal_reached":
                    goal_reached_event.set()
                    runs_completed_total += 1
                    runs_completed_this_cycle += 1
            except Exception:
                pass
            print("Received from simulator:", message)
    except websockets.exceptions.ConnectionClosed:
        print("Client disconnected")
    finally:
        connected.remove(websocket)

def broadcast(msg: dict):
    if not connected:
        return False
    for ws in list(connected):
        asyncio.run_coroutine_threadsafe(ws.send(json.dumps(msg)), async_loop)
    return True


def send_move_abs(x: float, z: float) -> bool:
    return broadcast({"command": "move", "target": {"x": float(x), "y": 0, "z": float(z)}})


def send_move_rel(turn_deg: float, distance: float) -> bool:
    return broadcast({"command": "move_relative", "turn": float(turn_deg), "distance": float(distance)})


def send_capture() -> bool:
    return broadcast({"command": "capture_image"})


def set_goal_position(pos: dict) -> bool:
    return broadcast({"command": "set_goal", "position": pos})


def autopilot_loop():
    """Autonomous controller: cycles goals at corners and uses vision to avoid obstacles."""
    if np is None or cv2 is None:
        print("[autopilot] OpenCV/Numpy not available; install opencv-python and numpy to enable autopilot.")
        return
    global collision_count, runs_completed_this_cycle
    corners = ["NE", "NW", "SE", "SW"]
    margin = 5
    step_size = 2.0
    goal_weight = 1.0
    avoid_weight = 1.5
    sleep_between_steps = 0.05
    while True:
        try:
            # Wait for simulator connection
            if not connected:
                time.sleep(0.5)
                continue

            # Reset cycle counter at the start of a 4-corner cycle
            runs_completed_this_cycle = 0

            for corner in corners:
                goal = corner_to_coords(corner, margin=margin)
                goal_reached_event.clear()
                print(f"[autopilot] Setting goal at corner {corner}: {goal}")
                set_goal_position(goal)
                baseline_run_collisions = collision_count
                last_seen_pos = None
                last_collision_count_for_recovery = collision_count

                # Navigate until goal reached or timeout
                start_time = time.time()
                while not goal_reached_event.is_set() and (time.time() - start_time) < 180:
                    # Get fresh capture
                    send_capture()
                    img = None
                    pos = None
                    with capture_cv:
                        capture_cv.wait(timeout=1.5)
                        img = latest_capture_image_bgr
                        pos = latest_capture_position

                    if pos is None:
                        # Try again next loop
                        time.sleep(0.05)
                        continue

                    last_seen_pos = pos
                    cur_x = float(pos.get("x", 0.0))
                    cur_z = float(pos.get("z", 0.0))

                    # Goal vector
                    gx = float(goal["x"]) - cur_x
                    gz = float(goal["z"]) - cur_z
                    dir_x, dir_z = normalize_vec2(gx, gz)

                    # Avoidance from image (negative => steer left)
                    bias = compute_avoidance_from_image(img)
                    # Perpendicular to goal direction
                    perp_x, perp_z = -dir_z, dir_x
                    # Steering vector combining goal and avoidance
                    steer_x = goal_weight * dir_x + avoid_weight * (bias) * perp_x
                    steer_z = goal_weight * dir_z + avoid_weight * (bias) * perp_z
                    steer_x, steer_z = normalize_vec2(steer_x, steer_z)

                    # Next waypoint
                    next_x = cur_x + steer_x * step_size
                    next_z = cur_z + steer_z * step_size
                    # Clamp within floor bounds minus margin
                    next_x = max(-(FLOOR_HALF - margin), min(FLOOR_HALF - margin, next_x))
                    next_z = max(-(FLOOR_HALF - margin), min(FLOOR_HALF - margin, next_z))

                    send_move_abs(next_x, next_z)

                    # Simple reactive recovery if we collided: back off and sidestep
                    current_collisions = collision_count
                    if current_collisions > last_collision_count_for_recovery:
                        # Back up and yaw away a bit
                        send_move_rel(turn_deg=(-30 if bias > 0 else 30), distance=-1.0)
                        time.sleep(0.2)
                        last_collision_count_for_recovery = current_collisions

                    time.sleep(sleep_between_steps)

                run_collisions = max(0, collision_count - baseline_run_collisions)
                print(f"[autopilot] Corner {corner} complete. Collisions in run: {run_collisions}")

                # Small pause before next run
                time.sleep(1.0)
        except Exception as e:
            print("[autopilot] Error:", e)
            time.sleep(1.0)

# ---------------------------
# Existing Endpoints
# ---------------------------
@app.route('/move', methods=['POST'])
def move():
    data = request.get_json()
    if not data or 'x' not in data or 'z' not in data:
        return jsonify({'error': 'Missing parameters. Please provide "x" and "z".'}), 400
    x, z = data['x'], data['z']
    msg = {"command": "move", "target": {"x": x, "y": 0, "z": z}}
    if not broadcast(msg):
        return jsonify({'error': 'No connected simulators.'}), 400
    return jsonify({'status': 'move command sent', 'command': msg})

@app.route('/move_rel', methods=['POST'])
def move_rel():
    data = request.get_json()
    if not data or 'turn' not in data or 'distance' not in data:
        return jsonify({'error': 'Missing parameters. Please provide "turn" and "distance".'}), 400
    msg = {"command": "move_relative", "turn": data['turn'], "distance": data['distance']}
    if not broadcast(msg):
        return jsonify({'error': 'No connected simulators.'}), 400
    return jsonify({'status': 'move relative command sent', 'command': msg})

@app.route('/stop', methods=['POST'])
def stop():
    msg = {"command": "stop"}
    if not broadcast(msg):
        return jsonify({'error': 'No connected simulators.'}), 400
    return jsonify({'status': 'stop command sent', 'command': msg})

@app.route('/capture', methods=['POST'])
def capture():
    msg = {"command": "capture_image"}
    if not broadcast(msg):
        return jsonify({'error': 'No connected simulators.'}), 400
    return jsonify({'status': 'capture command sent', 'command': msg})

# ---------------------------
# Goal + Obstacles (from your previous step)
# ---------------------------
@app.route('/goal', methods=['POST'])
def set_goal():
    data = request.get_json() or {}
    if 'corner' in data:
        pos = corner_to_coords(str(data['corner']))
    elif 'x' in data and 'z' in data:
        pos = {"x": float(data['x']), "y": float(data.get('y', 0)), "z": float(data['z'])}
    else:
        return jsonify({'error': 'Provide {"corner":"NE|NW|SE|SW"} OR {"x":..,"z":..}'}), 400

    msg = {"command": "set_goal", "position": pos}
    if not broadcast(msg):
        return jsonify({'error': 'No connected simulators.'}), 400
    return jsonify({'status': 'goal set', 'goal': pos})

@app.route('/obstacles/positions', methods=['POST'])
def set_obstacle_positions():
    data = request.get_json() or {}
    positions = data.get('positions')
    if not isinstance(positions, list) or not positions:
        return jsonify({'error': 'Provide "positions" as a non-empty list.'}), 400

    norm = []
    for p in positions:
        if not isinstance(p, dict) or 'x' not in p or 'z' not in p:
            return jsonify({'error': 'Each position needs "x" and "z".'}), 400
        norm.append({"x": float(p['x']), "y": float(p.get('y', 2)), "z": float(p['z'])})

    msg = {"command": "set_obstacles", "positions": norm}
    if not broadcast(msg):
        return jsonify({'error': 'No connected simulators.'}), 400
    return jsonify({'status': 'obstacles updated', 'count': len(norm)})

@app.route('/obstacles/motion', methods=['POST'])
def set_obstacle_motion():
    data = request.get_json() or {}
    if 'enabled' not in data:
        return jsonify({'error': 'Missing "enabled" boolean.'}), 400

    msg = {
        "command": "set_obstacle_motion",
        "enabled": bool(data['enabled']),
        "speed": float(data.get('speed', 0.05)),
        "velocities": data.get('velocities'),
        "bounds": data.get('bounds', {"minX": -45, "maxX": 45, "minZ": -45, "maxZ": 45}),
        "bounce": bool(data.get('bounce', True)),
    }
    if not broadcast(msg):
        return jsonify({'error': 'No connected simulators.'}), 400
    return jsonify({'status': 'obstacle motion updated', 'config': msg})

# ---------------------------
# NEW: Collisions & Reset
# ---------------------------
@app.route('/collisions', methods=['GET'])
def get_collisions():
    """Return the total number of collisions seen (from simulator messages)."""
    return jsonify({'count': collision_count})

@app.route('/reset', methods=['POST'])
def reset():
    """Reset collision count and broadcast a reset command to the simulator."""
    global collision_count
    collision_count = 0
    if not broadcast({"command": "reset"}):
        # Even if no simulator is connected, we consider the counter reset.
        return jsonify({'status': 'reset done (no simulators connected)', 'collisions': collision_count})
    return jsonify({'status': 'reset broadcast', 'collisions': collision_count})

# ---------------------------
# Runs endpoint for automation
# ---------------------------
@app.route('/runs', methods=['GET'])
def runs():
    return jsonify({
        'runs_completed_total': runs_completed_total,
        'runs_completed_this_cycle': runs_completed_this_cycle,
        'collisions': collision_count
    })

# ---------------------------
# Flask Thread
# ---------------------------
def start_flask():
    app.run(port=5000)

# ---------------------------
# Main Async for WebSocket
# ---------------------------
async def main():
    global async_loop
    async_loop = asyncio.get_running_loop()
    ws_server = await websockets.serve(ws_handler, "localhost", 8080)
    print("WebSocket server started on ws://localhost:8080")
    await ws_server.wait_closed()

# ---------------------------
# Entry
# ---------------------------
if __name__ == "__main__":
    flask_thread = threading.Thread(target=start_flask, daemon=True)
    flask_thread.start()
    # Start autopilot thread
    if autopilot_enabled:
        autopilot_thread_ref = threading.Thread(target=autopilot_loop, daemon=True)
        autopilot_thread_ref.start()
    asyncio.run(main())
