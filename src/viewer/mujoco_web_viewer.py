#!/usr/bin/env python3
"""
MuJoCo Web Viewer - Renders model and serves on localhost.
"""

import argparse
import http.server
import socketserver
import threading
import os
import io
import time
import json
from pathlib import Path
from urllib.parse import urlparse

import mujoco
import numpy as np
from PIL import Image

# Global state
model = None
data = None
current_frame = None
frame_lock = threading.Lock()
simulation_paused = True  # Start paused

def render_frame(width=800, height=600):
    """Render current model state to image."""
    global model, data
    
    renderer = mujoco.Renderer(model, width=width, height=height)
    
    # Set up a free camera looking at the robot
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    # Robot is centered around (0.23, 0, 0.035) - match that
    cam.lookat[:] = [0.23, 0, 0.04]  
    cam.distance = 0.4  # Increase distance for wider view
    cam.azimuth = 45    # Angle from side
    cam.elevation = -30 # Look slightly down
    
    renderer.update_scene(data, camera=cam)
    pixels = renderer.render()
    renderer.close()
    
    return pixels

def simulation_loop():
    """Run simulation in background thread."""
    global model, data, current_frame, simulation_paused
    
    while True:
        # Step simulation if not paused
        if not simulation_paused:
            mujoco.mj_step(model, data)
        
        # Render every 50ms
        with frame_lock:
            current_frame = render_frame()
        
        time.sleep(0.05)

class MuJoCoHandler(http.server.SimpleHTTPRequestHandler):
    """HTTP handler for MuJoCo viewer."""
    
    def __init__(self, *args, model_dir=None, **kwargs):
        self.model_dir = model_dir
        super().__init__(*args, **kwargs)
    
    def do_GET(self):
        # Strip query string from path
        parsed = urlparse(self.path)
        path = parsed.path
        
        if path == '/':
            self.send_response(200)
            self.send_header('Content-type', 'text/html')
            self.end_headers()
            self.wfile.write(HTML_PAGE.encode())
        elif path == '/frame.jpg':
            with frame_lock:
                if current_frame is not None:
                    img = Image.fromarray(current_frame)
                    buffer = io.BytesIO()
                    img.save(buffer, format='JPEG', quality=85)
                    buffer.seek(0)
                    
                    self.send_response(200)
                    self.send_header('Content-type', 'image/jpeg')
                    self.send_header('Cache-Control', 'no-cache')
                    self.end_headers()
                    self.wfile.write(buffer.read())
                else:
                    self.send_error(503, 'No frame available')
        elif path == '/info':
            info = {
                'bodies': model.nbody,
                'joints': model.njnt,
                'dof': model.nv,
                'time': float(data.time)
            }
            self.send_response(200)
            self.send_header('Content-type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps(info).encode())
        elif path == '/reset':
            mujoco.mj_resetData(model, data)
            self.send_response(200)
            self.send_header('Content-type', 'text/plain')
            self.end_headers()
            self.wfile.write(b'OK')
        elif path == '/toggle_pause':
            global simulation_paused
            simulation_paused = not simulation_paused
            self.send_response(200)
            self.send_header('Content-type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps({'paused': simulation_paused}).encode())
        elif path == '/pause_status':
            self.send_response(200)
            self.send_header('Content-type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps({'paused': simulation_paused}).encode())
        else:
            self.send_error(404)
    
    def log_message(self, format, *args):
        pass  # Suppress logging

HTML_PAGE = '''
<!DOCTYPE html>
<html>
<head>
    <title>MuJoCo Viewer</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body { 
            background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
            font-family: 'Segoe UI', system-ui, sans-serif;
            color: #e0e0e0;
            min-height: 100vh;
            display: flex;
            flex-direction: column;
            align-items: center;
            padding: 20px;
        }
        h1 { 
            font-size: 1.8rem;
            font-weight: 300;
            margin-bottom: 20px;
            color: #4fc3f7;
        }
        .container {
            background: rgba(255, 255, 255, 0.05);
            border-radius: 16px;
            padding: 20px;
            backdrop-filter: blur(10px);
            box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
        }
        #viewer { 
            border-radius: 12px;
            box-shadow: 0 4px 20px rgba(0, 0, 0, 0.4);
        }
        .info {
            margin-top: 20px;
            display: flex;
            gap: 30px;
            justify-content: center;
        }
        .stat {
            text-align: center;
        }
        .stat-value {
            font-size: 2rem;
            font-weight: 600;
            color: #4fc3f7;
        }
        .stat-label {
            font-size: 0.8rem;
            text-transform: uppercase;
            color: #888;
            margin-top: 4px;
        }
        .controls {
            margin-top: 20px;
            display: flex;
            gap: 10px;
            justify-content: center;
        }
        button {
            background: linear-gradient(135deg, #4fc3f7 0%, #29b6f6 100%);
            border: none;
            color: #1a1a2e;
            padding: 10px 24px;
            border-radius: 8px;
            font-size: 0.9rem;
            font-weight: 600;
            cursor: pointer;
            transition: transform 0.2s, box-shadow 0.2s;
        }
        button:hover {
            transform: translateY(-2px);
            box-shadow: 0 4px 12px rgba(79, 195, 247, 0.4);
        }
    </style>
</head>
<body>
    <h1>🤖 MuJoCo Viewer</h1>
    <div class="container">
        <img id="viewer" src="/frame.jpg" width="800" height="600">
        <div class="info">
            <div class="stat">
                <div class="stat-value" id="bodies">-</div>
                <div class="stat-label">Bodies</div>
            </div>
            <div class="stat">
                <div class="stat-value" id="joints">-</div>
                <div class="stat-label">Joints</div>
            </div>
            <div class="stat">
                <div class="stat-value" id="dof">-</div>
                <div class="stat-label">DOF</div>
            </div>
            <div class="stat">
                <div class="stat-value" id="time">0.0</div>
                <div class="stat-label">Time (s)</div>
            </div>
        </div>
        <div class="controls">
            <button id="pauseBtn" onclick="togglePause()">▶ Play</button>
            <button onclick="reset()">↻ Reset</button>
        </div>
    </div>
    
    <script>
        const viewer = document.getElementById('viewer');
        
        function updateFrame() {
            viewer.src = '/frame.jpg?' + Date.now();
        }
        
        function updateInfo() {
            fetch('/info')
                .then(r => r.json())
                .then(info => {
                    document.getElementById('bodies').textContent = info.bodies;
                    document.getElementById('joints').textContent = info.joints;
                    document.getElementById('dof').textContent = info.dof;
                    document.getElementById('time').textContent = info.time.toFixed(1);
                });
        }
        
        function reset() {
            fetch('/reset');
        }
        
        function togglePause() {
            fetch('/toggle_pause')
                .then(r => r.json())
                .then(status => {
                    document.getElementById('pauseBtn').textContent = 
                        status.paused ? '▶ Play' : '⏸ Pause';
                });
        }
        
        setInterval(updateFrame, 50);
        setInterval(updateInfo, 500);
        updateInfo();
    </script>
</body>
</html>
'''

def main():
    global model, data
    
    parser = argparse.ArgumentParser(description="MuJoCo Web Viewer")
    parser.add_argument("--model", required=True, help="Path to MJCF file")
    parser.add_argument("--port", type=int, default=1306, help="Port to serve on")
    args = parser.parse_args()
    
    # Load model
    print(f"Loading model: {args.model}")
    model = mujoco.MjModel.from_xml_path(args.model)
    data = mujoco.MjData(model)
    
    # Add a tracking camera if not exists
    if model.ncam == 0:
        print("Note: No camera in model, using default view")
    
    print(f"Model loaded: {model.nbody} bodies, {model.njnt} joints, {model.nv} DOF")
    
    # Initial render
    global current_frame
    current_frame = render_frame()
    
    # Start simulation thread
    sim_thread = threading.Thread(target=simulation_loop, daemon=True)
    sim_thread.start()
    
    # Start server
    handler = MuJoCoHandler
    with socketserver.TCPServer(("", args.port), handler) as httpd:
        print(f"\n✅ Viewer running at http://localhost:{args.port}")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nShutting down...")

if __name__ == "__main__":
    main()
