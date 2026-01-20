"""
Dashboard Server - Real-time training visualization.

FastAPI-based web server for monitoring training progress.
"""

import asyncio
import json
import threading
from pathlib import Path
from typing import Optional, Dict, Any
from collections import deque

try:
    from fastapi import FastAPI, WebSocket, WebSocketDisconnect
    from fastapi.staticfiles import StaticFiles
    from fastapi.responses import HTMLResponse, StreamingResponse
    import uvicorn
    HAS_FASTAPI = True
except ImportError:
    HAS_FASTAPI = False


class DashboardServer:
    """
    Real-time training dashboard server.
    
    Provides:
    - WebSocket for live metrics updates
    - MJPEG stream for video
    - Static file serving for frontend
    """
    
    def __init__(
        self,
        port: int = 1306,
        host: str = "0.0.0.0",
    ):
        """
        Initialize the dashboard server.
        
        Args:
            port: Port to serve on
            host: Host to bind to
        """
        if not HAS_FASTAPI:
            raise ImportError("FastAPI is required for dashboard. Install with: pip install fastapi uvicorn")
            
        self.port = port
        self.host = host
        
        # Metrics storage
        self.metrics_history: deque = deque(maxlen=1000)
        self.latest_metrics: Dict[str, Any] = {}
        
        # Video frame buffer
        self.latest_frame: Optional[bytes] = None
        self.frame_lock = threading.Lock()
        
        # WebSocket connections
        self.active_connections: list[WebSocket] = []
        
        # Server thread
        self._server_thread: Optional[threading.Thread] = None
        self._should_stop = False
        
        # Create FastAPI app
        self.app = FastAPI(title="Robot Trainer Dashboard")
        
        # Mount static files directory
        static_dir = Path(__file__).parent / "static"
        if static_dir.exists():
            self.app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")
        
        self._setup_routes()
        
    def _setup_routes(self):
        """Set up FastAPI routes."""
        
        @self.app.get("/", response_class=HTMLResponse)
        async def index():
            """Serve the main dashboard page."""
            return self._get_index_html()
            
        @self.app.get("/api/metrics")
        async def get_metrics():
            """Get current metrics."""
            return {
                "current": self.latest_metrics,
                "history": list(self.metrics_history),
            }
            
        @self.app.websocket("/ws")
        async def websocket_endpoint(websocket: WebSocket):
            """WebSocket for real-time metrics."""
            await websocket.accept()
            self.active_connections.append(websocket)
            
            try:
                while True:
                    # Send current metrics every 100ms
                    if self.latest_metrics:
                        await websocket.send_json(self.latest_metrics)
                    await asyncio.sleep(0.1)
            except WebSocketDisconnect:
                self.active_connections.remove(websocket)
                
        @self.app.get("/video")
        async def video_stream():
            """MJPEG video stream."""
            return StreamingResponse(
                self._generate_video_stream(),
                media_type="multipart/x-mixed-replace; boundary=frame",
            )
            
    def _get_index_html(self) -> str:
        """Return the dashboard HTML."""
        static_dir = Path(__file__).parent / "static"
        index_path = static_dir / "index.html"
        
        if index_path.exists():
            return index_path.read_text()
        else:
            # Return embedded HTML if static file doesn't exist
            return self._get_embedded_html()
            
    def _get_embedded_html(self) -> str:
        """Return embedded HTML dashboard."""
        return """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>🤖 Robot Trainer Dashboard</title>
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        
        body {
            font-family: 'Segoe UI', system-ui, sans-serif;
            background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
            color: #e0e0e0;
            min-height: 100vh;
        }
        
        .header {
            background: rgba(255, 255, 255, 0.05);
            padding: 1rem 2rem;
            border-bottom: 1px solid rgba(255, 255, 255, 0.1);
            display: flex;
            justify-content: space-between;
            align-items: center;
        }
        
        .header h1 {
            font-size: 1.5rem;
            font-weight: 600;
        }
        
        .status {
            display: flex;
            gap: 1rem;
            align-items: center;
        }
        
        .status-dot {
            width: 10px;
            height: 10px;
            border-radius: 50%;
            background: #4ade80;
            animation: pulse 2s infinite;
        }
        
        @keyframes pulse {
            0%, 100% { opacity: 1; }
            50% { opacity: 0.5; }
        }
        
        .container {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 1.5rem;
            padding: 1.5rem;
            max-width: 1600px;
            margin: 0 auto;
        }
        
        .card {
            background: rgba(255, 255, 255, 0.05);
            border-radius: 12px;
            padding: 1.5rem;
            border: 1px solid rgba(255, 255, 255, 0.1);
        }
        
        .card-title {
            font-size: 0.875rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #888;
            margin-bottom: 1rem;
        }
        
        .video-container {
            position: relative;
            background: #000;
            border-radius: 8px;
            overflow: hidden;
            aspect-ratio: 4/3;
        }
        
        .video-container img {
            width: 100%;
            height: 100%;
            object-fit: contain;
        }
        
        .video-placeholder {
            display: flex;
            align-items: center;
            justify-content: center;
            height: 100%;
            color: #666;
        }
        
        .metrics-grid {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 1rem;
        }
        
        .metric {
            text-align: center;
            padding: 1rem;
            background: rgba(255, 255, 255, 0.03);
            border-radius: 8px;
        }
        
        .metric-value {
            font-size: 1.75rem;
            font-weight: 700;
            color: #60a5fa;
        }
        
        .metric-label {
            font-size: 0.75rem;
            color: #888;
            margin-top: 0.25rem;
        }
        
        .chart-container {
            height: 200px;
        }
        
        @media (max-width: 1024px) {
            .container {
                grid-template-columns: 1fr;
            }
        }
    </style>
</head>
<body>
    <header class="header">
        <h1>🤖 Robot Trainer Dashboard</h1>
        <div class="status">
            <div class="status-dot"></div>
            <span id="status-text">Connecting...</span>
        </div>
    </header>
    
    <main class="container">
        <div class="card">
            <div class="card-title">Live Training View</div>
            <div class="video-container">
                <img id="video-feed" src="/video" alt="Training video" 
                     onerror="this.style.display='none'; document.getElementById('video-placeholder').style.display='flex';">
                <div id="video-placeholder" class="video-placeholder" style="display: none;">
                    No video feed available
                </div>
            </div>
        </div>
        
        <div class="card">
            <div class="card-title">Current Metrics</div>
            <div class="metrics-grid">
                <div class="metric">
                    <div class="metric-value" id="metric-step">--</div>
                    <div class="metric-label">Total Steps</div>
                </div>
                <div class="metric">
                    <div class="metric-value" id="metric-episode">--</div>
                    <div class="metric-label">Episodes</div>
                </div>
                <div class="metric">
                    <div class="metric-value" id="metric-reward">--</div>
                    <div class="metric-label">Mean Reward</div>
                </div>
                <div class="metric">
                    <div class="metric-value" id="metric-fps">--</div>
                    <div class="metric-label">FPS</div>
                </div>
                <div class="metric">
                    <div class="metric-value" id="metric-policy-loss">--</div>
                    <div class="metric-label">Policy Loss</div>
                </div>
                <div class="metric">
                    <div class="metric-value" id="metric-value-loss">--</div>
                    <div class="metric-label">Value Loss</div>
                </div>
            </div>
        </div>
        
        <div class="card" style="grid-column: span 2;">
            <div class="card-title">Reward Over Time</div>
            <div class="chart-container">
                <canvas id="reward-chart"></canvas>
            </div>
        </div>
    </main>
    
    <script>
        // Chart setup
        const ctx = document.getElementById('reward-chart').getContext('2d');
        const rewardData = { labels: [], values: [] };
        
        const chart = new Chart(ctx, {
            type: 'line',
            data: {
                labels: rewardData.labels,
                datasets: [{
                    label: 'Mean Reward',
                    data: rewardData.values,
                    borderColor: '#60a5fa',
                    backgroundColor: 'rgba(96, 165, 250, 0.1)',
                    fill: true,
                    tension: 0.4,
                    pointRadius: 0,
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                scales: {
                    x: {
                        grid: { color: 'rgba(255, 255, 255, 0.05)' },
                        ticks: { color: '#888' }
                    },
                    y: {
                        grid: { color: 'rgba(255, 255, 255, 0.05)' },
                        ticks: { color: '#888' }
                    }
                },
                plugins: {
                    legend: { display: false }
                }
            }
        });
        
        // WebSocket connection
        function connect() {
            const ws = new WebSocket(`ws://${window.location.host}/ws`);
            
            ws.onopen = () => {
                document.getElementById('status-text').textContent = 'Connected';
            };
            
            ws.onmessage = (event) => {
                const data = JSON.parse(event.data);
                updateMetrics(data);
            };
            
            ws.onclose = () => {
                document.getElementById('status-text').textContent = 'Disconnected - Reconnecting...';
                setTimeout(connect, 2000);
            };
            
            ws.onerror = () => {
                ws.close();
            };
        }
        
        function updateMetrics(data) {
            // Update metric displays
            if (data.step) {
                document.getElementById('metric-step').textContent = 
                    data.step.toLocaleString();
            }
            if (data.episode) {
                document.getElementById('metric-episode').textContent = 
                    data.episode.toLocaleString();
            }
            if (data.mean_reward !== undefined) {
                document.getElementById('metric-reward').textContent = 
                    data.mean_reward.toFixed(2);
            }
            if (data.fps) {
                document.getElementById('metric-fps').textContent = 
                    Math.round(data.fps);
            }
            if (data.policy_loss !== undefined) {
                document.getElementById('metric-policy-loss').textContent = 
                    data.policy_loss.toFixed(4);
            }
            if (data.value_loss !== undefined) {
                document.getElementById('metric-value-loss').textContent = 
                    data.value_loss.toFixed(4);
            }
            
            // Update chart
            if (data.step && data.mean_reward !== undefined) {
                rewardData.labels.push(data.step);
                rewardData.values.push(data.mean_reward);
                
                // Keep last 100 points
                if (rewardData.labels.length > 100) {
                    rewardData.labels.shift();
                    rewardData.values.shift();
                }
                
                chart.update('none');
            }
        }
        
        // Start connection
        connect();
    </script>
</body>
</html>
        """
        
    async def _generate_video_stream(self):
        """Generate MJPEG video stream."""
        while True:
            with self.frame_lock:
                frame = self.latest_frame
                
            if frame is not None:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
                )
            else:
                # Send placeholder frame
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + self._get_placeholder_frame() + b"\r\n"
                )
                
            await asyncio.sleep(1 / 30)  # 30 FPS
            
    def _get_placeholder_frame(self) -> bytes:
        """Generate a placeholder frame."""
        try:
            import numpy as np
            import cv2
            
            # Create dark frame with text
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            frame[:] = (30, 30, 30)
            
            cv2.putText(
                frame, "Waiting for video...",
                (180, 240), cv2.FONT_HERSHEY_SIMPLEX, 1, (100, 100, 100), 2
            )
            
            _, jpeg = cv2.imencode(".jpg", frame)
            return jpeg.tobytes()
        except Exception:
            return b""
            
    def update_metrics(self, metrics: Dict[str, Any]):
        """
        Update metrics from training loop.
        
        Args:
            metrics: Dictionary of current metrics
        """
        self.latest_metrics = metrics
        self.metrics_history.append(metrics)
        
    def update_frame(self, frame):
        """
        Update video frame.
        
        Args:
            frame: RGB numpy array or JPEG bytes
        """
        try:
            import cv2
            import numpy as np
            
            if isinstance(frame, np.ndarray):
                # Convert RGB to BGR for OpenCV
                if len(frame.shape) == 3 and frame.shape[2] == 3:
                    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                _, jpeg = cv2.imencode(".jpg", frame)
                frame_bytes = jpeg.tobytes()
            else:
                frame_bytes = frame
                
            with self.frame_lock:
                self.latest_frame = frame_bytes
        except Exception:
            pass
            
    def start(self):
        """Start the dashboard server in a background thread."""
        def run():
            uvicorn.run(
                self.app,
                host=self.host,
                port=self.port,
                log_level="warning",
            )
            
        self._server_thread = threading.Thread(target=run, daemon=True)
        self._server_thread.start()
        
    def stop(self):
        """Stop the dashboard server."""
        self._should_stop = True
        # Note: uvicorn doesn't have a clean shutdown from another thread
        # The daemon thread will be killed when the main process exits
