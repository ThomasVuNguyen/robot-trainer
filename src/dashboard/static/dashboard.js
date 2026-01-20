/**
 * Robot Trainer Dashboard - Frontend JavaScript
 */

// State
const state = {
    connected: false,
    metrics: {},
    rewardHistory: [],
    lossHistory: [],
    startTime: null,
};

// DOM Elements
const elements = {
    statusDot: document.getElementById('status-dot'),
    statusText: document.getElementById('status-text'),
    videoFeed: document.getElementById('video-feed'),
    videoPlaceholder: document.getElementById('video-placeholder'),

    // Metrics
    metricStep: document.getElementById('metric-step'),
    metricEpisode: document.getElementById('metric-episode'),
    metricReward: document.getElementById('metric-reward'),
    metricLength: document.getElementById('metric-length'),
    metricFps: document.getElementById('metric-fps'),
    metricElapsed: document.getElementById('metric-elapsed'),
    metricPolicyLoss: document.getElementById('metric-policy-loss'),
    metricValueLoss: document.getElementById('metric-value-loss'),
    metricEntropy: document.getElementById('metric-entropy'),
    metricLr: document.getElementById('metric-lr'),

    // Overlay
    overlayStep: document.getElementById('overlay-step'),
    overlayReward: document.getElementById('overlay-reward'),

    // Buttons
    btnPause: document.getElementById('btn-pause'),
    btnRecord: document.getElementById('btn-record'),
    btnReset: document.getElementById('btn-reset'),
    btnFullscreen: document.getElementById('btn-fullscreen'),
};

// Charts
let rewardChart = null;
let lossChart = null;

function initCharts() {
    const chartOptions = {
        responsive: true,
        maintainAspectRatio: false,
        animation: { duration: 0 },
        scales: {
            x: {
                display: false,
            },
            y: {
                grid: {
                    color: 'rgba(255, 255, 255, 0.05)',
                    drawBorder: false,
                },
                ticks: {
                    color: '#888',
                    font: { size: 10 },
                },
            },
        },
        plugins: {
            legend: { display: false },
        },
        elements: {
            point: { radius: 0 },
            line: { tension: 0.4 },
        },
    };

    // Reward chart
    const rewardCtx = document.getElementById('reward-chart').getContext('2d');
    rewardChart = new Chart(rewardCtx, {
        type: 'line',
        data: {
            labels: [],
            datasets: [{
                label: 'Mean Reward',
                data: [],
                borderColor: '#60a5fa',
                backgroundColor: 'rgba(96, 165, 250, 0.1)',
                fill: true,
                borderWidth: 2,
            }],
        },
        options: chartOptions,
    });

    // Loss chart
    const lossCtx = document.getElementById('loss-chart').getContext('2d');
    lossChart = new Chart(lossCtx, {
        type: 'line',
        data: {
            labels: [],
            datasets: [
                {
                    label: 'Policy Loss',
                    data: [],
                    borderColor: '#fb923c',
                    borderWidth: 1.5,
                },
                {
                    label: 'Value Loss',
                    data: [],
                    borderColor: '#a78bfa',
                    borderWidth: 1.5,
                },
            ],
        },
        options: {
            ...chartOptions,
            scales: {
                ...chartOptions.scales,
                y: {
                    ...chartOptions.scales.y,
                    type: 'logarithmic',
                },
            },
        },
    });
}

// WebSocket Connection
let ws = null;
let reconnectTimeout = null;

function connect() {
    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    ws = new WebSocket(`${protocol}//${window.location.host}/ws`);

    ws.onopen = () => {
        state.connected = true;
        state.startTime = Date.now();
        updateConnectionStatus(true);
        console.log('WebSocket connected');
    };

    ws.onmessage = (event) => {
        try {
            const data = JSON.parse(event.data);
            handleMetricsUpdate(data);
        } catch (e) {
            console.error('Failed to parse message:', e);
        }
    };

    ws.onclose = () => {
        state.connected = false;
        updateConnectionStatus(false);
        console.log('WebSocket disconnected');

        // Reconnect after delay
        reconnectTimeout = setTimeout(connect, 2000);
    };

    ws.onerror = (error) => {
        console.error('WebSocket error:', error);
        ws.close();
    };
}

function updateConnectionStatus(connected) {
    elements.statusDot.classList.toggle('connected', connected);
    elements.statusText.textContent = connected ? 'Connected' : 'Reconnecting...';
}

function handleMetricsUpdate(data) {
    state.metrics = data;

    // Update metric displays
    if (data.step !== undefined) {
        elements.metricStep.textContent = formatNumber(data.step);
        elements.overlayStep.textContent = `Step: ${formatNumber(data.step)}`;
    }

    if (data.episode !== undefined) {
        elements.metricEpisode.textContent = formatNumber(data.episode);
    }

    if (data.mean_reward !== undefined) {
        elements.metricReward.textContent = data.mean_reward.toFixed(2);
        elements.overlayReward.textContent = `Reward: ${data.mean_reward.toFixed(2)}`;
    }

    if (data.mean_length !== undefined) {
        elements.metricLength.textContent = data.mean_length.toFixed(0);
    }

    if (data.fps !== undefined) {
        elements.metricFps.textContent = Math.round(data.fps);
    }

    if (data.policy_loss !== undefined) {
        elements.metricPolicyLoss.textContent = data.policy_loss.toFixed(4);
    }

    if (data.value_loss !== undefined) {
        elements.metricValueLoss.textContent = data.value_loss.toFixed(4);
    }

    if (data.entropy !== undefined) {
        elements.metricEntropy.textContent = data.entropy.toFixed(4);
    }

    if (data.learning_rate !== undefined) {
        elements.metricLr.textContent = data.learning_rate.toExponential(2);
    }

    // Update elapsed time
    updateElapsedTime();

    // Update charts
    if (data.step && data.mean_reward !== undefined) {
        state.rewardHistory.push({ x: data.step, y: data.mean_reward });

        // Keep last 200 points
        if (state.rewardHistory.length > 200) {
            state.rewardHistory.shift();
        }

        rewardChart.data.labels = state.rewardHistory.map(p => p.x);
        rewardChart.data.datasets[0].data = state.rewardHistory.map(p => p.y);
        rewardChart.update('none');
    }

    if (data.step && data.policy_loss !== undefined) {
        state.lossHistory.push({
            x: data.step,
            policy: data.policy_loss,
            value: data.value_loss || 0,
        });

        if (state.lossHistory.length > 200) {
            state.lossHistory.shift();
        }

        lossChart.data.labels = state.lossHistory.map(p => p.x);
        lossChart.data.datasets[0].data = state.lossHistory.map(p => p.policy);
        lossChart.data.datasets[1].data = state.lossHistory.map(p => p.value);
        lossChart.update('none');
    }

    // Hide placeholder once we receive data
    elements.videoPlaceholder.style.display = 'none';
}

function updateElapsedTime() {
    if (!state.startTime) return;

    const elapsed = Math.floor((Date.now() - state.startTime) / 1000);
    const hours = Math.floor(elapsed / 3600);
    const minutes = Math.floor((elapsed % 3600) / 60);
    const seconds = elapsed % 60;

    if (hours > 0) {
        elements.metricElapsed.textContent = `${hours}h ${minutes}m`;
    } else if (minutes > 0) {
        elements.metricElapsed.textContent = `${minutes}m ${seconds}s`;
    } else {
        elements.metricElapsed.textContent = `${seconds}s`;
    }
}

function formatNumber(num) {
    if (num >= 1000000) {
        return (num / 1000000).toFixed(1) + 'M';
    } else if (num >= 1000) {
        return (num / 1000).toFixed(1) + 'K';
    }
    return num.toLocaleString();
}

// Button handlers
function setupEventListeners() {
    elements.btnPause?.addEventListener('click', () => {
        // TODO: Implement pause functionality via API
        const isPaused = elements.btnPause.textContent.includes('Resume');
        elements.btnPause.textContent = isPaused ? '⏸ Pause' : '▶ Resume';
    });

    elements.btnRecord?.addEventListener('click', () => {
        // TODO: Implement record functionality via API
        console.log('Record clicked');
    });

    elements.btnReset?.addEventListener('click', () => {
        // TODO: Implement reset functionality via API
        console.log('Reset clicked');
    });

    elements.btnFullscreen?.addEventListener('click', () => {
        const container = document.getElementById('video-container');
        if (document.fullscreenElement) {
            document.exitFullscreen();
        } else {
            container.requestFullscreen();
        }
    });

    // Video error handling
    elements.videoFeed?.addEventListener('error', () => {
        elements.videoPlaceholder.style.display = 'flex';
    });

    elements.videoFeed?.addEventListener('load', () => {
        elements.videoPlaceholder.style.display = 'none';
    });
}

// Initialize
function init() {
    initCharts();
    setupEventListeners();
    connect();

    // Update elapsed time every second
    setInterval(updateElapsedTime, 1000);
}

// Start when DOM is ready
if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
} else {
    init();
}
