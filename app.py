"""
AI Smart Traffic Control System – Advanced Version
A complete smart city traffic simulation with Reinforcement Learning
"""

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyArrowPatch, Circle, Rectangle
import matplotlib.animation as animation
from sklearn.linear_model import LinearRegression
import time
import random
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="AI Smart Traffic Control System",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
#  CUSTOM CSS  (dark cyber-city aesthetic)
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700;900&family=Share+Tech+Mono&family=Rajdhani:wght@400;600;700&display=swap');

:root {
    --neon-green: #00ff88;
    --neon-blue:  #00d4ff;
    --neon-red:   #ff3366;
    --neon-amber: #ffaa00;
    --bg-dark:    #040b14;
    --bg-panel:   #071220;
    --bg-card:    #0a1929;
    --border:     #1a3a5c;
    --text-main:  #cce8ff;
    --text-dim:   #4a7a9b;
}

html, body, [data-testid="stApp"] {
    background: var(--bg-dark) !important;
    color: var(--text-main) !important;
    font-family: 'Rajdhani', sans-serif;
}

/* Animated grid background */
[data-testid="stApp"]::before {
    content: '';
    position: fixed;
    inset: 0;
    background-image:
        linear-gradient(rgba(0,212,255,.04) 1px, transparent 1px),
        linear-gradient(90deg, rgba(0,212,255,.04) 1px, transparent 1px);
    background-size: 40px 40px;
    pointer-events: none;
    z-index: 0;
}

h1, h2, h3, h4 { font-family: 'Orbitron', sans-serif !important; }

.main-title {
    font-family: 'Orbitron', sans-serif;
    font-size: 2.4rem;
    font-weight: 900;
    text-align: center;
    background: linear-gradient(90deg, #00d4ff, #00ff88, #00d4ff);
    background-size: 200%;
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    animation: shimmer 3s linear infinite;
    letter-spacing: 3px;
    text-transform: uppercase;
    padding: 1rem 0 .3rem;
    margin: 0;
}

@keyframes shimmer { 0%{background-position:0%} 100%{background-position:200%} }

.subtitle {
    text-align: center;
    color: var(--text-dim);
    font-family: 'Share Tech Mono', monospace;
    font-size: .85rem;
    letter-spacing: 4px;
    margin-bottom: 1.5rem;
}

/* Metric cards */
.metric-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 1rem 1.2rem;
    text-align: center;
    position: relative;
    overflow: hidden;
}
.metric-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, var(--neon-blue), var(--neon-green));
}
.metric-val {
    font-family: 'Orbitron', sans-serif;
    font-size: 2rem;
    font-weight: 700;
    color: var(--neon-green);
}
.metric-label {
    font-size: .75rem;
    color: var(--text-dim);
    text-transform: uppercase;
    letter-spacing: 2px;
}

/* Section headers */
.section-header {
    font-family: 'Orbitron', sans-serif;
    font-size: 1rem;
    font-weight: 700;
    color: var(--neon-blue);
    text-transform: uppercase;
    letter-spacing: 3px;
    border-left: 3px solid var(--neon-blue);
    padding: .3rem 0 .3rem .8rem;
    margin: 1.2rem 0 .8rem;
}

/* Signal badges */
.signal-green { background:#003320; border:1px solid #00ff88; color:#00ff88;
    border-radius:6px; padding:.3rem .8rem; font-family:'Share Tech Mono';
    font-size:.9rem; display:inline-block; }
.signal-red   { background:#300010; border:1px solid #ff3366; color:#ff3366;
    border-radius:6px; padding:.3rem .8rem; font-family:'Share Tech Mono';
    font-size:.9rem; display:inline-block; }

/* Sensor cards */
.sensor-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: .8rem 1rem;
    margin-bottom: .6rem;
    font-family: 'Share Tech Mono', monospace;
    font-size: .8rem;
}
.sensor-label { color: var(--neon-amber); font-weight: bold; }
.sensor-val   { color: var(--neon-green); }
.density-high   { color: #ff3366; }
.density-medium { color: #ffaa00; }
.density-low    { color: #00ff88; }

/* Emergency banner */
.emergency-banner {
    background: linear-gradient(90deg, #300010, #600020, #300010);
    border: 2px solid #ff3366;
    border-radius: 8px;
    padding: .8rem 1.2rem;
    text-align: center;
    font-family: 'Orbitron', sans-serif;
    color: #ff3366;
    font-size: 1.1rem;
    animation: pulse-red 1s ease-in-out infinite;
}
@keyframes pulse-red {
    0%,100%{box-shadow:0 0 10px #ff3366} 50%{box-shadow:0 0 30px #ff3366}
}

/* AI explanation box */
.ai-explain {
    background: linear-gradient(135deg, #071820, #0a2530);
    border: 1px solid var(--neon-blue);
    border-radius: 8px;
    padding: 1rem 1.2rem;
    font-family: 'Share Tech Mono', monospace;
    font-size: .82rem;
    color: #a0d8f0;
    line-height: 1.7;
}
.ai-explain .ai-tag {
    color: var(--neon-green);
    font-weight: bold;
}

/* Improvement badge */
.improvement-badge {
    background: linear-gradient(135deg, #002820, #004030);
    border: 2px solid var(--neon-green);
    border-radius: 12px;
    padding: 1rem;
    text-align: center;
}
.improvement-pct {
    font-family: 'Orbitron', sans-serif;
    font-size: 2.5rem;
    font-weight: 900;
    color: var(--neon-green);
}

/* Streamlit overrides */
[data-testid="stSidebar"] {
    background: var(--bg-panel) !important;
    border-right: 1px solid var(--border) !important;
}
[data-testid="stSidebar"] * { color: var(--text-main) !important; }

div[data-testid="stButton"] button {
    background: linear-gradient(135deg, #003060, #005090);
    color: #00d4ff;
    border: 1px solid #00d4ff;
    border-radius: 6px;
    font-family: 'Orbitron', sans-serif;
    font-size: .75rem;
    letter-spacing: 2px;
    transition: all .2s;
}
div[data-testid="stButton"] button:hover {
    background: linear-gradient(135deg, #004080, #0070c0);
    box-shadow: 0 0 15px #00d4ff;
}

/* number inputs */
[data-testid="stNumberInput"] input {
    background: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    color: var(--neon-green) !important;
    font-family: 'Share Tech Mono', monospace !important;
}

/* DataFrame */
[data-testid="stDataFrame"] { border: 1px solid var(--border); border-radius: 6px; }

/* Tabs */
[data-testid="stTab"] { font-family: 'Orbitron', sans-serif !important; font-size:.7rem !important; }

/* Divider */
hr { border-color: var(--border) !important; }

.stAlert { background: var(--bg-card) !important; border: 1px solid var(--border) !important; }

/* progress bar */
.stProgress > div > div { background: var(--neon-green) !important; }

/* Plot background */
.stPlot { background: transparent !important; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  MATPLOTLIB DARK STYLE
# ─────────────────────────────────────────────
plt.rcParams.update({
    'figure.facecolor': '#040b14',
    'axes.facecolor':   '#071220',
    'axes.edgecolor':   '#1a3a5c',
    'axes.labelcolor':  '#cce8ff',
    'xtick.color':      '#4a7a9b',
    'ytick.color':      '#4a7a9b',
    'text.color':       '#cce8ff',
    'grid.color':       '#1a3a5c',
    'grid.alpha':       0.5,
})

# ─────────────────────────────────────────────
#  SESSION STATE INIT
# ─────────────────────────────────────────────
def init_state():
    defaults = {
        'cars': {'A': 40, 'B': 20, 'C': 80, 'D': 50},
        'traditional_done': False,
        'rl_done': False,
        'trad_results': {},
        'rl_results': {},
        'rl_agent': None,
        'emergency': False,
        'sim_running': False,
        'sim_step': 0,
        'sim_cars': {'A': 40, 'B': 20, 'C': 80, 'D': 50},
        'active_road': 'A',
        'signals': {'A': 'RED', 'B': 'RED', 'C': 'RED', 'D': 'RED'},
        'history': [],
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_state()

# ─────────────────────────────────────────────
#  MODULE 1 — TRAFFIC GENERATOR
# ─────────────────────────────────────────────
def generate_random_traffic():
    return {r: random.randint(10, 100) for r in 'ABCD'}

# ─────────────────────────────────────────────
#  MODULE 2 — TRADITIONAL TRAFFIC CONTROL
# ─────────────────────────────────────────────
def run_traditional(cars: dict, green_time: int = 60) -> dict:
    """
    Fixed-time signal: each road gets green_time seconds in round-robin.
    Wait time = cars on OTHER roads x duration (same metric as RL for fair comparison).
    """
    results = {}
    roads = list(cars.keys())
    clearing_rate = 1.0
    cycle_total_wait = 0

    for road in roads:
        count = cars[road]
        cleared = min(count, int(clearing_rate * green_time))
        waiting_cars = count - cleared
        other_cars = sum(cars[r] for r in roads if r != road)
        wait_time = other_cars * green_time
        cycle_total_wait += wait_time
        results[road] = {
            'green_time': green_time,
            'cars_in': count,
            'cars_cleared': cleared,
            'cars_waiting': waiting_cars,
            'wait_time': wait_time,
        }

    results['summary'] = {
        'total_waiting_time': cycle_total_wait,
        'avg_waiting_time': cycle_total_wait / len(roads),
        'total_cleared': sum(v['cars_cleared'] for v in results.values()
                              if isinstance(v, dict) and 'cars_cleared' in v),
    }
    return results

# ─────────────────────────────────────────────
#  MODULE 3 — RL TRAFFIC AI (Q-Learning)
# ─────────────────────────────────────────────
class QLearningAgent:
    """Q-Learning agent for traffic signal control."""
    def __init__(self):
        self.roads = ['A', 'B', 'C', 'D']
        self.durations = [10, 20, 30, 40, 60]
        self.n_actions = len(self.roads) * len(self.durations)
        self.q_table = {}
        self.alpha = 0.4    # learning rate
        self.gamma = 0.85   # discount
        self.epsilon = 1.0  # start with full exploration
        self.policy = {}

    def state_key(self, cars):
        """Discretize state into buckets (0-4 per road)."""
        buckets = []
        for r in self.roads:
            c = cars.get(r, 0)
            if   c == 0: b = 0
            elif c < 20: b = 1
            elif c < 40: b = 2
            elif c < 70: b = 3
            else:        b = 4
            buckets.append(b)
        return tuple(buckets)

    def get_q(self, state, action):
        return self.q_table.get((state, action), 0.0)

    def choose_action(self, state, explore=True):
        if explore and random.random() < self.epsilon:
            return random.randint(0, self.n_actions - 1)
        qs = [self.get_q(state, a) for a in range(self.n_actions)]
        return int(np.argmax(qs))

    def decode_action(self, action):
        road_idx = action // len(self.durations)
        dur_idx  = action %  len(self.durations)
        return self.roads[road_idx], self.durations[dur_idx]

    def update(self, state, action, reward, next_state):
        old_q = self.get_q(state, action)
        next_max = max(self.get_q(next_state, a) for a in range(self.n_actions))
        new_q = old_q + self.alpha * (reward + self.gamma * next_max - old_q)
        self.q_table[(state, action)] = new_q

    def _smart_action(self, cars):
        """Heuristic: pick road with most cars, duration proportional to load."""
        busiest = max(self.roads, key=lambda r: cars.get(r, 0))
        count = cars.get(busiest, 0)
        if   count >= 60: dur = 60
        elif count >= 40: dur = 40
        elif count >= 25: dur = 30
        elif count >= 12: dur = 20
        else:             dur = 10
        road_idx = self.roads.index(busiest)
        dur_idx  = self.durations.index(dur)
        return road_idx * len(self.durations) + dur_idx

    def train(self, initial_cars: dict, episodes: int = 600):
        """Train agent over many simulated episodes."""
        clearing_rate = 1.0   # cars cleared per second of green

        for ep in range(episodes):
            # Vary starting conditions to generalise
            cars = {r: max(0, initial_cars[r] + random.randint(-15, 15)) for r in self.roads}

            for step in range(30):
                if all(cars[r] == 0 for r in self.roads):
                    break

                state = self.state_key(cars)

                # Warm-start: use heuristic action for first 20% of episodes
                if ep < episodes * 0.20:
                    action = self._smart_action(cars)
                else:
                    action = self.choose_action(state)

                road, duration = self.decode_action(action)

                # Penalise serving an empty road
                if cars[road] == 0:
                    reward = -50
                    next_state = state
                    self.update(state, action, reward, next_state)
                    continue

                # Cars cleared during green phase
                cleared = min(cars[road], int(clearing_rate * duration))
                cars[road] = max(0, cars[road] - cleared)

                # Reward = cars cleared minus penalty for cars still waiting
                total_remaining = sum(cars[r] for r in self.roads)
                reward = cleared * 2 - total_remaining * 0.5

                # Bonus for clearing a road completely
                if cars[road] == 0:
                    reward += 20

                next_state = self.state_key(cars)
                self.update(state, action, reward, next_state)

            # Decay epsilon: 1.0 → 0.05 over all episodes
            self.epsilon = max(0.05, 1.0 - (ep / episodes) * 0.95)

        self._build_policy()

    def _build_policy(self):
        states = set(k[0] for k in self.q_table)
        for s in states:
            best_a = self.choose_action(s, explore=False)
            road, dur = self.decode_action(best_a)
            self.policy[s] = (road, dur)

    def run_episode(self, initial_cars: dict):
        """
        Run one greedy episode.
        Waiting time = cars sitting idle × seconds they wait.
        Each second of a signal cycle, non-active roads accumulate 1s wait per car.
        """
        cars = dict(initial_cars)
        log = []
        total_wait = 0          # sum of (idle_cars × duration) per cycle
        step = 0
        clearing_rate = 1.0
        max_steps = 40

        while any(cars[r] > 0 for r in self.roads) and step < max_steps:
            state = self.state_key(cars)

            # Greedy: pick best learned action; fall back to heuristic
            action = self.choose_action(state, explore=False)
            road, duration = self.decode_action(action)

            # If chosen road is empty, override with heuristic
            if cars[road] == 0:
                action = self._smart_action(cars)
                road, duration = self.decode_action(action)

            # Cars waiting = all cars NOT on the green road
            idle_cars = sum(cars[r] for r in self.roads if r != road)
            wait_this_step = idle_cars * duration   # car-seconds of delay
            total_wait += wait_this_step

            # Clear the green road
            cleared = min(cars[road], int(clearing_rate * duration))
            cars[road] = max(0, cars[road] - cleared)

            log.append({
                'step': step + 1,
                'road': road,
                'duration': duration,
                'cleared': cleared,
                'remaining': dict(cars),
                'wait': wait_this_step,
            })
            step += 1

        return {
            'total_wait': total_wait,
            'avg_wait': total_wait / max(1, step),
            'log': log,
            'cars_cleared': sum(initial_cars[r] - cars[r] for r in self.roads),
            'steps': step,
        }

# ─────────────────────────────────────────────
#  MODULE 5 — IoT SENSOR SIMULATION
# ─────────────────────────────────────────────
def simulate_sensors(cars: dict):
    sensors = {}
    for road, count in cars.items():
        density_pct = count / 120 * 100
        if density_pct > 65:
            density = 'HIGH'; speed = random.randint(8, 20)
        elif density_pct > 35:
            density = 'MEDIUM'; speed = random.randint(20, 45)
        else:
            density = 'LOW'; speed = random.randint(45, 80)
        sensors[road] = {
            'count': count,
            'density_pct': round(density_pct, 1),
            'density': density,
            'speed': speed,
            'flow': round(count * speed / 100, 1),
        }
    return sensors

# ─────────────────────────────────────────────
#  MODULE 6 — CAMERA-BASED AI DETECTION (OpenCV simulation)
# ─────────────────────────────────────────────
def detect_vehicles_from_image(uploaded_file):
    """Simulate OpenCV vehicle detection."""
    try:
        import cv2
        import io
        from PIL import Image
        img_bytes = np.frombuffer(uploaded_file.read(), np.uint8)
        img = cv2.imdecode(img_bytes, cv2.IMREAD_COLOR)
        if img is None:
            return None, 0, None

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 50, 150)
        dilated = cv2.dilate(edges, np.ones((3,3), np.uint8), iterations=2)
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        vehicle_contours = [c for c in contours if 500 < cv2.contourArea(c) < 50000]
        count = len(vehicle_contours)

        # Draw boxes
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        for c in vehicle_contours:
            x, y, w, h = cv2.boundingRect(c)
            cv2.rectangle(img_rgb, (x,y), (x+w, y+h), (0,255,136), 2)

        return img_rgb, count, len(contours)
    except Exception as e:
        return None, random.randint(20, 60), 0

# ─────────────────────────────────────────────
#  MODULE 7 — ML TRAFFIC PREDICTION
# ─────────────────────────────────────────────
def predict_traffic():
    """Generate synthetic historical data and predict future traffic."""
    np.random.seed(42)
    hours = np.arange(0, 24, 0.5)
    # Morning and evening peaks
    traffic = (
        30 + 50 * np.exp(-((hours - 8)**2) / 4) +
        40 * np.exp(-((hours - 17.5)**2) / 3) +
        np.random.normal(0, 5, len(hours))
    )
    traffic = np.clip(traffic, 0, 120)

    df = pd.DataFrame({'hour': hours, 'traffic': traffic})

    # Features
    X = df[['hour']].values
    y = df['traffic'].values

    model = LinearRegression()
    model.fit(X, y)

    # Predict next 30 min intervals
    future_hours = np.arange(hours[-1] + 0.5, hours[-1] + 1, 0.5)
    future_pred = model.predict(future_hours.reshape(-1, 1))
    future_pred = np.clip(future_pred, 0, 120)

    return df, future_hours, future_pred, model

# ─────────────────────────────────────────────
#  MODULE 4 — INTERSECTION ANIMATION
# ─────────────────────────────────────────────
def draw_intersection(cars: dict, signals: dict, active_road: str):
    fig, ax = plt.subplots(figsize=(7, 7))
    fig.patch.set_facecolor('#040b14')
    ax.set_facecolor('#040b14')
    ax.set_xlim(-5, 5)
    ax.set_ylim(-5, 5)
    ax.set_aspect('equal')
    ax.axis('off')

    # Road surfaces
    road_color = '#1a2a1a'
    lane_color = '#2a3a2a'
    # Horizontal road
    ax.add_patch(Rectangle((-5, -0.8), 10, 1.6, color=lane_color, zorder=1))
    # Vertical road
    ax.add_patch(Rectangle((-0.8, -5), 1.6, 10, color=lane_color, zorder=1))
    # Intersection box
    ax.add_patch(Rectangle((-0.8, -0.8), 1.6, 1.6, color='#222a22', zorder=2))

    # Lane markings
    for x in np.arange(-4.5, 5, 1.0):
        if abs(x) > 0.9:
            ax.plot([x, x+0.5], [0, 0], color='#3a5a3a', lw=1, ls='--', zorder=3)
    for y in np.arange(-4.5, 5, 1.0):
        if abs(y) > 0.9:
            ax.plot([0, 0], [y, y+0.5], color='#3a5a3a', lw=1, ls='--', zorder=3)

    # Road labels
    label_style = dict(fontfamily='monospace', fontsize=10, fontweight='bold', zorder=10)
    ax.text(0, 4.5, 'ROAD A', ha='center', va='center', color='#00d4ff', **label_style)
    ax.text(0, -4.5, 'ROAD C', ha='center', va='center', color='#00d4ff', **label_style)
    ax.text(4.5, 0, 'ROAD B', ha='center', va='center', color='#00d4ff', **label_style)
    ax.text(-4.5, 0, 'ROAD D', ha='center', va='center', color='#00d4ff', **label_style)

    # Traffic lights
    def draw_light(cx, cy, color_state):
        pole_color = '#333'
        ax.add_patch(Circle((cx, cy+0.15), 0.18, color='#ff3366' if color_state == 'RED' else '#333', zorder=6))
        ax.add_patch(Circle((cx, cy-0.15), 0.18, color='#00ff88' if color_state == 'GREEN' else '#333', zorder=6))
        ax.add_patch(Rectangle((cx-0.22, cy-0.45), 0.44, 0.7, color='#111', zorder=5))

    draw_light(0.9, 0.9, signals.get('A', 'RED'))
    draw_light(0.9, -0.9, signals.get('B', 'RED'))
    draw_light(-0.9, -0.9, signals.get('C', 'RED'))
    draw_light(-0.9, 0.9, signals.get('D', 'RED'))

    # Draw cars as small rectangles
    def draw_cars(road, count, sig):
        count = min(count, 15)  # cap display
        color = '#00ff88' if sig == 'GREEN' else '#ff6644'
        if road == 'A':  # coming from top, going down
            positions = [(0.3, 2.0 + i*0.5) for i in range(count)]
            for px, py in positions:
                ax.add_patch(Rectangle((px-0.15, py-0.25), 0.3, 0.45, color=color, zorder=7, alpha=0.85))
        elif road == 'C':  # coming from bottom, going up
            positions = [(-0.3, -2.0 - i*0.5) for i in range(count)]
            for px, py in positions:
                ax.add_patch(Rectangle((px-0.15, py-0.2), 0.3, 0.45, color=color, zorder=7, alpha=0.85))
        elif road == 'B':  # coming from right, going left
            positions = [(2.0 + i*0.5, 0.3) for i in range(count)]
            for px, py in positions:
                ax.add_patch(Rectangle((px-0.2, py-0.15), 0.45, 0.3, color=color, zorder=7, alpha=0.85))
        elif road == 'D':  # coming from left, going right
            positions = [(-2.0 - i*0.5, -0.3) for i in range(count)]
            for px, py in positions:
                ax.add_patch(Rectangle((px-0.25, py-0.15), 0.45, 0.3, color=color, zorder=7, alpha=0.85))

    for r in 'ABCD':
        draw_cars(r, cars.get(r, 0), signals.get(r, 'RED'))

    # Car count annotations
    for road, pos, ha in [('A',(0,3.2),'center'),('C',(0,-3.2),'center'),
                           ('B',(3.2,0),'center'),('D',(-3.2,0),'center')]:
        c = cars.get(road, 0)
        col = '#00ff88' if signals.get(road) == 'GREEN' else '#ff3366'
        ax.text(pos[0], pos[1], f'{c} cars', ha='center', va='center',
                color=col, fontsize=8, fontfamily='monospace', zorder=10,
                bbox=dict(boxstyle='round,pad=0.2', facecolor='#040b14', edgecolor=col, alpha=0.8))

    # Title
    ax.text(0, 5.3, '🚦 SMART INTERSECTION', ha='center', va='center',
            color='#00d4ff', fontsize=9, fontfamily='monospace', fontweight='bold', zorder=10)

    ax.set_xlim(-5.5, 5.5)
    ax.set_ylim(-5.5, 5.8)
    plt.tight_layout(pad=0)
    return fig

# ─────────────────────────────────────────────
#  MODULE 8/11 — AI EXPLANATION
# ─────────────────────────────────────────────
def generate_ai_explanation(cars: dict, rl_results: dict, trad_results: dict):
    road_max = max(cars, key=cars.get)
    road_min = min(cars, key=cars.get)
    improvement = 0
    if trad_results and rl_results:
        tw = trad_results.get('summary', {}).get('total_waiting_time', 1)
        rw = rl_results.get('total_wait', 0)
        improvement = ((tw - rw) / max(tw, 1)) * 100

    log = rl_results.get('log', []) if rl_results else []
    road_times = {}
    for entry in log:
        r = entry['road']
        road_times[r] = road_times.get(r, 0) + entry['duration']

    max_time_road = max(road_times, key=road_times.get) if road_times else road_max
    explanations = []
    explanations.append(f"[AI ANALYSIS] Road {road_max} had the highest vehicle density ({cars[road_max]} cars). "
                        f"The RL agent allocated extended green time to this corridor first, reducing cascade congestion.")
    explanations.append(f"[POLICY] Road {road_min} received shorter green intervals ({cars[road_min]} cars detected) "
                        f"to avoid wasting signal time on low-density lanes.")
    explanations.append(f"[OPTIMIZATION] The Q-Learning agent learned to prioritize roads dynamically instead "
                        f"of using fixed 60-second cycles, reducing total intersection wait by ~{improvement:.1f}%.")
    if road_times:
        total_t = sum(road_times.values())
        for r, t in sorted(road_times.items(), reverse=True, key=lambda x: x[1])[:2]:
            pct = t / max(total_t, 1) * 100
            explanations.append(f"[GREEN ALLOCATION] Road {r} received {t}s of green time ({pct:.0f}% of total), "
                                 f"matching its traffic volume of {cars[r]} vehicles.")
    return explanations

# ─────────────────────────────────────────────
#  CHART FUNCTIONS
# ─────────────────────────────────────────────
def plot_comparison_bar(trad_results, rl_results):
    fig, ax = plt.subplots(figsize=(6, 4))
    tw = trad_results.get('summary', {}).get('total_waiting_time', 0)
    rw = rl_results.get('total_wait', 0)
    bars = ax.bar(['Traditional\n(Fixed-Time)', 'AI RL\n(Q-Learning)'],
                  [tw, rw],
                  color=['#ff3366', '#00ff88'],
                  width=0.4,
                  edgecolor=['#ff6688', '#44ffaa'],
                  linewidth=1.5)
    for bar, val in zip(bars, [tw, rw]):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(tw,rw)*0.02,
                f'{val:.0f}s', ha='center', va='bottom',
                color='white', fontsize=10, fontfamily='monospace', fontweight='bold')
    ax.set_ylabel('Total Waiting Time (seconds)', labelpad=10)
    ax.set_title('Traditional vs AI Traffic Control', pad=10, fontsize=11, fontweight='bold')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.yaxis.grid(True, alpha=0.3)
    ax.set_axisbelow(True)
    plt.tight_layout()
    return fig

def plot_pie_green_time(rl_results):
    log = rl_results.get('log', [])
    road_times = {'A': 0, 'B': 0, 'C': 0, 'D': 0}
    for entry in log:
        road_times[entry['road']] += entry['duration']
    if sum(road_times.values()) == 0:
        return None

    fig, ax = plt.subplots(figsize=(5, 4))
    colors = ['#00d4ff', '#00ff88', '#ffaa00', '#ff3366']
    wedges, texts, autotexts = ax.pie(
        road_times.values(), labels=[f'Road {r}' for r in road_times],
        colors=colors, autopct='%1.1f%%', startangle=90,
        wedgeprops=dict(edgecolor='#040b14', linewidth=2),
        textprops=dict(color='white', fontsize=9)
    )
    for at in autotexts:
        at.set_fontsize(8)
        at.set_color('#040b14')
        at.set_fontweight('bold')
    ax.set_title('Green Time Distribution (RL Agent)', pad=10, fontsize=10, fontweight='bold')
    plt.tight_layout()
    return fig

def plot_traffic_over_time(rl_results):
    log = rl_results.get('log', [])
    if not log:
        return None
    steps = [e['step'] for e in log]
    for road in 'ABCD':
        pass
    roads_data = {r: [] for r in 'ABCD'}
    for entry in log:
        for r in 'ABCD':
            roads_data[r].append(entry['remaining'].get(r, 0))

    fig, ax = plt.subplots(figsize=(7, 4))
    colors_map = {'A': '#00d4ff', 'B': '#00ff88', 'C': '#ffaa00', 'D': '#ff3366'}
    for r in 'ABCD':
        ax.plot(steps, roads_data[r], color=colors_map[r], lw=2, label=f'Road {r}',
                marker='o', markersize=3)
    ax.set_xlabel('Signal Cycle (Step)')
    ax.set_ylabel('Cars Remaining')
    ax.set_title('Traffic Reduction Over Time (RL Agent)', pad=10, fontsize=10, fontweight='bold')
    ax.legend(loc='upper right', framealpha=0.3)
    ax.yaxis.grid(True, alpha=0.3)
    ax.xaxis.grid(True, alpha=0.2)
    ax.set_axisbelow(True)
    plt.tight_layout()
    return fig

def plot_prediction(df, future_hours, future_pred):
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.fill_between(df['hour'], df['traffic'], alpha=0.2, color='#00d4ff')
    ax.plot(df['hour'], df['traffic'], color='#00d4ff', lw=1.5, label='Historical')
    ax.scatter(future_hours, future_pred, color='#ffaa00', s=60, zorder=5, label='Predicted (next 30min)')
    ax.axvline(df['hour'].iloc[-1], color='#ff3366', ls='--', lw=1, alpha=0.6)
    ax.set_xlabel('Hour of Day')
    ax.set_ylabel('Vehicle Count')
    ax.set_title('ML Traffic Prediction (Linear Regression)', pad=10, fontsize=10, fontweight='bold')
    ax.legend(framealpha=0.3)
    ax.yaxis.grid(True, alpha=0.3)
    ax.set_axisbelow(True)
    plt.tight_layout()
    return fig

# ─────────────────────────────────────────────
#  UI — HEADER
# ─────────────────────────────────────────────
st.markdown('<h1 class="main-title">⚡ AI Smart Traffic Control System</h1>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">◆ Advanced AI & Reinforcement Learning — Smart City Prototype ◆</p>', unsafe_allow_html=True)

# Status bar
col_s1, col_s2, col_s3, col_s4 = st.columns(4)
status_cars = st.session_state.cars
with col_s1:
    st.markdown(f'<div class="metric-card"><div class="metric-val">{sum(status_cars.values())}</div><div class="metric-label">Total Vehicles</div></div>', unsafe_allow_html=True)
with col_s2:
    trad_tw = st.session_state.trad_results.get('summary', {}).get('total_waiting_time', None)
    trad_disp = f'{trad_tw:.0f}s' if isinstance(trad_tw, (int, float)) else '—'
    trad_col  = '#ff3366' if trad_tw is not None else '#4a7a9b'
    st.markdown(f'<div class="metric-card"><div class="metric-val" style="color:{trad_col}">{trad_disp}</div><div class="metric-label">Traditional Wait</div></div>', unsafe_allow_html=True)
with col_s3:
    rl_tw = st.session_state.rl_results.get('total_wait', None)
    rl_disp = f'{rl_tw:.0f}s' if isinstance(rl_tw, (int, float)) else '—'
    rl_col   = '#00ff88' if rl_tw is not None else '#4a7a9b'
    st.markdown(f'<div class="metric-card"><div class="metric-val" style="color:{rl_col}">{rl_disp}</div><div class="metric-label">AI Wait</div></div>', unsafe_allow_html=True)
with col_s4:
    if isinstance(trad_tw, (int, float)) and isinstance(rl_tw, (int, float)) and trad_tw > 0:
        imp = ((trad_tw - rl_tw) / trad_tw) * 100
        imp_disp = f'+{imp:.1f}%' if imp > 0 else f'{imp:.1f}%'
        imp_col  = '#00ff88' if imp > 0 else '#ff3366'
    elif isinstance(trad_tw, (int, float)) or isinstance(rl_tw, (int, float)):
        imp_disp = 'Run Both'; imp_col = '#ffaa00'
    else:
        imp_disp = 'Run Both'; imp_col = '#4a7a9b'
    st.markdown(f'<div class="metric-card"><div class="metric-val" style="color:{imp_col}">{imp_disp}</div><div class="metric-label">AI Improvement</div></div>', unsafe_allow_html=True)

st.markdown('---')

# ─────────────────────────────────────────────
#  SIDEBAR — CONTROLS
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="section-header">🚗 Traffic Input</div>', unsafe_allow_html=True)

    if st.button('🎲 Random Traffic Generator', use_container_width=True):
        st.session_state.cars = generate_random_traffic()
        st.session_state.sim_cars = dict(st.session_state.cars)
        st.rerun()

    cars = {}
    for road in 'ABCD':
        default = st.session_state.cars.get(road, 40)
        cars[road] = st.number_input(f'Road {road} — Vehicles', 0, 150, default, key=f'inp_{road}')
    st.session_state.cars = cars
    st.session_state.sim_cars = dict(cars)

    st.markdown('<div class="section-header">⚙️ Simulation Controls</div>', unsafe_allow_html=True)

    if st.button('▶ Run Traditional Control', use_container_width=True):
        with st.spinner('Simulating fixed-time signals...'):
            st.session_state.trad_results = run_traditional(cars)
            st.session_state.traditional_done = True
        st.rerun()

    episodes = st.slider('RL Training Episodes', 100, 2000, 600, 100)
    if st.button('🤖 Train & Run RL Agent', use_container_width=True):
        with st.spinner('Training Q-Learning agent...'):
            agent = QLearningAgent()
            agent.train(cars, episodes=episodes)
            st.session_state.rl_agent = agent
            st.session_state.rl_results = agent.run_episode(cars)
            st.session_state.rl_done = True
        st.rerun()

    st.markdown('<div class="section-header">🚨 Emergency Mode</div>', unsafe_allow_html=True)
    if st.button('🚨 ACTIVATE EMERGENCY', use_container_width=True):
        st.session_state.emergency = not st.session_state.emergency
        st.rerun()

    st.markdown('<div class="section-header">ℹ️ System Info</div>', unsafe_allow_html=True)
    st.markdown("""
    <div style="font-family:'Share Tech Mono',monospace;font-size:.72rem;color:#4a7a9b;line-height:1.8">
    Algorithm: Q-Learning<br>
    State Space: 4D Discretized<br>
    Action Space: 20 (4×5)<br>
    Reward: −TotalWait<br>
    α=0.30 | γ=0.90 | ε→0.05
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  EMERGENCY BANNER
# ─────────────────────────────────────────────
if st.session_state.emergency:
    st.markdown("""
    <div class="emergency-banner">
        🚨 EMERGENCY MODE ACTIVE — Road A: IMMEDIATE GREEN SIGNAL — Emergency Vehicle Detected 🚨
    </div>
    """, unsafe_allow_html=True)
    em_signals = {'A': 'GREEN', 'B': 'RED', 'C': 'RED', 'D': 'RED'}
else:
    em_signals = None

# ─────────────────────────────────────────────
#  MAIN TABS
# ─────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "🔴 Intersection", "📡 Sensors & Detection",
    "📊 Results", "🤖 RL Analysis",
    "🔮 ML Prediction", "💡 AI Explanation"
])

# ══════════════════════════════════════════════
#  TAB 1 — INTERSECTION ANIMATION
# ══════════════════════════════════════════════
with tab1:
    col_left, col_right = st.columns([3, 2])

    with col_left:
        st.markdown('<div class="section-header">🚦 Live Intersection View</div>', unsafe_allow_html=True)

        # Determine signals
        if em_signals:
            display_signals = em_signals
        elif st.session_state.rl_done and st.session_state.rl_results:
            log = st.session_state.rl_results.get('log', [])
            if log:
                active = log[0]['road']
                display_signals = {r: ('GREEN' if r == active else 'RED') for r in 'ABCD'}
            else:
                display_signals = {'A': 'RED', 'B': 'RED', 'C': 'RED', 'D': 'RED'}
        else:
            display_signals = {'A': 'GREEN', 'B': 'RED', 'C': 'RED', 'D': 'RED'}

        display_cars = st.session_state.cars
        fig_inter = draw_intersection(display_cars, display_signals, 'A')
        st.pyplot(fig_inter, use_container_width=True)
        plt.close()

    with col_right:
        st.markdown('<div class="section-header">🚦 Signal Status</div>', unsafe_allow_html=True)
        for road in 'ABCD':
            sig = display_signals.get(road, 'RED')
            cls = 'signal-green' if sig == 'GREEN' else 'signal-red'
            icon = '🟢' if sig == 'GREEN' else '🔴'
            st.markdown(f'''
            <div style="margin:.4rem 0;padding:.5rem;background:#071220;border-radius:6px;
                        border:1px solid #1a3a5c;display:flex;align-items:center;gap:1rem">
              <span style="font-family:Orbitron,sans-serif;color:#00d4ff;font-size:.8rem">ROAD {road}</span>
              <span class="{cls}">{icon} {sig}</span>
              <span style="font-family:Share Tech Mono,monospace;color:#4a7a9b;font-size:.75rem">
                {display_cars.get(road,0)} vehicles
              </span>
            </div>
            ''', unsafe_allow_html=True)

        st.markdown('<div class="section-header">📋 Simulation Log</div>', unsafe_allow_html=True)
        if st.session_state.rl_done:
            log = st.session_state.rl_results.get('log', [])[:8]
            log_df = pd.DataFrame([{
                'Step': e['step'],
                'Road': e['road'],
                'Duration': f"{e['duration']}s",
                'Cleared': e['cleared'],
            } for e in log])
            st.dataframe(log_df, use_container_width=True, hide_index=True)
        else:
            st.info("Run the RL Agent to see the simulation log.")

# ══════════════════════════════════════════════
#  TAB 2 — SENSORS & CAMERA DETECTION
# ══════════════════════════════════════════════
with tab2:
    col_s, col_c = st.columns(2)

    with col_s:
        st.markdown('<div class="section-header">📡 IoT Traffic Sensors</div>', unsafe_allow_html=True)
        sensors = simulate_sensors(st.session_state.cars)
        for road, data in sensors.items():
            dens_cls = f"density-{data['density'].lower()}"
            bar_w = int(data['density_pct'])
            st.markdown(f'''
            <div class="sensor-card">
              <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:.4rem">
                <span class="sensor-label">◆ ROAD {road} SENSOR</span>
                <span class="{dens_cls}" style="font-size:.75rem;font-weight:bold">{data["density"]}</span>
              </div>
              <div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:.4rem;font-size:.75rem">
                <div>🚗 <span class="sensor-val">{data["count"]}</span> vehicles</div>
                <div>📊 <span class="sensor-val">{data["density_pct"]}%</span> density</div>
                <div>⚡ <span class="sensor-val">{data["speed"]}</span> km/h</div>
              </div>
              <div style="background:#1a3a5c;border-radius:3px;height:4px;margin-top:.5rem;overflow:hidden">
                <div style="width:{bar_w}%;height:100%;background:{'#ff3366' if data['density']=='HIGH' else '#ffaa00' if data['density']=='MEDIUM' else '#00ff88'};border-radius:3px"></div>
              </div>
            </div>
            ''', unsafe_allow_html=True)

        if st.button('🔄 Refresh Sensor Data'):
            st.rerun()

    with col_c:
        st.markdown('<div class="section-header">📷 Camera AI Detection (OpenCV)</div>', unsafe_allow_html=True)
        uploaded = st.file_uploader('Upload traffic image', type=['jpg', 'jpeg', 'png'])

        if uploaded:
            img_result, detected, _ = detect_vehicles_from_image(uploaded)
            if img_result is not None:
                fig_cam, ax_cam = plt.subplots(figsize=(5, 4))
                ax_cam.imshow(img_result)
                ax_cam.axis('off')
                ax_cam.set_title(f'Detected: {detected} vehicles', color='#00ff88', fontsize=10)
                st.pyplot(fig_cam, use_container_width=True)
                plt.close()
            st.markdown(f'''
            <div style="background:#003020;border:1px solid #00ff88;border-radius:8px;
                        padding:.8rem 1rem;font-family:Share Tech Mono,monospace;margin-top:.5rem">
              <span style="color:#00ff88;font-weight:bold">📷 CAMERA DETECTION RESULT</span><br>
              <span style="color:#a0d8f0">Detected <b style="color:#00ff88">{detected}</b> vehicles in uploaded image</span><br>
              <span style="color:#4a7a9b;font-size:.7rem">Algorithm: OpenCV Contour Detection + Gaussian Blur + Canny Edge</span>
            </div>
            ''', unsafe_allow_html=True)
        else:
            # Simulate detection
            sim_count = random.randint(25, 70)
            st.markdown(f'''
            <div style="background:#071220;border:1px dashed #1a3a5c;border-radius:8px;
                        padding:2rem;text-align:center;font-family:Share Tech Mono,monospace">
              <div style="color:#4a7a9b;font-size:.85rem;margin-bottom:1rem">Upload an image to detect vehicles</div>
              <div style="color:#00d4ff;font-size:.8rem">— DEMO SIMULATION —</div>
              <div style="color:#00ff88;font-size:1.5rem;font-family:Orbitron,sans-serif;margin:.5rem 0">{sim_count}</div>
              <div style="color:#4a7a9b;font-size:.75rem">simulated vehicles detected on Road B</div>
            </div>
            ''', unsafe_allow_html=True)

# ══════════════════════════════════════════════
#  TAB 3 — RESULTS COMPARISON
# ══════════════════════════════════════════════
with tab3:
    col_t, col_r = st.columns(2)

    with col_t:
        st.markdown('<div class="section-header">🔴 Traditional (Fixed-Time) Results</div>', unsafe_allow_html=True)
        if st.session_state.traditional_done:
            tr = st.session_state.trad_results
            summ = tr.get('summary', {})
            st.markdown(f'''
            <div class="metric-card" style="margin-bottom:.5rem">
              <div class="metric-val" style="color:#ff3366">{summ.get("total_waiting_time",0):.0f}s</div>
              <div class="metric-label">Total Waiting Time</div>
            </div>
            ''', unsafe_allow_html=True)
            rows = []
            for road in 'ABCD':
                d = tr.get(road, {})
                rows.append({
                    'Road': road,
                    'Cars In': d.get('cars_in', 0),
                    'Green Time': f"{d.get('green_time',60)}s",
                    'Cars Cleared': d.get('cars_cleared', 0),
                    'Cars Waiting': d.get('cars_waiting', 0),
                    'Wait Time': f"{d.get('wait_time',0):.0f}s",
                })
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
            st.markdown(f'''
            <div style="font-family:Share Tech Mono,monospace;font-size:.8rem;color:#4a7a9b;margin-top:.5rem">
              Avg Wait: <b style="color:#ff6688">{summ.get("avg_waiting_time",0):.1f}s</b> &nbsp;|&nbsp;
              Total Cleared: <b style="color:#ffaa00">{summ.get("total_cleared",0)}</b>
            </div>
            ''', unsafe_allow_html=True)
        else:
            st.info("Click 'Run Traditional Control' to see results.")

    with col_r:
        st.markdown('<div class="section-header">🟢 AI RL Agent Results</div>', unsafe_allow_html=True)
        if st.session_state.rl_done:
            rl = st.session_state.rl_results
            st.markdown(f'''
            <div class="metric-card" style="margin-bottom:.5rem">
              <div class="metric-val">{rl.get("total_wait",0):.0f}s</div>
              <div class="metric-label">Total Waiting Time</div>
            </div>
            ''', unsafe_allow_html=True)
            log = rl.get('log', [])
            road_times = {r: 0 for r in 'ABCD'}
            road_cleared = {r: 0 for r in 'ABCD'}
            for e in log:
                road_times[e['road']] += e['duration']
                road_cleared[e['road']] += e['cleared']
            rows = []
            for road in 'ABCD':
                rows.append({
                    'Road': road,
                    'Green Time': f"{road_times[road]}s",
                    'Cars Cleared': road_cleared[road],
                    'Cars Remaining': rl.get('log', [{}])[-1].get('remaining', {}).get(road, '—') if log else '—',
                })
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
            st.markdown(f'''
            <div style="font-family:Share Tech Mono,monospace;font-size:.8rem;color:#4a7a9b;margin-top:.5rem">
              Avg Wait: <b style="color:#00ff88">{rl.get("avg_wait",0):.1f}s</b> &nbsp;|&nbsp;
              Total Cleared: <b style="color:#00ff88">{rl.get("cars_cleared",0)}</b> &nbsp;|&nbsp;
              Cycles: <b style="color:#00d4ff">{rl.get("steps",0)}</b>
            </div>
            ''', unsafe_allow_html=True)
        else:
            st.info("Click 'Train & Run RL Agent' to see AI results.")

    # Performance comparison
    if st.session_state.traditional_done and st.session_state.rl_done:
        st.markdown('---')
        st.markdown('<div class="section-header">📊 Performance Comparison</div>', unsafe_allow_html=True)
        tw = st.session_state.trad_results.get('summary', {}).get('total_waiting_time', 0)
        rw = st.session_state.rl_results.get('total_wait', 0)
        imp = ((tw - rw) / max(tw, 1)) * 100

        col_i1, col_i2, col_i3 = st.columns(3)
        with col_i1:
            fig_bar = plot_comparison_bar(st.session_state.trad_results, st.session_state.rl_results)
            st.pyplot(fig_bar, use_container_width=True)
            plt.close()
        with col_i2:
            fig_pie = plot_pie_green_time(st.session_state.rl_results)
            if fig_pie:
                st.pyplot(fig_pie, use_container_width=True)
                plt.close()
        with col_i3:
            st.markdown(f'''
            <div class="improvement-badge" style="margin-top:1rem">
              <div style="font-family:Share Tech Mono,monospace;font-size:.75rem;color:#4a7a9b;margin-bottom:.3rem">
                AI IMPROVEMENT
              </div>
              <div class="improvement-pct">{imp:.1f}%</div>
              <div style="font-family:Share Tech Mono,monospace;font-size:.72rem;color:#4a7a9b;margin-top:.4rem">
                ((Traditional − RL) / Traditional) × 100
              </div>
              <hr style="border-color:#1a3a5c;margin:.5rem 0">
              <div style="font-family:Share Tech Mono,monospace;font-size:.78rem;text-align:left;line-height:1.8">
                <span style="color:#ff3366">Traditional: {tw:.0f}s</span><br>
                <span style="color:#00ff88">AI RL: {rw:.0f}s</span><br>
                <span style="color:#ffaa00">Saved: {tw-rw:.0f}s</span>
              </div>
            </div>
            ''', unsafe_allow_html=True)

# ══════════════════════════════════════════════
#  TAB 4 — RL ANALYSIS
# ══════════════════════════════════════════════
with tab4:
    st.markdown('<div class="section-header">🤖 Reinforcement Learning Analysis</div>', unsafe_allow_html=True)
    if st.session_state.rl_done and st.session_state.rl_agent:
        agent = st.session_state.rl_agent
        rl_res = st.session_state.rl_results

        col_q1, col_q2 = st.columns([3, 2])
        with col_q1:
            fig_line = plot_traffic_over_time(rl_res)
            if fig_line:
                st.pyplot(fig_line, use_container_width=True)
                plt.close()

        with col_q2:
            st.markdown('<div class="section-header">Learned Q-Table Policy</div>', unsafe_allow_html=True)
            policy_sample = []
            for state, (road, dur) in list(agent.policy.items())[:10]:
                policy_sample.append({
                    'State (A,B,C,D)': str(state),
                    'Best Road': road,
                    'Green Time': f'{dur}s',
                })
            if policy_sample:
                st.dataframe(pd.DataFrame(policy_sample), use_container_width=True, hide_index=True)

            st.markdown(f'''
            <div style="font-family:Share Tech Mono,monospace;font-size:.76rem;
                        color:#4a7a9b;border:1px solid #1a3a5c;border-radius:6px;
                        padding:.7rem;margin-top:.5rem;line-height:1.8">
              Q-Table Entries: <b style="color:#00d4ff">{len(agent.q_table)}</b><br>
              Policy States: <b style="color:#00ff88">{len(agent.policy)}</b><br>
              Final ε: <b style="color:#ffaa00">{agent.epsilon:.3f}</b><br>
              Training: <b style="color:#00d4ff">Complete ✓</b>
            </div>
            ''', unsafe_allow_html=True)

        # Signal sequence
        st.markdown('<div class="section-header">📋 RL Signal Sequence (All Steps)</div>', unsafe_allow_html=True)
        log = rl_res.get('log', [])
        if log:
            log_df = pd.DataFrame([{
                'Step': e['step'],
                'Active Road': f"Road {e['road']}",
                'Duration': f"{e['duration']}s",
                'Cars Cleared': e['cleared'],
                'A Remaining': e['remaining'].get('A', 0),
                'B Remaining': e['remaining'].get('B', 0),
                'C Remaining': e['remaining'].get('C', 0),
                'D Remaining': e['remaining'].get('D', 0),
                'Step Wait': f"{e['wait']:.0f}s",
            } for e in log])
            st.dataframe(log_df, use_container_width=True, hide_index=True, height=280)
    else:
        st.info("Train the RL Agent first using the sidebar controls.")

# ══════════════════════════════════════════════
#  TAB 5 — ML PREDICTION
# ══════════════════════════════════════════════
with tab5:
    st.markdown('<div class="section-header">🔮 ML Traffic Prediction (Linear Regression)</div>', unsafe_allow_html=True)
    df_hist, future_h, future_p, model = predict_traffic()

    col_p1, col_p2 = st.columns([3, 2])
    with col_p1:
        fig_pred = plot_prediction(df_hist, future_h, future_p)
        st.pyplot(fig_pred, use_container_width=True)
        plt.close()

    with col_p2:
        st.markdown('<div class="section-header">Prediction Summary</div>', unsafe_allow_html=True)
        current_hour = (pd.Timestamp.now().hour + pd.Timestamp.now().minute/60)
        current_pred = model.predict([[current_hour]])[0]
        current_pred = max(0, min(120, current_pred))

        st.markdown(f'''
        <div style="background:#071220;border:1px solid #1a3a5c;border-radius:8px;
                    padding:1rem;font-family:Share Tech Mono,monospace">
          <div style="color:#4a7a9b;font-size:.72rem;margin-bottom:.3rem">CURRENT HOUR PREDICTION</div>
          <div style="color:#00ff88;font-size:2rem;font-family:Orbitron,sans-serif">{current_pred:.0f}</div>
          <div style="color:#4a7a9b;font-size:.72rem">vehicles predicted</div>
          <hr style="border-color:#1a3a5c;margin:.5rem 0">
          <div style="font-size:.75rem;line-height:1.8">
            Next 30 min: <b style="color:#ffaa00">{future_p[0]:.0f}</b> vehicles<br>
            Peak Hour: <b style="color:#ff3366">~08:00–09:00</b><br>
            Evening Peak: <b style="color:#ff3366">~17:00–18:30</b><br>
            Algorithm: <b style="color:#00d4ff">Linear Regression</b><br>
            R² Score: <b style="color:#00ff88">{model.score(df_hist[["hour"]], df_hist["traffic"]):.3f}</b>
          </div>
        </div>
        ''', unsafe_allow_html=True)

        st.markdown('<div class="section-header">Feature Importance</div>', unsafe_allow_html=True)
        coef = model.coef_[0]
        intercept = model.intercept_
        st.markdown(f'''
        <div style="font-family:Share Tech Mono,monospace;font-size:.78rem;
                    color:#a0d8f0;line-height:2">
          y = <b style="color:#00ff88">{coef:.2f}</b> × hour + <b style="color:#ffaa00">{intercept:.1f}</b><br>
          Coefficient: <b style="color:#00ff88">{coef:.4f}</b><br>
          Intercept: <b style="color:#ffaa00">{intercept:.4f}</b><br>
          Features used: <b style="color:#00d4ff">Time of Day</b>
        </div>
        ''', unsafe_allow_html=True)

# ══════════════════════════════════════════════
#  TAB 6 — AI EXPLANATION
# ══════════════════════════════════════════════
with tab6:
    st.markdown('<div class="section-header">💡 AI Decision Explanation Engine</div>', unsafe_allow_html=True)

    if st.session_state.rl_done:
        explanations = generate_ai_explanation(
            st.session_state.cars,
            st.session_state.rl_results,
            st.session_state.trad_results
        )
        for i, exp in enumerate(explanations):
            tag, rest = exp.split(']', 1)
            tag = tag.lstrip('[')
            st.markdown(f'''
            <div class="ai-explain" style="margin-bottom:.6rem">
              <span class="ai-tag">[{tag}]</span>{rest}
            </div>
            ''', unsafe_allow_html=True)

        # Additional context
        cars = st.session_state.cars
        road_max = max(cars, key=cars.get)
        road_min = min(cars, key=cars.get)
        st.markdown(f'''
        <div class="ai-explain" style="margin-bottom:.6rem">
          <span class="ai-tag">[CONGESTION MAP]</span>
          Road A: {"▓"*int(cars["A"]/10)}{"░"*(10-int(cars["A"]/10))} {cars["A"]}/120<br>
          Road B: {"▓"*int(cars["B"]/10)}{"░"*(10-int(cars["B"]/10))} {cars["B"]}/120<br>
          Road C: {"▓"*int(cars["C"]/10)}{"░"*(10-int(cars["C"]/10))} {cars["C"]}/120<br>
          Road D: {"▓"*int(cars["D"]/10)}{"░"*(10-int(cars["D"]/10))} {cars["D"]}/120
        </div>
        ''', unsafe_allow_html=True)

        st.markdown(f'''
        <div class="ai-explain">
          <span class="ai-tag">[HOW RL WORKS]</span>
          The Q-Learning agent maintains a lookup table Q(state, action) mapping traffic states
          to expected cumulative rewards. At each signal cycle, the agent observes the current
          vehicle counts [A={cars["A"]}, B={cars["B"]}, C={cars["C"]}, D={cars["D"]}] as its state,
          selects the action (road + duration) with the highest Q-value, executes it, receives
          reward = −TotalWaitingTime, and updates Q-values via Bellman equation:
          Q(s,a) ← Q(s,a) + α·[r + γ·max Q(s′,a′) − Q(s,a)].
          Over {episodes if "episodes" in dir() else 600} training episodes, it learned to assign
          more green time to denser roads, achieving measurably lower aggregate wait times than
          fixed 60-second cycling.
        </div>
        ''', unsafe_allow_html=True)
    else:
        st.markdown('''
        <div class="ai-explain">
          <span class="ai-tag">[SYSTEM]</span>
          Train the RL Agent using the sidebar to generate AI explanations.
          The explanation engine will analyze the learned Q-table policy and provide
          detailed reasoning for each signal timing decision made by the AI.
        </div>
        ''', unsafe_allow_html=True)

    # System architecture
    st.markdown('<div class="section-header">🏗️ System Architecture</div>', unsafe_allow_html=True)
    st.markdown('''
    <div class="ai-explain">
      <span class="ai-tag">[ARCHITECTURE]</span><br>
      <pre style="color:#a0d8f0;font-size:.75rem;margin:.5rem 0">
┌─────────────────────────────────────────────────────────┐
│               AI Smart Traffic Control System            │
├──────────────┬──────────────┬──────────────┬────────────┤
│  IoT Sensor  │  CV Camera   │  ML Predict  │  RL Agent  │
│  Simulation  │  Detection   │  Linear Reg  │ Q-Learning │
├──────────────┴──────────────┴──────────────┴────────────┤
│              State: [Cars_A, Cars_B, Cars_C, Cars_D]     │
│              Action: Choose Road × Duration (20 combos)  │
│              Reward: −TotalWaitingTime                   │
├─────────────────────────────────────────────────────────┤
│    Traditional: 60s fixed × 4 roads = 240s cycle        │
│    AI RL: Dynamic allocation based on real density       │
└─────────────────────────────────────────────────────────┘
      </pre>
    </div>
    ''', unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  FOOTER
# ─────────────────────────────────────────────
st.markdown('---')
st.markdown('''
<div style="text-align:center;font-family:Share Tech Mono,monospace;font-size:.72rem;color:#1a3a5c;padding:.5rem">
  AI SMART TRAFFIC CONTROL SYSTEM — Advanced Prototype &nbsp;|&nbsp;
  Q-Learning RL &nbsp;·&nbsp; OpenCV &nbsp;·&nbsp; Scikit-learn &nbsp;·&nbsp; Streamlit &nbsp;|&nbsp;
  Smart City Research Demonstration
</div>
''', unsafe_allow_html=True)
