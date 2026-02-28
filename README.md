# 🚦 AI Smart Traffic Control System — Advanced Version

A complete smart city traffic simulation with AI and Reinforcement Learning.

## 🚀 Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the app
streamlit run app.py
```

## 📦 Requirements
- Python 3.9+
- See requirements.txt

## 🧩 Modules
| Module | Description |
|--------|-------------|
| 1 | Traffic Generator (manual + random) |
| 2 | Traditional Fixed-Time Signal Control |
| 3 | Q-Learning RL Agent |
| 4 | Live Intersection Animation |
| 5 | IoT Sensor Simulation |
| 6 | OpenCV Camera Detection |
| 7 | ML Traffic Prediction |
| 8 | Performance Comparison |
| 9 | Visual Signal Display |
| 10 | Emergency Mode |
| 11 | AI Explanation Engine |
| 12 | Real-Time Dashboard |

## 🎯 How to Use
1. **Set traffic** via sidebar sliders or click "Random Traffic Generator"
2. **Run Traditional** to simulate fixed-time signals
3. **Train & Run RL Agent** (adjust episodes 100–2000)
4. **Compare results** in the Results tab
5. **Upload an image** in Sensors & Detection for OpenCV demo
6. **Activate Emergency Mode** to see Road A get immediate green

## 🧠 Algorithm
- **Q-Learning** with ε-greedy exploration
- State: 4D discretized vehicle counts (5 buckets each)
- Actions: 4 roads × 5 durations = 20 action space
- Reward: −TotalWaitingTime
- Parameters: α=0.30, γ=0.90, ε→0.05
