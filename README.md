# 🤖 Robot Trainer

A customizable and configurable platform for training robots in MuJoCo simulation, with real-time web dashboard monitoring and deployment to Raspberry Pi Pico.

![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)
![MuJoCo](https://img.shields.io/badge/MuJoCo-3.0+-green.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)

## ✨ Features

- **🔧 Configurable Robots**: Define robots via YAML configurations - specify links, joints, servos, and sensors
- **🎮 MuJoCo Simulation**: High-fidelity physics simulation for reliable sim-to-real transfer  
- **🧠 PPO Training**: Custom lightweight PPO implementation optimized for small neural networks
- **📊 Real-time Dashboard**: Web-based monitoring on port 1306 with live video and metrics
- **📦 Pico Deployment**: Export trained models to C code for Raspberry Pi Pico (~2KB int8)
- **⚡ Parallel Training**: Train with multiple environments simultaneously

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/thomasvunguyen/robot-trainer.git
cd robot-trainer

# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # Linux/Mac
# or: venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt
pip install -e .
```

### Build a Robot

```bash
# Generate MuJoCo MJCF from robot config
python build_robot.py --config configs/robots/bipedal_lower.yaml

# Output: generated/mjcf/bipedal_lower.xml
```

### Train the Robot

```bash
# Start training with dashboard
python train.py --robot bipedal_lower --env flat_ground --device cpu

# Training options
python train.py --robot bipedal_lower --steps 1000000 --num-envs 16

# Open dashboard at http://localhost:1306
```

### Export for Pico

```bash
# Export trained model to C code
python export_model.py --checkpoint checkpoints/bipedal_lower/best.pt

# Output: 
#   generated/models/policy.onnx
#   pico/src/model_weights.h
#   pico/src/policy_inference.c
```

## 📁 Project Structure

```
robot-trainer/
├── configs/
│   ├── robots/          # Robot YAML definitions
│   │   └── bipedal_lower.yaml
│   ├── environments/    # Environment configurations
│   │   └── flat_ground.yaml
│   └── training/        # Training hyperparameters
│       └── ppo_pico.yaml
├── src/
│   ├── builder/         # YAML → MJCF conversion
│   ├── envs/            # Gymnasium environments
│   ├── training/        # PPO implementation
│   ├── dashboard/       # Web dashboard
│   └── export/          # Model export pipeline
├── pico/                # Raspberry Pi Pico code
│   ├── src/
│   │   ├── sensors/     # MPU6050, FSR drivers
│   │   ├── actuators/   # PCA9685 servo driver
│   │   └── main.c       # Control loop
│   └── CMakeLists.txt
├── generated/           # Generated MJCF and models
├── checkpoints/         # Training checkpoints
├── recordings/          # Episode recordings
├── build_robot.py       # Robot builder CLI
├── train.py             # Training CLI
└── export_model.py      # Export CLI
```

## 🔧 Robot Configuration

Define robots in YAML with links, servos, and sensors:

```yaml
robot:
  name: my_robot
  type: bipedal
  
  links:
    - name: pelvis
      geometry:
        type: box
        size: [0.15, 0.08, 0.06]
      mass: 0.8
    
    - name: thigh_left
      parent: pelvis
      geometry:
        type: capsule
        radius: 0.02
        length: 0.15
      mass: 0.2

  servos:
    - id: hip_left
      type: MG996R
      parent_link: pelvis
      child_link: thigh_left
      axis: [-1, 0, 0]
      
  sensors:
    - id: imu
      type: MPU6050
      link: pelvis
```

## 📊 Training Configuration

Configure PPO hyperparameters and network architecture:

```yaml
training:
  hyperparameters:
    learning_rate: 3.0e-4
    gamma: 0.99
    gae_lambda: 0.95
    clip_epsilon: 0.2
    n_steps: 2048
    n_epochs: 10
    batch_size: 64

  network:
    hidden_layers: [32, 32]  # Small for Pico
    activation: relu

  environment:
    num_envs: 8
    seed: 42

  dashboard:
    enabled: true
    port: 1306
```

## 🎯 Reward Configuration

Define composable reward functions:

```yaml
rewards:
  forward_velocity:
    weight: 1.0
    target_velocity: 0.5
    direction: [0, 1, 0]
    
  upright_bonus:
    weight: 0.3
    reference_link: pelvis
    tolerance_deg: 30
    
  energy_penalty:
    weight: -0.01
    measure: action_squared
```

## 📈 Web Dashboard

The training dashboard provides real-time monitoring:

- **Live Video**: Watch the robot training in the simulation
- **Metrics**: Track reward, episode length, policy loss, value loss
- **Charts**: Visualize training progress over time

Access at `http://localhost:1306` during training.

## 🔌 Pico Deployment

### Hardware Requirements

- Raspberry Pi Pico
- PCA9685 16-channel servo driver
- MPU6050 IMU
- Hobby servos (SG90, MG996R, etc.)
- Force sensitive resistors (optional)

### Wiring

```
Pico GPIO 0 (SDA) → PCA9685 SDA, MPU6050 SDA
Pico GPIO 1 (SCL) → PCA9685 SCL, MPU6050 SCL
Pico GPIO 26 (ADC0) → FSR Left
Pico GPIO 27 (ADC1) → FSR Right
```

### Building for Pico

```bash
cd pico

# Set Pico SDK path
export PICO_SDK_PATH=/path/to/pico-sdk

# Build
mkdir build && cd build
cmake ..
make

# Flash (hold BOOTSEL and plug in Pico)
cp robot_brain.uf2 /media/your-username/RPI-RP2/
```

## 🧪 Model Size Estimation

The policy network is designed to fit on Pico's 264KB SRAM:

| Architecture | Parameters | Float32 | Int8 |
|--------------|------------|---------|------|
| 20→32→32→6   | ~1,500     | 6 KB    | 1.5 KB |
| 20→64→64→6   | ~5,500     | 22 KB   | 5.5 KB |
| 20→32→32→12  | ~2,100     | 8.4 KB  | 2.1 KB |

## 📚 API Reference

### RobotBuilder

```python
from src.builder import RobotBuilder, MJCFGenerator

builder = RobotBuilder(catalog_dir="src/builder/catalog")
spec = builder.build("configs/robots/my_robot.yaml")

generator = MJCFGenerator()
mjcf_xml = generator.generate(spec)
```

### RobotEnv

```python
from src.envs import RobotEnv, make_robot_env

# From paths
env = RobotEnv(
    mjcf_path="generated/mjcf/my_robot.xml",
    env_config_path="configs/environments/flat_ground.yaml",
    render_mode="rgb_array"
)

# Or use factory
env = make_robot_env("my_robot", "flat_ground")
```

### Trainer

```python
from src.training import Trainer

trainer = Trainer(
    env_fn=lambda: make_robot_env("my_robot"),
    config_path="configs/training/ppo_pico.yaml",
    device="cuda"
)
trainer.train(total_timesteps=1_000_000)
```

### Export

```python
from src.export import export_to_onnx, export_to_c
import torch

checkpoint = torch.load("checkpoints/best.pt")
model.load_state_dict(checkpoint["model_state_dict"])

export_to_onnx(model, obs_dim=20, action_dim=6, output_path="model.onnx")
export_to_c(model, output_dir="pico/src", quantize=True)
```

## 🤝 Contributing

Contributions are welcome! Please read our contributing guidelines first.

## 📄 License

MIT License - see [LICENSE](LICENSE) for details.

## 🙏 Acknowledgments

- [MuJoCo](https://mujoco.org/) - Physics simulation
- [Gymnasium](https://gymnasium.farama.org/) - RL environment interface
- [PyTorch](https://pytorch.org/) - Deep learning framework
- [Raspberry Pi Pico SDK](https://github.com/raspberrypi/pico-sdk) - Embedded development