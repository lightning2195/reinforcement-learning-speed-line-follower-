import gymnasium as gym
from gymnasium import spaces
import numpy as np
import mujoco

class SprinterLineFollowerEnv(gym.Env):
    metadata = {'render_modes': ['human', 'rgb_array'], 'render_fps': 100}

    def __init__(self, xml_file_path="sprinter_robot.xml", max_episode_steps=1000):
        super().__init__()
        # Load the MuJoCo model
        self.model = mujoco.MjModel.from_xml_path(xml_file_path)
        self.data = mujoco.MjData(self.model)

        # --- Cache IDs and create buffers ---
        self.line_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "line")
        self.sensor_ids = []
        self.site_ids = []
        for i in range(16):
            sensor_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, f"sensor_{i+1}")
            site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, f"sensor_site_{i+1}")
            if sensor_id == -1 or site_id == -1:
                raise ValueError(f"Could not find sensor_{i+1} or sensor_site_{i+1} in XML")
            self.sensor_ids.append(sensor_id)
            self.site_ids.append(site_id)

        self.geomid_buffer = np.array([-1], dtype=np.int32)
        self.ray_dir = np.array([0, 0, -1])
        self.sensor_start_adr = self.model.sensor_adr[self.sensor_ids[0]]
        # --- End of ID caching ---

        # Set the sensor callback
        mujoco.set_mjcb_sensor(self._sensor_callback)

        # Define action and observation spaces
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(16,), dtype=np.float32)

        # Cache other IDs for performance
        self.chassis_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "chassis")
        self.left_motor_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "left_motor")
        self.right_motor_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "right_motor")
        self.ground_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "ground")
        self.left_wheel_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "left_wheel_geom")
        self.right_wheel_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "right_wheel_geom")

        # Store original values for domain randomization
        self.original_chassis_mass = self.model.body_mass[self.chassis_body_id]
        self.original_ground_friction = self.model.geom_friction[self.ground_geom_id].copy()
        self.original_wheel_friction = self.model.geom_friction[self.left_wheel_geom_id].copy()
        self.original_motor_gain = self.model.actuator_gainprm[self.left_motor_id, 0]

        self.max_episode_steps = max_episode_steps
        self.step_count = 0

    def _sensor_callback(self, model, data, stage):
        if stage != mujoco.mjtStage.mjSTAGE_ACC:
            return

        for i in range(16):
            site_pos = data.site_xpos[self.site_ids[i]]
            mujoco.mj_ray(model, data, site_pos, self.ray_dir, None, 1, -1, self.geomid_buffer)
            sensor_address = model.sensor_adr[self.sensor_ids[i]]

            if self.geomid_buffer[0] == self.line_geom_id:
                data.sensordata[sensor_address] = 1.0
            else:
                data.sensordata[sensor_address] = 0.0

            self.geomid_buffer[0] = -1

    def step(self, action):
        # Apply action to motors
        self.data.ctrl[self.left_motor_id] = action[0]
        self.data.ctrl[self.right_motor_id] = action[1]

        # Step the simulation
        mujoco.mj_step(self.model, self.data)
        self.step_count += 1

        # Get observation
        observation = self.data.sensordata[self.sensor_start_adr : self.sensor_start_adr + 16].copy()
        observation += self.np_random.normal(0, 0.05, size=observation.shape)
        observation = np.clip(observation, 0, 1)

        # Calculate reward and terminated flag
        reward, terminated = self._calculate_reward(observation)

        # Check for truncation
        truncated = self.step_count >= self.max_episode_steps
        info = {}
        return observation, reward, terminated, truncated, info

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._apply_domain_randomization()
        mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_forward(self.model, self.data) # Run a forward pass to update sensors
        self.step_count = 0
        observation = self.data.sensordata[self.sensor_start_adr : self.sensor_start_adr + 16].copy()
        info = {}
        return observation, info

    def render(self):
        pass

    def close(self):
        pass

    def _calculate_reward(self, observation):
        reward = 0
        terminated = False

        # 1. Speed Reward
        forward_velocity = self.data.cvel[self.chassis_body_id, 0]
        reward += forward_velocity * 0.1

        # 2. Time Penalty
        reward -= 0.01

        # 3. Line Following Penalty
        sensor_weights = np.linspace(-1.0, 1.0, 16)
        line_error = np.sum(observation * sensor_weights) / np.sum(observation) if np.sum(observation) > 0 else 0
        reward -= abs(line_error) * 0.5

        # 4. Termination Penalty
        if np.sum(observation) < 0.05:
            reward -= 100.0
            terminated = True

        return reward, terminated

    def _apply_domain_randomization(self):
        # Randomize chassis mass
        mass_factor = self.np_random.uniform(0.85, 1.15)
        self.model.body_mass[self.chassis_body_id] = self.original_chassis_mass * mass_factor

        # Randomize ground friction
        friction_factor = self.np_random.uniform(0.8, 1.2)
        self.model.geom_friction[self.ground_geom_id, 0] = self.original_ground_friction[0] * friction_factor

        # Randomize wheel friction
        wheel_friction_factor = self.np_random.uniform(0.7, 1.3)
        self.model.geom_friction[self.left_wheel_geom_id, 0] = self.original_wheel_friction[0] * wheel_friction_factor
        self.model.geom_friction[self.right_wheel_geom_id, 0] = self.original_wheel_friction[0] * wheel_friction_factor

        # Randomize motor gain
        gain_factor = self.np_random.uniform(0.9, 1.1)
        self.model.actuator_gainprm[self.left_motor_id, 0] = self.original_motor_gain * gain_factor
        self.model.actuator_gainprm[self.right_motor_id, 0] = self.original_motor_gain * gain_factor

        # Randomize visuals
        self.model.geom_rgba[self.line_geom_id] = self.np_random.uniform([0,0,0,1], [0.2,0.2,0.2,1])
        self.model.geom_rgba[self.ground_geom_id] = self.np_random.uniform([0.7,0.8,0.7,1], [0.9,1.0,0.9,1])
