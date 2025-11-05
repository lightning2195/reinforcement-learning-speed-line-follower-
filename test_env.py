from sprinter_line_follower_env import SprinterLineFollowerEnv

def main():
    env = SprinterLineFollowerEnv()
    observation, info = env.reset()

    for _ in range(1000):
        action = env.action_space.sample()  # Random action
        observation, reward, terminated, truncated, info = env.step(action)

        if terminated or truncated:
            observation, info = env.reset()

    env.close()
    print("Test complete.")

if __name__ == "__main__":
    main()
