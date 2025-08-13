import gymnasium as gym
import cv2
import random

# Environment banao
env = gym.make("LunarLander-v3", render_mode="rgb_array")

# 5 episodes chalao
for episode in range(5):
    done = False
    state = env.reset()[0]  # Initial state lo
    while not done:
        # Render karo aur dikhao
        frame = env.render()
        cv2.imshow("Lunar Lander", frame)
        cv2.waitKey(50)  # 50ms delay

        # Random action chuno (0-3)
        action = random.randint(0, 3)

        # Action apply karo
        state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated  # Episode khatam hua ya nahi

# Cleanup
env.close()
cv2.destroyAllWindows()