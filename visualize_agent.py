import os

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Logs band karne ke liye

import gymnasium as gym
import tensorflow as tf
import cv2
import numpy as np

# Environment setup
env = gym.make("LunarLander-v3", render_mode="rgb_array")
STATE_SIZE = env.observation_space.shape[0]

# Load the trained model
model = tf.keras.models.load_model("lunar_lander_model.h5")
print("Model loaded from lunar_lander_model.h5")

# Frame skip parameter
FRAME_SKIP = 4  # Har action ko 4 frames tak repeat karenge
RENDER_FREQ = 5  # Har 5 steps pe render karenge

# Visualize the agent
for episode in range(5):
    state = env.reset()[0]
    done = False
    total_reward = 0
    step_count = 0

    while not done:
        # Action predict karo
        action = np.argmax(model.predict(state.reshape(1, -1), verbose=0)[0])

        # Frame skipping: Ek action ko FRAME_SKIP times repeat karo
        for _ in range(FRAME_SKIP):
            next_state, reward, terminated, truncated, _ = env.step(action)
            total_reward += reward
            done = terminated or truncated
            if done:
                break
            state = next_state

        # Har RENDER_FREQ steps pe render karo
        step_count += 1
        if step_count % RENDER_FREQ == 0:
            frame = env.render()
            cv2.imshow("Lunar Lander", frame)
            cv2.waitKey(1)  # Delay 1ms tak kam kiya

    print(f"Test Episode: {episode}, Reward: {total_reward}")

env.close()
cv2.destroyAllWindows()