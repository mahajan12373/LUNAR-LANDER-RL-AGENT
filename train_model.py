import os

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Logs band karne ke liye

import gymnasium as gym
import numpy as np
import tensorflow as tf
from collections import deque
import random

# Hyperparameters
EPISODES = 500  # Training ke liye zyada episodes
GAMMA = 0.99
EPSILON = 1.0
EPSILON_MIN = 0.01
EPSILON_DECAY = 0.99  # Faster decay taaki exploitation zyada ho
LEARNING_RATE = 0.0005  # Thodi kam kiya stability ke liye
BATCH_SIZE = 64  # Badhaya taaki training robust ho
MEMORY_SIZE = 10000  # Badi memory taaki zyada experience store ho
REPLAY_FREQ = 4  # Har 4 steps pe replay

env = gym.make("LunarLander-v3")  # v3 use kar rahe hain jaise visualize mein
STATE_SIZE = env.observation_space.shape[0]
ACTION_SIZE = env.action_space.n

memory = deque(maxlen=MEMORY_SIZE)


def build_model():
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(STATE_SIZE,)),
        tf.keras.layers.Dense(64, activation='relu'),  # Bada network
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.Dense(ACTION_SIZE, activation='linear')
    ])
    model.compile(loss=tf.keras.losses.MeanSquaredError(),
                  optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
                  metrics=['mse'])
    return model


model = build_model()
target_model = build_model()
target_model.set_weights(model.get_weights())


def remember(state, action, reward, next_state, done):
    memory.append((state, action, reward, next_state, done))


def get_action(state):
    if np.random.rand() <= EPSILON:
        return env.action_space.sample()
    q_values = model.predict(state.reshape(1, -1), verbose=0)
    return np.argmax(q_values[0])


def replay():
    if len(memory) < BATCH_SIZE:
        return
    batch = random.sample(memory, BATCH_SIZE)
    states = np.array([experience[0] for experience in batch])
    actions = np.array([experience[1] for experience in batch])
    rewards = np.array([experience[2] for experience in batch])
    next_states = np.array([experience[3] for experience in batch])
    dones = np.array([experience[4] for experience in batch])

    targets = model.predict(states, verbose=0)
    target_next = target_model.predict(next_states, verbose=0)

    for i in range(BATCH_SIZE):
        if dones[i]:
            targets[i][actions[i]] = rewards[i]
        else:
            targets[i][actions[i]] = rewards[i] + GAMMA * np.max(target_next[i])

    model.fit(states, targets, epochs=1, verbose=0)


def update_target():
    target_model.set_weights(model.get_weights())


step_count = 0
for episode in range(EPISODES):
    state = env.reset()[0]
    total_reward = 0
    done = False

    while not done:
        action = get_action(state)
        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        total_reward += reward

        remember(state, action, reward, next_state, done)

        step_count += 1
        if step_count % REPLAY_FREQ == 0:
            replay()

        state = next_state

    if EPSILON > EPSILON_MIN:
        EPSILON *= EPSILON_DECAY
    if episode % 10 == 0:
        update_target()

    print(f"Episode: {episode}, Reward: {total_reward}, Epsilon: {EPSILON:.3f}")

model.save("lunar_lander_model.h5")
print("Model saved as lunar_lander_model.h5")
env.close()