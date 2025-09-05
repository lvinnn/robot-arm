# Reinforcement Learning for Robotic Manipulation
This project contains code for training a reinforcement learning agent to control a simulated robot arm in a simulated kitchen environment. The agent uses the Soft Actor-Critic (SAC) algorithm, a state-of-the off-policy actor-critic method known for its sample efficiency and stability.

The goal of the project was to understand the end-to-end process of framing a robotics task as a Markov Decision Process (MDP), implementing a RL algorithm, and training a policy that starts off with my own generated data.

### Results:

The agent successfully learned to push a kettle to its designated stove burner, and also to open the microwave door.

![pushing kettle to top left stove](assets/kettle.gif)
![opening microwave door](assets/microwavedoor.gif)