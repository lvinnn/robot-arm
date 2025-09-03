import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
import os

LOG_SIG_MAX = 2
LOG_SIG_MIN = -20
epsilon = 1e-6


# calls when self.apply(weight_init_) is run
# initializes the weights of each layer in model m
def weight_init_(m):
    if isinstance(m, nn.Linear):
        torch.nn.init.xavier_uniform_(m.weight, gain=1) # 1 is default scaling factor
        torch.nn.init.constant_(m.bias, 0) # 0 bias is standard, we dont need special variance control


# the policy decides the best action distribution for each state
class Policy(nn.Module):
    # hidden_dim is the size of the hidden dimension. the bigger the slower and risk of overfitting. 256 is prob standard
    # num_inputs: stuff like joint angles or whatever
    # action_space: the set of all effective actions of the agent
    def __init__(self, num_inputs, num_actions, hidden_dim, action_space=None, checkpoint_dir='checkpoints', name='policy_network'):
        super(Policy, self).__init__()

        # two hidden layers
        # two layers is standard in RL: 1 gives linear transform only, 2 adds non-linear mapping
        self.linear1 = nn.Linear(num_inputs, hidden_dim)
        self.linear2 = nn.Linear(hidden_dim, hidden_dim)

        # the mean and std functions that forward uses
        self.mean_linear = nn.Linear(hidden_dim, num_actions)
        self.log_std_linear = nn.Linear(hidden_dim, num_actions)

        self.name = name
        self.checkpoint_dir = checkpoint_dir
        self.checkpoint_file = os.path.join(self.checkpoint_dir, name)

        self.apply(weight_init_)

        # action rescaling
        # tanh is -1 to 1, so we want to scale it up to the action space
        if action_space is None:
            self.action_scale = torch.tensor(1.)
            self.action_bias = torch.tensor(0.)
        else:
            self.action_scale = torch.FloatTensor(
                (action_space.high - action_space.low)/2
            )
            self.action_bias = torch.FloatTensor(
                (action_space.high + action_space.low)/2
            )

    # transforms the state through some hidden layers into some abstract vectors with data
    # then turns those into the mean and log_std vectors through the next two linear functions
    # input: state (vector with num_inputs dimension)
    # output: mean and log_std as vectors with num_actions dimensions
    def forward(self, state):
        x = F.relu(self.linear1(state))
        x = F.relu(self.linear2(x))
        mean = self.mean_linear(x)
        log_std = self.log_std_linear(x)
        log_std = torch.clamp(log_std, min=LOG_SIG_MIN, max=LOG_SIG_MAX)

        return mean, log_std
    
    # takes in a state, randomly samples an action from the learned probability distribution (policy)
    # Applies a tanh transformation and rescales the action
    # Calculates the log-probability of the sampled action (credit given for success or failure, important for gradient updates)
    # returns the action to take, its log-probability, the mean
    def sample(self, state):
        mean, log_std = self.forward(state)
        std = log_std.exp()
        normal = Normal(mean, std)
        x_t = normal.rsample()
        y_t = torch.tanh(x_t)
        action = y_t * self.action_scale + self.action_bias
        log_prob = normal.log_prob(x_t)
        log_prob -= torch.log(self.action_scale * (1-y_t.pow(2)) + epsilon)
        log_prob = log_prob.sum(1, keepdim=True)
        mean = torch.tanh(mean) * self.action_scale + self.action_bias

        return action, log_prob, mean
    
    # moves the extra tensors we defined to device (cpu or cuda)
    def to(self, device):
        self.action_scale = self.action_scale.to(device)
        self.action_bias = self.action_bias.to(device)
        return super(Policy, self).to(device) # move the weights, buffers, etc

    def save_checkpoint(self):
        torch.save(self.state_dict(), self.checkpoint_file)

    def load_checkpoint(self):
        self.load_state_dict(torch.load(self.checkpoint_file))


# the critic estimates the q values of each state-action pair
class Critic(nn.Module):
    def __init__(self, num_inputs, num_actions, hidden_dim, checkpoint_dir='checkpoints', name='critic_network'):
        super(Critic, self).__init__()

        # Q1 architecture
        self.linear1 = nn.Linear(num_inputs + num_actions, hidden_dim)
        self.linear2 = nn.Linear(hidden_dim, hidden_dim)
        self.output1 = nn.Linear(hidden_dim, 1)

        # Q2 architecture
        self.linear3 = nn.Linear(num_inputs + num_actions, hidden_dim)
        self.linear4 = nn.Linear(hidden_dim, hidden_dim)
        self.output2 = nn.Linear(hidden_dim, 1)

        self.name = name
        self.checkpoint_dir = checkpoint_dir
        self.checkpoint_file = os.path.join(self.checkpoint_dir, name)

        self.apply(weight_init_)

    # outputs q1 and q2 values: two different estimates of how good the action is given the state
    # output is a scalar value
    def forward(self, state, action):
        xu = torch.cat([state, action], 1)

        x1 = F.relu(self.linear1(xu))
        x1 = F.relu(self.linear2(x1))
        x1 = self.output1(x1)

        x2 = F.relu(self.linear3(xu))
        x2 = F.relu(self.linear4(x2))
        x2 = self.output2(x2)

        return x1, x2
    
    def save_checkpoint(self):
        torch.save(self.state_dict(), self.checkpoint_file)

    def load_checkpoint(self):
        self.load_state_dict(torch.load(self.checkpoint_file))