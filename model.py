import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import os
import numpy as np

class DuelingQNet(nn.Module):
    def __init__(self, grid_channels=1, grid_size=7, vec_size=61, hidden_size=256, output_size=4):
        super().__init__()
        # CNN for the local grid (we'll stack it as 1x7x7)
        self.conv1 = nn.Conv2d(grid_channels, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        conv_out_size = 32 * grid_size * grid_size  # 32*7*7 = 1568

        self.fc_vec = nn.Linear(vec_size, 64)

        combined_size = conv_out_size + 64

        # Dueling streams
        self.value_stream = nn.Sequential(
            nn.Linear(combined_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1)
        )
        self.advantage_stream = nn.Sequential(
            nn.Linear(combined_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, output_size)
        )

    def forward(self, grid, vec):
        # grid shape: (batch, 1, 7, 7) or (1, 7, 7) unsqueezed
        x_grid = F.relu(self.conv1(grid))
        x_grid = F.relu(self.conv2(x_grid))
        x_grid = x_grid.view(x_grid.size(0), -1)   # flatten

        x_vec = F.relu(self.fc_vec(vec))

        x = torch.cat((x_grid, x_vec), dim=1)

        value = self.value_stream(x)
        advantage = self.advantage_stream(x)

        # Combine: Q = V + (A - mean(A))
        q = value + (advantage - advantage.mean(dim=1, keepdim=True))
        return q

    def save(self, file_name='model.pth'):
        model_folder_path = './model'
        if not os.path.exists(model_folder_path):
            os.makedirs(model_folder_path)
        file_name = os.path.join(model_folder_path, file_name)
        torch.save(self.state_dict(), file_name)


class NoisyLinear(nn.Module):
    """Factorised Gaussian Noisy Linear layer (for exploration)"""
    def __init__(self, in_features, out_features, sigma_init=0.5):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight_mu = nn.Parameter(torch.FloatTensor(out_features, in_features))
        self.weight_sigma = nn.Parameter(torch.FloatTensor(out_features, in_features))
        self.bias_mu = nn.Parameter(torch.FloatTensor(out_features))
        self.bias_sigma = nn.Parameter(torch.FloatTensor(out_features))
        self.register_buffer('weight_epsilon', torch.FloatTensor(out_features, in_features))
        self.register_buffer('bias_epsilon', torch.FloatTensor(out_features))
        self.reset_parameters()
        self.sigma_init = sigma_init

    def reset_parameters(self):
        mu_range = 1 / np.sqrt(self.in_features)
        self.weight_mu.data.uniform_(-mu_range, mu_range)
        self.weight_sigma.data.fill_(self.sigma_init * mu_range)
        self.bias_mu.data.uniform_(-mu_range, mu_range)
        self.bias_sigma.data.fill_(self.sigma_init * mu_range)

    def forward(self, x):
        if self.training:
            weight_epsilon = torch.randn_like(self.weight_sigma)
            bias_epsilon = torch.randn_like(self.bias_sigma)
            weight = self.weight_mu + self.weight_sigma * weight_epsilon
            bias = self.bias_mu + self.bias_sigma * bias_epsilon
        else:
            weight = self.weight_mu
            bias = self.bias_mu
        return F.linear(x, weight, bias)

    def sample_noise(self):
        # Not needed with factorised noise per forward pass
        pass


# We'll keep QTrainer as is – only the loss computation changes (see agent.py)
class QTrainer:
    # same as before, but now we'll modify training code to use Double DQN + PER + multi-step
    # So we keep the init and train_step signature, but reimplement the training logic in the agent.
    def __init__(self, model, lr, gamma, target_model=None):
        self.lr = lr
        self.gamma = gamma
        self.model = model
        self.target_model = target_model if target_model is not None else model
        self.optimizer = optim.Adam(model.parameters(), lr=self.lr)
        self.criterion = nn.SmoothL1Loss()

    def train_step(self, states, actions, rewards, next_states, dones, weights=None):
        # This will be called with batches; we'll do Double DQN + PER
        pass  # implementation will be in the agent