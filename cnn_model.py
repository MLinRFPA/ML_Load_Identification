import torch
import torch.nn as nn
import torch.nn.functional as F


class CNNModel2c(nn.Module):
    def __init__(self, n_pav, n_freq, n_channels, n_parameter, device):
        super().__init__()

        self.conv1 = nn.Conv2d(n_channels, 8, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(8, 16, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.conv4 = nn.Conv2d(32, 64, kernel_size=3, padding=1)

        self.pool = nn.MaxPool2d(2, 2)
        self.global_pool = nn.AdaptiveAvgPool2d(1)

        self.fc1 = nn.Linear(64, 128)
        self.fc2 = nn.Linear(128, 32)
        self.fc3 = nn.Linear(32, n_parameter)

        self.model_name = "CNNModel2c"
        self.to(device)

        self.total_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"Total trainable parameters in {self.model_name}: {self.total_params}")

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = self.pool(x)
        x = F.relu(self.conv2(x))
        x = self.pool(x)
        x = F.relu(self.conv3(x))
        x = self.pool(x)
        x = F.relu(self.conv4(x))
        x = self.global_pool(x)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x

    def get_model_name(self):
        return self.model_name

    def get_total_params(self):
        return self.total_params

