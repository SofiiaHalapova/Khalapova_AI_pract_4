import torch.nn as nn
import torch.nn.functional as F


class VAEEncoder(nn.Module):
    """Енкодер для VAE"""

    def __init__(self, latent_dim=32):
        super(VAEEncoder, self).__init__()

        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1)
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1)

        self.fc = nn.Linear(256 * 4 * 4, 512)
        self.fc_mean = nn.Linear(512, latent_dim)
        self.fc_logvar = nn.Linear(512, latent_dim)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = F.relu(self.conv4(x))

        x = x.view(x.size(0), -1)
        x = F.relu(self.fc(x))

        z_mean = self.fc_mean(x)
        z_logvar = self.fc_logvar(x)

        return z_mean, z_logvar