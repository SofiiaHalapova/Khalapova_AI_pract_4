import numpy as np
import torch
import torch.nn as nn

from VAE.VAEDecoder import VAEDecoder
from VAE.VAEEncoder import VAEEncoder

np.random.seed(42)
torch.manual_seed(42)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class VAE(nn.Module):
    """Варіаційний автоенкодер"""

    def __init__(self, latent_dim=32):
        super(VAE, self).__init__()
        self.latent_dim = latent_dim

        self.encoder = VAEEncoder(latent_dim)
        self.decoder = VAEDecoder(latent_dim)

    def reparameterize(self, mean, logvar):
        """Reparameterization trick"""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mean + eps * std

    def forward(self, x):
        mean, logvar = self.encoder(x)
        z = self.reparameterize(mean, logvar)
        reconstruction = self.decoder(z)
        return reconstruction, mean, logvar

    def generate(self, num_samples=1):
        """Генерація нових патернів"""
        with torch.no_grad():
            z = torch.randn(num_samples, self.latent_dim).to(device)
            samples = self.decoder(z)
        return samples

    def interpolate(self, x1, x2, steps=10):
        """Інтерполяція між двома патернами"""
        with torch.no_grad():
            x1 = x1.to(device)
            x2 = x2.to(device)

            mean1, _ = self.encoder(x1)
            mean2, _ = self.encoder(x2)

            interpolations = []
            for alpha in np.linspace(0, 1, steps):
                z_interp = mean1 * (1 - alpha) + mean2 * alpha
                img = self.decoder(z_interp)
                interpolations.append(img.cpu())

        return interpolations




