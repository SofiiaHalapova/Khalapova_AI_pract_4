import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim

np.random.seed(42)
torch.manual_seed(42)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class MetricsCalculator():

    def vae_loss(self, reconstruction, x, mean, logvar):
        """Функція втрат для VAE"""
        # Reconstruction loss
        recon_loss = F.binary_cross_entropy(reconstruction, x, reduction='sum')

        # KL divergence
        kl_loss = -0.5 * torch.sum(1 + logvar - mean.pow(2) - logvar.exp())

        return recon_loss + kl_loss

    def train_vae(self, vae, train_loader, epochs=30, learning_rate=1e-3):
        """Навчання VAE"""
        optimizer = optim.Adam(vae.parameters(), lr=learning_rate)

        vae.train()
        losses = []

        for epoch in range(epochs):
            total_loss = 0
            for batch_idx, data in enumerate(train_loader):
                data = data.to(device)

                optimizer.zero_grad()

                reconstruction, mean, logvar = vae(data)
                loss = self.vae_loss(reconstruction, data, mean, logvar)

                loss.backward()
                optimizer.step()

                total_loss += loss.item()

            avg_loss = total_loss / len(train_loader.dataset)
            losses.append(avg_loss)

            if (epoch + 1) % 5 == 0:
                print(f'Епоха [{epoch + 1}/{epochs}], Loss: {avg_loss:.4f}')

        return losses

    def explore_latent_space(self, vae, n=15, digit_size=64):
        """Дослідження латентного простору"""
        figure = np.zeros((digit_size * n, digit_size * n))

        grid_x = np.linspace(-3, 3, n)
        grid_y = np.linspace(-3, 3, n)[::-1]

        with torch.no_grad():
            for i, yi in enumerate(grid_y):
                for j, xi in enumerate(grid_x):
                    z_sample = torch.zeros(1, vae.latent_dim).to(device)
                    z_sample[0, 0] = xi
                    z_sample[0, 1] = yi

                    x_decoded = vae.decoder(z_sample)
                    digit = x_decoded[0, 0].cpu().numpy()

                    figure[i * digit_size: (i + 1) * digit_size,
                    j * digit_size: (j + 1) * digit_size] = digit

        return figure

    def visualize_results(self, vae, x_train, save_path='vae_results.png'):
        """Візуалізація результатів"""
        plt.figure(figsize=(20, 12))

        vae.eval()

        # 1. Оригінальні патерни
        ax1 = plt.subplot(3, 4, 1)
        indices = np.random.choice(len(x_train), 16, replace=False)
        samples = x_train[indices]
        grid = np.concatenate([np.concatenate(samples[i * 4:(i + 1) * 4], axis=1) for i in range(4)], axis=0)
        ax1.imshow(grid, cmap='gray')
        ax1.set_title('Оригінальні патерни', fontsize=12, fontweight='bold')
        ax1.axis('off')

        # 2. Згенеровані патерни
        ax2 = plt.subplot(3, 4, 2)
        generated = vae.generate(16).cpu().numpy()
        grid = np.concatenate([np.concatenate(generated[i * 4:(i + 1) * 4, 0], axis=1) for i in range(4)], axis=0)
        ax2.imshow(grid, cmap='gray')
        ax2.set_title('Згенеровані патерни', fontsize=12, fontweight='bold')
        ax2.axis('off')

        # 3. Реконструкція
        ax3 = plt.subplot(3, 4, 3)
        test_samples = torch.FloatTensor(x_train[:8]).unsqueeze(1).to(device)
        with torch.no_grad():
            reconstructed, _, _ = vae(test_samples)
        reconstructed = reconstructed.cpu().numpy()[:, 0]

        comparison = np.concatenate([
            np.concatenate(x_train[:4], axis=1),
            np.concatenate(reconstructed[:4], axis=1)
        ], axis=0)
        ax3.imshow(comparison, cmap='gray')
        ax3.set_title('Оригінал vs Реконструкція', fontsize=12, fontweight='bold')
        ax3.axis('off')

        # 4. Інтерполяція
        ax4 = plt.subplot(3, 4, 4)
        pattern1 = torch.FloatTensor(x_train[0]).unsqueeze(0).unsqueeze(0)
        pattern2 = torch.FloatTensor(x_train[50]).unsqueeze(0).unsqueeze(0)
        interpolated = vae.interpolate(pattern1, pattern2, steps=8)
        grid = np.concatenate([img[0, 0].numpy() for img in interpolated], axis=1)
        ax4.imshow(grid, cmap='gray')
        ax4.set_title('Інтерполяція', fontsize=12, fontweight='bold')
        ax4.axis('off')

        # 5. Дослідження латентного простору
        ax5 = plt.subplot(3, 1, 2)
        latent_space = self.explore_latent_space(vae, n=15, digit_size=64)
        ax5.imshow(latent_space, cmap='gray')
        ax5.set_title('Дослідження латентного простору (2D проекція)', fontsize=12, fontweight='bold')
        ax5.axis('off')

        # 6. Статистика
        ax6 = plt.subplot(3, 2, 5)
        ax6.axis('off')

        total_params = sum(p.numel() for p in vae.parameters())
        encoder_params = sum(p.numel() for p in vae.encoder.parameters())
        decoder_params = sum(p.numel() for p in vae.decoder.parameters())

        stats_text = f"""
        Статистика моделі:

        • Розмір зображення: 64x64
        • Розмірність латентного простору: {vae.latent_dim}
        • Кількість параметрів енкодера: {encoder_params:,}
        • Кількість параметрів декодера: {decoder_params:,}
        • Загальна кількість параметрів: {total_params:,}

        Переваги VAE:
        • Безперервний латентний простір
        • Відсутність "дірок" завдяки KL-дивергенції
        • Можливість інтерполяції між патернами
        • Генерація структурно коректних патернів
        """
        ax6.text(0.1, 0.5, stats_text, fontsize=11, verticalalignment='center',
                 family='monospace')

        # 7. Бібліотека згенерованих патернів
        ax7 = plt.subplot(3, 2, 6)
        library = vae.generate(25).cpu().numpy()
        grid = np.concatenate([np.concatenate(library[i * 5:(i + 1) * 5, 0], axis=1) for i in range(5)], axis=0)
        ax7.imshow(grid, cmap='gray')
        ax7.set_title('Бібліотека згенерованих патернів', fontsize=12, fontweight='bold')
        ax7.axis('off')

        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"\n✓ Результати збережено: {save_path}")
        plt.show()
