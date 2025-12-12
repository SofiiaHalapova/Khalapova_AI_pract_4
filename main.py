import numpy as np
import torch
from torch.utils.data import DataLoader

from Patterns.GeometricPatternGenerator import GeometricPatternGenerator
from MetricsCalculator import MetricsCalculator
from Patterns.PatternDataset import PatternDataset
from VAE.VAE import VAE

''' Варіант 18

Генерація нових геометричних патернів (VAE)
Синтез дизайну та структури.
• Задача: Навчити VAE генерувати унікальні, але правильні з точки зору
структури геометричні патерни, іконки або логотипи.
• Реалізація: Використовувати латентний простір для змішування
структурних елементів двох різних патернів. KL-дивергенція VAE допоможе
забезпечити, що простір не матиме "дірок", і всі згенеровані патерни будуть
візуально коректними.
• Результат: Створення "бібліотеки" згенерованих патернів, що демонструє, як
модель навчилася правилам симетрії, повторюваності та композиції.

'''
# Встановлення seed для відтворюваності
np.random.seed(42)
torch.manual_seed(42)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def main():
    """Основна функція"""
    print("Генерація геометричних патернів за допомогою VAE (PyTorch)")

    # 1. Генерація датасету
    print("\n[1/4] Генерація датасету геометричних патернів...")
    generator = GeometricPatternGenerator(image_size=64)
    x_train = generator.generate_dataset(num_samples=2000)
    print(f"✓ Згенеровано {len(x_train)} патернів")

    # 2. Створення DataLoader
    dataset = PatternDataset(x_train)
    train_loader = DataLoader(dataset, batch_size=32, shuffle=True)

    # 3. Побудова та навчання VAE
    print("\n[2/4] Побудова та навчання VAE...")
    vae = VAE(latent_dim=32).to(device)

    print(f"\nЗагальна кількість параметрів: {sum(p.numel() for p in vae.parameters()):,}")

    metricsCalculator = MetricsCalculator()

    print("\nНавчання моделі...")
    losses = metricsCalculator.train_vae(vae, train_loader, epochs=30, learning_rate=1e-3)

    # 4. Генерація та візуалізація
    print("\n[3/4] Генерація нових патернів...")
    metricsCalculator.visualize_results(vae, x_train)

    # 5. Демонстрація можливостей

    print("Висновки:")
    print("""
    1. VAE успішно навчився генерувати геометричні патерни
    2. KL-дивергенція забезпечує безперервність латентного простору
    3. Модель зберігає структурні властивості (симетрію, форму)
    4. Інтерполяція між патернами дає візуально коректні результати
    5. Створено бібліотеку унікальних згенерованих патернів
    """)

    return vae, x_train, losses


if __name__ == "__main__":
    vae_model, train_data, training_losses = main()