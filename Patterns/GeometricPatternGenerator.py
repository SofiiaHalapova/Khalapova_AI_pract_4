import numpy as np

class GeometricPatternGenerator:
    """Генератор геометричних патернів для навчання"""

    def __init__(self, image_size=64):
        self.image_size = image_size

    def create_circle(self, radius_ratio=0.3):
        """Створює коло"""
        img = np.zeros((self.image_size, self.image_size))
        center = self.image_size // 2
        radius = int(self.image_size * radius_ratio)

        y, x = np.ogrid[:self.image_size, :self.image_size]
        mask = (x - center) ** 2 + (y - center) ** 2 <= radius ** 2
        img[mask] = 1
        return img

    def create_square(self, size_ratio=0.6):
        """Створює квадрат"""
        img = np.zeros((self.image_size, self.image_size))
        size = int(self.image_size * size_ratio)
        start = (self.image_size - size) // 2
        img[start:start + size, start:start + size] = 1
        return img

    def create_triangle(self):
        """Створює трикутник"""
        img = np.zeros((self.image_size, self.image_size))
        center = self.image_size // 2

        for i in range(self.image_size):
            for j in range(self.image_size):
                if i > center and abs(j - center) < (i - center) * 0.866:
                    img[i, j] = 1
        return img

    def create_cross(self, width_ratio=0.2):
        """Створює хрест"""
        img = np.zeros((self.image_size, self.image_size))
        width = int(self.image_size * width_ratio)
        center = self.image_size // 2

        img[:, center - width // 2:center + width // 2] = 1
        img[center - width // 2:center + width // 2, :] = 1
        return img

    def create_star(self, points=5):
        """Створює зірку"""
        img = np.zeros((self.image_size, self.image_size))
        center = self.image_size // 2
        outer_radius = self.image_size * 0.4
        inner_radius = self.image_size * 0.2

        for i in range(self.image_size):
            for j in range(self.image_size):
                x, y = j - center, i - center
                angle = np.arctan2(y, x) + np.pi

                dist = np.sqrt(x ** 2 + y ** 2)
                angle_in_segment = (angle % (2 * np.pi / points)) / (2 * np.pi / points)

                if angle_in_segment < 0.5:
                    max_dist = inner_radius + (outer_radius - inner_radius) * angle_in_segment * 2
                else:
                    max_dist = outer_radius - (outer_radius - inner_radius) * (angle_in_segment - 0.5) * 2

                if dist <= max_dist:
                    img[i, j] = 1
        return img

    def create_hexagon(self):
        """Створює шестикутник"""
        img = np.zeros((self.image_size, self.image_size))
        center = self.image_size // 2
        size = self.image_size * 0.4

        for i in range(self.image_size):
            for j in range(self.image_size):
                x, y = j - center, i - center

                conditions = [
                    y <= size,
                    y >= -size,
                    y <= np.sqrt(3) * x + size * 2,
                    y >= np.sqrt(3) * x - size * 2,
                    y <= -np.sqrt(3) * x + size * 2,
                    y >= -np.sqrt(3) * x - size * 2
                ]

                if all(conditions):
                    img[i, j] = 1
        return img

    def add_symmetry(self, img, symmetry_type='vertical'):
        """Додає симетрію"""
        if symmetry_type == 'vertical':
            img[:, :self.image_size // 2] = np.fliplr(img[:, self.image_size // 2:])
        elif symmetry_type == 'horizontal':
            img[:self.image_size // 2, :] = np.flipud(img[self.image_size // 2:, :])
        elif symmetry_type == 'both':
            img[:, :self.image_size // 2] = np.fliplr(img[:, self.image_size // 2:])
            img[:self.image_size // 2, :] = np.flipud(img[self.image_size // 2:, :])
        return img

    def generate_dataset(self, num_samples=1000):
        """Генерує датасет патернів"""
        patterns = []

        shape_functions = [
            self.create_circle,
            self.create_square,
            self.create_triangle,
            self.create_cross,
            self.create_star,
            self.create_hexagon
        ]

        for _ in range(num_samples):
            shape_func = np.random.choice(shape_functions)
            img = shape_func()

            symmetry = np.random.choice(['vertical', 'horizontal', 'both', None])
            if symmetry:
                img = self.add_symmetry(img, symmetry)

            noise = np.random.normal(0, 0.05, img.shape)
            img = np.clip(img + noise, 0, 1)

            patterns.append(img)

        return np.array(patterns, dtype=np.float32)