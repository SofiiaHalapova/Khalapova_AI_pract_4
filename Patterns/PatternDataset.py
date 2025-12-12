import torch
from torch.utils.data import Dataset


class PatternDataset(Dataset):
    """Dataset для геометричних патернів"""

    def __init__(self, patterns):
        self.patterns = patterns

    def __len__(self):
        return len(self.patterns)

    def __getitem__(self, idx):
        pattern = self.patterns[idx]
        pattern = torch.FloatTensor(pattern).unsqueeze(0)  # Додаємо channel dimension
        return pattern