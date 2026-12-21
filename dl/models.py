import torch
import torch.nn as nn
from dl.factories import get_activation

class MLP(nn.Module):
    """Настраиваемый MLP"""

    def __init__(self, input_size, config):
        super().__init__()
        params = config["mlp"]

        # размеры скрытых слоев
        hidden_sizes = params["hidden_sizes"]
        # функция активации
        activation = get_activation(params["activation"]["name"], **params["activation"]["params"])
        # BatchNorm
        batch_norm = params["batch_norm"]
        # Dropout
        dropout = params["dropout"]

        self.net = self._build_network(input_size, hidden_sizes, activation, batch_norm, dropout)

    def forward(self, X):
        """Возвращает предсказанный логарифмированный таргет"""
        return self.net(X).squeeze(-1)

    @staticmethod
    def _build_network(input_size, hidden_sizes, activation, batch_norm, dropout):
        """Формирует архитектуру нейронной сети"""
        layers = []
        prev_layer_size = input_size

        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(prev_layer_size, hidden_size))

            if batch_norm:
                layers.append(nn.BatchNorm1d(hidden_size))

            layers.append(activation)

            if dropout != 0.0:
                layers.append(nn.Dropout(dropout))

            prev_layer_size = hidden_size

        layers.append(nn.Linear(prev_layer_size, 1))

        return nn.Sequential(*layers)