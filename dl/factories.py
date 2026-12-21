import torch.nn as nn
import torch.optim as optim


ACTIVATIONS = {
    "relu": nn.ReLU,
    "leaky_relu": nn.LeakyReLU,
    "gelu": nn.GELU,
    "tanh": nn.Tanh,
    "sigmoid": nn.Sigmoid
}

OPTIMIZERS = {
    "adam": optim.Adam,
    "adamw": optim.AdamW,
    "sgd": optim.SGD,
    "rmsprop": optim.RMSprop
}

SCHEDULERS = {
    "cosine": optim.lr_scheduler.CosineAnnealingLR,
    "step": optim.lr_scheduler.StepLR,
    "plateau": optim.lr_scheduler.ReduceLROnPlateau
}

LOSSES = {
    "mse": nn.MSELoss,
    "mae": nn.L1Loss,
    "huber": nn.HuberLoss,
    "smooth_l1": nn.SmoothL1Loss,
}


def get_activation(name, **params):
    return create_component(
        ACTIVATIONS, name, **params
    )


def get_optimizer(name, model, **params):
    return create_component(
        OPTIMIZERS, name, model.parameters(), **params
    )


def get_loss(name, **params):
    return create_component(
        LOSSES, name, **params
    )


def get_scheduler(name, optimizer, **params):
    return create_component(
        SCHEDULERS, name, optimizer, **params
    )


def create_component(registry, name, *args, **params):
    """Создаёт компонент и проверяет его параметры на соответствие модели"""

    if name not in registry:
        raise ValueError(
            f"Неизвестный компонент: '{name}'. "
            f"Доступные компоненты: {list(registry)}"
        )

    component = registry[name]

    try:
        return component(*args, **params)

    except (TypeError, ValueError) as e:
        raise ValueError(
            f"Неправильная конфигурация '{name}' "
            f"({component.__name__}). "
            f"Параметры: {params}. "
            f"Ошибка: {e}"
        ) from e