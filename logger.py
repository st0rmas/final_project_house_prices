import logging
from datetime import datetime
from pathlib import Path


def setup_logging(config, model_name):
    """Настраивает вывод логов в терминал и файл"""
    log_config = config["logging"]

    level = log_config["level"].upper()

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)

    handlers = [console_handler]

    if log_config["save_to_file"]:
        log_dir = Path(log_config["dir"])
        log_dir.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        log_path = log_dir / f"{model_name}_{timestamp}.log"

        file_handler = logging.FileHandler(
            log_path,
            encoding="utf-8"
        )
        file_handler.setFormatter(formatter)

        handlers.append(file_handler)

    logging.basicConfig(
        level=level,
        handlers=handlers,
        force=True
    )