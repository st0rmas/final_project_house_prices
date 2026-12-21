"""Загружает данные House Prices с Kaggle или из локального ZIP-архива."""

import argparse
import logging
from pathlib import Path
from zipfile import ZipFile

from config import load_config
from logger import setup_logging

logger = logging.getLogger(__name__)


def download_data(config, archive=None, *, training_only=False):
    """Заполняет только отсутствующие файлы по путям из конфига."""
    data = config["data"]
    paths = {
        "train.csv": Path(data["train_path"]),
        "test.csv": Path(data["test_path"]),
    }
    if not training_only:
        data_dir = paths["train.csv"].parent
        for name in ("sample_submission.csv", "data_description.txt"):
            paths[name] = data_dir / name

    missing = [name for name, path in paths.items() if not path.is_file()]
    if not missing:
        logger.info("Данные House Prices уже есть на диске")
        return

    if archive:
        logger.info("Чтение архива %s", archive)
        with ZipFile(archive) as source:
            files = {name: source.read(name) for name in missing}
    else:
        try:
            import kagglehub
        except ModuleNotFoundError as error:
            raise RuntimeError(
                "Установите зависимости командой python -m pip install -r requirements.txt "
                "или укажите --archive house-prices-advanced-regression-techniques.zip"
            ) from error

        logger.info("Загрузка данных House Prices с Kaggle")
        source_dir = Path(kagglehub.competition_download("house-prices-advanced-regression-techniques"))
        files = {name: (source_dir / name).read_bytes() for name in missing}

    for name, content in files.items():
        path = paths[name]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        logger.info("Данные сохранены в %s", path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Путь к скачанному house-prices-advanced-regression-techniques.zip")
    args = parser.parse_args()

    config = load_config()
    setup_logging(config, "download_data")
    download_data(config, args.archive)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        logger.error("Ошибка загрузки данных House Prices: %s", error)
        raise SystemExit(1) from None
