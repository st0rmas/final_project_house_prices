from pathlib import Path

import yaml

PATH_TO_CONFIG = Path(__file__).with_name("config.yaml")


def load_config():
	with open(PATH_TO_CONFIG, "r") as file:
		config = yaml.safe_load(file)

	return config
