"""Run async-MAPPO with the Scania scheduling environment."""

import sys

from train_schedule import main


if __name__ == "__main__":
    main([*sys.argv[1:], "--scenario_name", "scania_schedule"])
