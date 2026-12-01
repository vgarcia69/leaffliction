#!/usr/bin/env python3
"""Analyze the image distribution of a plant directory.

The directory must contain one subdirectory per class (variety or
disease), each holding the images of that class:

    data/Apple/
    ├── Apple_Black_rot/
    ├── Apple_healthy/
    └── ...
"""

import argparse
import sys
from pathlib import Path
from utils.display import print_error, ArgumentParser


def get_class_names(directory: str) -> list[str]:
    """Return the sorted names of the class subdirectories of directory.

    Exit with an error if directory does not exist, is not a directory
    or has no subdirectory.
    """

    plant_dir = Path(directory)
    if not plant_dir.exists():
        print_error(f"'{plant_dir}': no such file or directory.")
        sys.exit(1)
    if not plant_dir.is_dir():
        print_error(f"'{plant_dir}' is a file, expected a plant directory "
                    "(e.g. data/Apple).")
        sys.exit(1)

    class_names = []
    for child in plant_dir.iterdir():
        if child.is_dir():
            class_names.append(child.name)

    if len(class_names) == 0:
        print_error(f"'{plant_dir}' has no subdirectory, expected one "
                    "subdirectory per class (e.g. Apple_healthy).")
        sys.exit(1)

    class_names.sort()
    return class_names


def parse_args() -> argparse.Namespace:
    """Parse and return the command line arguments."""

    parser = ArgumentParser(
        description="Show the number of images of each class of a plant "
                    "directory as a pie chart and a bar chart.",
        epilog="example: ./srcs/Distribution.py data/Apple"
    )
    parser.add_argument("directory",
                        help="plant directory containing one subdirectory "
                             "per class (e.g. data/Apple)")
    args = parser.parse_args()

    return args


def main():
    """Entry point: list the classes of the given plant directory."""

    args = parse_args()
    class_names = get_class_names(args.directory)
    print(class_names)


if __name__ == "__main__":
    main()
