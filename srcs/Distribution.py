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
from core.distribution import Distribution
from utils.display import (print_error, print_success,
                           ArgumentParser)
from utils.dataset import (IMAGE_EXTENSIONS, get_class_names,
                           count_images_per_class)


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


def main() -> None:
    """Count the images of each class of a plant directory, print them as
    a table and show them as a pie chart and a bar chart."""

    args = parse_args()
    try:
        distribution = Distribution(args.directory)
        distribution.print_table()
        distribution.plot()
    except (ValueError, OSError) as error:
        print_error(str(error))
        sys.exit(1)
    except KeyboardInterrupt:
        print("\nInterrupted by the user (Ctrl+C): "
              "distribution display stopped.")
        sys.exit(130)

    print_success(f"{distribution.plant_name} distribution displayed.")


if __name__ == "__main__":
    main()
