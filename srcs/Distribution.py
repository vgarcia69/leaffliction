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
import matplotlib.pyplot as plt
from utils.display import (color, COLOR, print_error, print_success,
                           ArgumentParser)
from utils.dataset import (IMAGE_EXTENSIONS, get_class_names,
                           count_images_per_class)

BAR_WIDTH = 30


def sort_by_count(class_counts: dict[str, int]) -> dict[str, int]:
    """Return class_counts sorted from the largest to the smallest class."""

    return dict(sorted(class_counts.items(),
                       key=lambda item: item[1], reverse=True))


def print_distribution(plant_name: str,
                       class_counts: dict[str, int]) -> None:
    """Print a table of the classes: image count, share and a text bar.

    Exit with an error if the classes contain no image at all.
    """

    total = sum(class_counts.values())
    if total == 0:
        print_error(f"no image found in the classes of '{plant_name}' "
                    f"(accepted extensions: "
                    f"{', '.join(sorted(IMAGE_EXTENSIONS))}).")
        sys.exit(1)

    largest = max(class_counts.values())
    name_width = max(len(name) for name in class_counts)
    count_width = len(str(largest))

    print(color(plant_name, COLOR["BOLD"]),
          color(f"· {len(class_counts)} classes, {total} images",
                COLOR["DIM"]))
    print()
    for name, count in class_counts.items():
        share = 100 * count / total
        bar = "█" * round(BAR_WIDTH * count / largest)
        print(f"  {name:<{name_width}}  {count:>{count_width}}  "
              f"{color(f'{share:5.1f} %', COLOR['DIM'])}  "
              f"{color(bar, COLOR['GREEN'])}")
    print()


def plot_distribution(plant_name: str,
                      class_counts: dict[str, int]) -> None:
    """Show a pie chart and a bar chart of class_counts side by side.

    Each class gets the same color in both charts. Block until the window
    is closed; exit with code 130 on Ctrl+C.
    """

    fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(18, 5))
    palette = plt.get_cmap("tab10")
    colors = [palette(i % palette.N) for i in range(len(class_counts))]

    axes[0].pie(
        class_counts.values(),
        labels=class_counts.keys(),
        autopct="%.2f %%",
        counterclock=False,
        colors=colors
    )

    axes[1].bar(
        class_counts.keys(),
        class_counts.values(),
        color=colors
    )

    axes[0].set_title("Pie chart", fontsize=15, fontweight='bold')
    axes[1].set_title("Bar chart", fontsize=15, fontweight='bold')
    fig.suptitle(f"{plant_name} class distribution",
                 fontsize=20, fontweight='bold')
    plt.tight_layout()

    try:
        plt.show()
    except KeyboardInterrupt:
        print("\nPlot display closed.")
        sys.exit(130)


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
    """Count the images of each class of a plant directory, print them as
    a table and show them as a pie chart and a bar chart."""

    args = parse_args()
    plant_name = Path(args.directory).resolve().name
    class_names = get_class_names(args.directory)
    class_counts = sort_by_count(
        count_images_per_class(args.directory, class_names))
    print_distribution(plant_name, class_counts)
    plot_distribution(plant_name, class_counts)
    print_success(f"{plant_name} distribution displayed.")


if __name__ == "__main__":
    main()
