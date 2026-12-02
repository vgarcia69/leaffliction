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


IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png"
}
BAR_WIDTH = 30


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


def count_images_per_class(directory: str,
                           class_names: list[str]) -> dict[str, int]:
    """Return the number of images of each class, as {class: count}.

    A file is counted as an image if its extension, ignoring case, is in
    IMAGE_EXTENSIONS: other files (e.g. .DS_Store) and subdirectories are
    ignored. The classes keep the order of class_names.
    """

    plant_dir = Path(directory)
    class_counts = {}

    for name in class_names:
        count = 0
        class_dir = plant_dir / name
        for child in class_dir.iterdir():
            if child.is_file() and child.suffix.lower() in IMAGE_EXTENSIONS:
                count += 1
        class_counts[name] = count

    return class_counts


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
