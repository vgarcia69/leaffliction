"""Helpers to read the dataset: image extensions and classes."""

import sys
from pathlib import Path
from utils.display import (print_error)

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png"
}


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
