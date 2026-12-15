"""Helpers to read the dataset: image extensions and classes."""

from pathlib import Path

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png"
}


def get_class_names(directory: str) -> list[str]:
    """Return the sorted names of the class subdirectories of directory.

    Raise FileNotFoundError if directory does not exist,
    NotADirectoryError if it is a file, and ValueError if it has no
    subdirectory.
    """

    plant_dir = Path(directory)
    if not plant_dir.exists():
        raise FileNotFoundError(
            f"'{plant_dir}': no such file or directory.")
    if not plant_dir.is_dir():
        raise NotADirectoryError(
            f"'{plant_dir}' is a file, expected a plant directory "
            "(e.g. data/Apple).")

    class_names = []
    for child in plant_dir.iterdir():
        if child.is_dir():
            class_names.append(child.name)

    if len(class_names) == 0:
        raise ValueError(
            f"'{plant_dir}' has no subdirectory, expected one "
            "subdirectory per class (e.g. Apple_healthy).")

    class_names.sort()
    return class_names


def list_images(directory: Path, recursive: bool = False) -> list[Path]:
    """Return the paths of the images of directory.

    A file is an image if its extension, ignoring case, is in
    IMAGE_EXTENSIONS. Subdirectories are only explored, at every level,
    if recursive is True.
    """

    if recursive is True:
        source = directory.rglob("*")
    else:
        source = directory.iterdir()

    image_paths = [path for path in source
                   if path.is_file() and path.suffix.lower()
                   in IMAGE_EXTENSIONS]
    return image_paths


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
        class_dir = plant_dir / name
        class_counts[name] = len(list_images(class_dir))

    return class_counts
