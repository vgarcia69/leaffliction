"""Augment a leaf image, or balance the classes of a plant directory."""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import shutil
from pathlib import Path
from utils.dataset import (get_class_names, list_images)
from core.augmentations import (TRANSFORMATIONS,
                                TRANSFORMATION_NAMES)


class Augmentation:
    """Create augmented images from one image or a whole plant directory.

    Every random draw comes from the same generator, so a given seed
    always gives the same results.
    """
    def __init__(self, seed: int | None) -> None:
        """Create the random generator from seed (None: a random seed)."""

        self.rng = np.random.default_rng(seed)
        self.path: Path | None = None
        self.images: dict[str, np.ndarray] = {}

    def augment(self, img_path: str) -> None:
        """Read the image img_path and create one variant per transformation.

        The images are stored in self.images ({name: image}), the original
        first under "Original", for save and display. Raise ValueError if
        img_path cannot be read as an image.
        """

        image = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"'{img_path}' cannot be read as "
                             "an image (corrupted or unsupported "
                             "file).")

        self.path = Path(img_path)
        self.images["Original"] = image
        for (name, function) in TRANSFORMATIONS.items():
            self.images[name] = function(image, self.rng)

    def save(self) -> int:
        """Save each variant next to the source image, except "Original".

        A variant is saved as <stem>_<name><suffix>, e.g. image (1)_Flip.JPG.
        Return the number of saved images. Raise OSError if an image cannot
        be written. augment must be called first.
        """

        if self.path is None:
            raise RuntimeError("no image loaded, nothing to save.")
        for name, image in self.images.items():
            if name != "Original":
                output_path = (self.path.parent /
                               f"{self.path.stem}_{name}{self.path.suffix}")
                success = cv2.imwrite(str(output_path), image)
                if not success:
                    raise OSError(
                        f"could not write '{output_path}' (check that "
                        "the directory is writable).")
        return (len(self.images) - 1)

    def display(self) -> None:
        """Show the original and its variants in a grid, titled by name.

        The images are in BGR (OpenCV) and converted to RGB for matplotlib.
        Block until the window is closed. augment must be called first.
        """

        fig, axes = plt.subplots(nrows=2, ncols=4, figsize=(18, 5))

        flat_axes = axes.flatten()

        for ax, (name, img) in zip(flat_axes, self.images.items()):
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            ax.imshow(img_rgb)
            ax.set_title(name, fontsize=15, fontweight='bold')
            ax.axis('off')
        for ax in flat_axes[len(self.images):]:
            ax.remove()
        plt.tight_layout()
        plt.show()

    def _copy_plant(self, source: Path, output_dir: str) -> Path:
        """Copy the plant directory source to <output_dir>/<plant name>.

        The copy is deleted first if it exists, and .DS_Store files are not
        copied. Return the path of the copy (e.g. augmented_directory/Apple).
        """

        plant_output_dir = Path(output_dir) / source.resolve().name
        if plant_output_dir.exists():
            shutil.rmtree(plant_output_dir)
        shutil.copytree(source, plant_output_dir,
                        ignore=shutil.ignore_patterns(".DS_Store"))
        return plant_output_dir

    def _augment_class(self, image_paths: list[Path], class_output_dir: Path,
                       deficit: int) -> None:
        """Save deficit augmented images in class_output_dir.

        Each one is a random image of image_paths with a random
        transformation, saved as <stem>_<transformation>_<number><suffix>.
        Raise ValueError if an image cannot be read, OSError if it cannot
        be written.
        """

        for i in range(deficit):
            pick = self.rng.integers(len(image_paths))
            source_path = image_paths[pick]
            transfo_name = self.rng.choice(TRANSFORMATION_NAMES)
            image = cv2.imread(str(source_path))
            if image is None:
                raise ValueError(f"'{source_path}' cannot be read as "
                                 "an image (corrupted or unsupported "
                                 "file).")
            augmented = TRANSFORMATIONS[transfo_name](image, self.rng)
            output_path = (class_output_dir /
                           f"{source_path.stem}_{transfo_name}_{i}"
                           f"{source_path.suffix}")
            success = cv2.imwrite(str(output_path), augmented)
            if not success:
                raise OSError(
                    f"could not write '{output_path}' (check that "
                    "the directory is writable).")

    def balance_dataset(self, source_dir: str, output_dir: str) -> None:
        """Copy a plant directory into output_dir and balance its classes.

        The classes of source_dir (e.g. data/Apple) are copied, without the
        .DS_Store files, to <output_dir>/<plant name> (e.g.
        augmented_directory/Apple), which is deleted first if it exists.
        Every class is then filled up to the size of the largest one with
        augmented images: each one is a random original of the class with a
        random transformation of TRANSFORMATIONS, saved as
        <stem>_<transformation>_<number><suffix>,
        e.g. image (12)_Rotate_37.JPG.

        Only the originals of source_dir are augmented; source_dir is never
        modified. Raise ValueError if an original cannot be read, OSError if
        an image cannot be written, and the errors of get_class_names if
        source_dir is not a valid plant directory.
        """

        source = Path(source_dir)
        class_names = get_class_names(source_dir)
        plant_output_dir = self._copy_plant(source, output_dir)
        images_per_class = {name: list_images(source / name)
                            for name in class_names}
        target = max(len(images) for images in images_per_class.values())

        for class_name, images in images_per_class.items():
            deficit = target - len(images)
            if deficit == 0:
                continue

            class_output_dir = plant_output_dir / class_name
            self._augment_class(images, class_output_dir, deficit)
