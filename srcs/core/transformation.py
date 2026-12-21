"""Transform a leaf image with PlantCV, then display or save the result."""

import cv2
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from plantcv import plantcv as pcv
from core.transformations import (get_leaf_mask, TRANSFORMATIONS,
                                  plot_color_histogram, MASK)


class Transformation:
    """Apply the PlantCV transformations to one leaf image at a time.

    The same object can be reused for many images: each call to transform
    replaces the previous results, which display and save then use.
    """

    def __init__(self, mask: str | None) -> None:
        """Select the transformations to apply.

        mask is a name of MASK, to apply only that transformation, or None
        to apply all of them, histogram included.
        """

        self.mask = mask
        self.images: dict[str, np.ndarray] = {}
        self.path: Path | None = None
        self.histogram: Figure | None = None
        self.selected = [name for name in MASK
                         if self.mask == name or self.mask is None]

    def display(self) -> None:
        """Show the original and its transformations in a grid, with titles.

        The color histogram, if selected, opens in a second window.

        Color images are in BGR (OpenCV) and converted to RGB for matplotlib.
        Grayscale images (masks) are shown in gray on a fixed 0-255 scale.
        Block until the windows are closed. transform must be called first.
        """

        fig, axes = plt.subplots(nrows=2, ncols=3, figsize=(18, 5))

        flat_axes = axes.flatten()

        for ax, (name, img) in zip(flat_axes, self.images.items()):
            if img.ndim == 2:
                ax.imshow(img, cmap="gray", vmin=0, vmax=255)
            else:
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                ax.imshow(img_rgb)
            ax.set_title(name, fontsize=15, fontweight='bold')
            ax.axis('off')
        for ax in flat_axes[len(self.images):]:
            ax.remove()
        plt.tight_layout()
        plt.show()

    def transform(self, img_path: str | Path) -> None:
        """Read the image img_path and compute the selected transformations.

        The images are stored in self.images ({name: image}), the original
        first under "Original", and the figure of the color histogram in
        self.histogram (None if not selected). Raise ValueError if img_path
        cannot be read as an image or if no leaf is detected.
        """

        self.images.clear()
        self.histogram = None
        self.path = Path(img_path)
        try:
            img, path, name = pcv.readimage(str(img_path), mode="rgb")
        except RuntimeError:
            raise ValueError(f"'{img_path}' cannot be read as "
                             "an image (corrupted or unsupported "
                             "file).")
        leaf_mask = get_leaf_mask(img)
        leaf_pixels = int(np.count_nonzero(leaf_mask))
        if leaf_pixels == 0:
            raise ValueError(f"no leaf detected in '{img_path}'.")

        self.images["Original"] = img
        for (name_transfo, function) in TRANSFORMATIONS.items():
            if name_transfo in self.selected:
                self.images[name_transfo] = function(img, leaf_mask)
        if "histogram" in self.selected:
            self.histogram = plot_color_histogram(
                img, leaf_mask, name, leaf_pixels)

    def save(self, output_dir: Path) -> int:
        """Save the transformed images and the histogram in output_dir.

        Each file is named <stem>_<name><suffix>, e.g. image (1)_mask.JPG;
        "Original" is not saved. The histogram figure is closed once saved,
        to free its memory. output_dir must exist. Return the number of
        saved files. Raise RuntimeError if transform was not called first,
        OSError if a file cannot be written.
        """

        count = 0
        if self.path is None:
            raise RuntimeError("no image loaded, nothing to save.")
        for name, image in self.images.items():
            if name != "Original":
                output_path = (output_dir /
                               f"{self.path.stem}_{name}{self.path.suffix}")
                success = cv2.imwrite(str(output_path), image)
                pcv.outputs.clear()
                if not success:
                    raise OSError(f"could not write '{output_path}' "
                                  "(check that the directory is writable).")
                count += 1

        if self.histogram is not None:
            self.histogram.savefig(output_dir /
                                   f"{self.path.stem}_histogram"
                                   f"{self.path.suffix}",
                                   dpi=150)
            plt.close(self.histogram)
            count += 1
        return count
