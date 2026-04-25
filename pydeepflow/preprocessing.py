import numpy as np
from scipy.ndimage import rotate, shift, zoom


class ImageDataGenerator:
    """
    Generates batches of tensor image data with real-time data augmentation.
    Assumes image format is (height, width, channels).
    """

    def __init__(self,
                 rotation_range=0.,
                 width_shift_range=0.,
                 height_shift_range=0.,
                 zoom_range=0.,
                 horizontal_flip=False,
                 vertical_flip=False):
        """
        Initializes the ImageDataGenerator.

        Args:
            rotation_range (float): Range (in degrees, 0 to 180) for random rotations.
            width_shift_range (float): Fraction of total width (0 to 1) for random horizontal shifts.
            height_shift_range (float): Fraction of total height (0 to 1) for random vertical shifts.
            zoom_range (float or tuple/list): Range for random zoom.
                - If float, zoom will be [1-zoom_range, 1+zoom_range].
                - If tuple/list [lower, upper], zoom will be [lower, upper].
            horizontal_flip (bool): Whether to randomly flip inputs horizontally.
            vertical_flip (bool): Whether to randomly flip inputs vertically.
        """
        self.rotation_range = rotation_range
        self.width_shift_range = width_shift_range
        self.height_shift_range = height_shift_range

        if isinstance(zoom_range, (float, int)):
            self.zoom_range = [1 - zoom_range, 1 + zoom_range]
        elif len(zoom_range) == 2:
            self.zoom_range = [zoom_range[0], zoom_range[1]]
        else:
            raise ValueError("`zoom_range` should be a float or "
                             "a tuple or list of two floats. "
                             f"Received: {zoom_range}")

        self.horizontal_flip = horizontal_flip
        self.vertical_flip = vertical_flip

    def _apply_random_transform(self, x):
        """Applies a random transformation to a single image x."""
        pass

    def flow(self, X, y, batch_size=32):
        """
        Generates batches of augmented data indefinitely.

        Args:
            X (np.ndarray): Input data (N, H, W, C).
            y (np.ndarray): Target data (N, ...).
            batch_size (int): Size of the batches to generate.

        Yields:
            tuple: A tuple (X_batch_augmented, y_batch).
        """
        pass
