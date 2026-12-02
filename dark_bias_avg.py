from astropy.io import fits
import numpy as np
from pathlib import Path
from matplotlib import pyplot as plt
from itertools import chain

folder = Path(r"/mnt/c/Data/Flat/FLAT")

fits_files = chain(
    folder.glob("*.fit"),
    folder.glob("*.fits"),
    folder.glob("*.fts")
) 

output_path = folder / "master_lat.fits"
image_count = 0
average_image = None

for filename in fits_files:
    if filename == output_path:
        continue

    with fits.open(filename) as hdul:
        data = hdul[0].data

        if data is None:
            continue

        if average_image is None:
            average_image = np.zeros(data.shape, dtype=np.float64)
        elif data.shape != average_image.shape:
            raise ValueError("FITS images have different dimensions.")

        np.add(average_image, data, out=average_image)
        image_count += 1
        print(f"Loaded: {filename.name}")

print(f"Total images loaded: {image_count}")

if image_count == 0:
    raise ValueError("No FITS images found in the folder.")

average_image /= image_count

print("Average image shape:", average_image.shape)

fits.writeto(
    output_path,
    average_image,
    overwrite=True
)

print(f"Saved average image to: {output_path}")

plt.imshow(average_image, cmap='gray')
plt.title('Average Dark Image')
plt.show()