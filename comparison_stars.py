from astropy.io import fits
from pathlib import Path
import numpy as np
import csv


# ============================================================
# SETTINGS
# ============================================================

data_folder = Path("/mnt/c/Data")
input_folder = data_folder / "Reduced"

output_folder = data_folder / "Photometry_Output"
cutout_folder = output_folder / "Cutouts"

output_folder.mkdir(parents=True, exist_ok=True)
cutout_folder.mkdir(parents=True, exist_ok=True)

target_name = "TOI-4791b"

stars = {
    "TOI-4791b": (3170.0, 2087.0),
    "Comparison_1": (4788.0, 2489.89),
    "Comparison_2": (2390.56, 1199.44)
}

aperture_radius = 8
background_inner = 12
background_outer = 18
cutout_size = 50

search_size = 25
centroid_size = 15
maximum_shift = 5


# ============================================================
# FIND STAR POSITION
# ============================================================

def find_centroid(data, x, y):

    h, w = data.shape
    hs = search_size // 2

    x0, y0 = int(round(x)), int(round(y))

    x1, x2 = max(0, x0 - hs), min(w, x0 + hs + 1)
    y1, y2 = max(0, y0 - hs), min(h, y0 + hs + 1)

    search = data[y1:y2, x1:x2]
    values = search[np.isfinite(search)]

    if values.size == 0:
        return x, y

    signal = np.nan_to_num(search - np.median(values))
    signal[signal < 0] = 0

    py, px = np.unravel_index(np.argmax(signal), signal.shape)
    px += x1
    py += y1

    hc = centroid_size // 2

    x1, x2 = max(0, px - hc), min(w, px + hc + 1)
    y1, y2 = max(0, py - hc), min(h, py + hc + 1)

    region = data[y1:y2, x1:x2]
    values = region[np.isfinite(region)]

    if values.size == 0:
        return x, y

    weights = np.nan_to_num(region - np.median(values))
    weights[weights < 0] = 0

    total = weights.sum()

    if total <= 0:
        return x, y

    yy, xx = np.indices(weights.shape)

    cx = ((xx + x1) * weights).sum() / total
    cy = ((yy + y1) * weights).sum() / total

    return cx, cy


# ============================================================
# APERTURE PHOTOMETRY
# ============================================================

def measure_star(data, x, y):

    r = int(np.ceil(background_outer))

    h, w = data.shape
    x0, y0 = int(round(x)), int(round(y))

    x1, x2 = max(0, x0 - r), min(w, x0 + r + 1)
    y1, y2 = max(0, y0 - r), min(h, y0 + r + 1)

    region = data[y1:y2, x1:x2]

    yy, xx = np.indices(region.shape)

    distance = np.sqrt(
        (xx + x1 - x) ** 2 +
        (yy + y1 - y) ** 2
    )

    aperture = distance <= aperture_radius

    background = (
        (distance >= background_inner) &
        (distance <= background_outer)
    )

    source = region[aperture]
    sky = region[background]

    source = source[np.isfinite(source)]
    sky = sky[np.isfinite(sky)]

    if len(source) == 0 or len(sky) == 0:
        return np.nan

    return source.sum() - np.median(sky) * len(source)


# ============================================================
# SAVE CUTOUT
# ============================================================

def save_cutout(data, header, x, y, star_name, filename):

    h, w = data.shape
    half = cutout_size // 2

    x0, y0 = int(round(x)), int(round(y))

    x1, x2 = max(0, x0 - half), min(w, x0 + half)
    y1, y2 = max(0, y0 - half), min(h, y0 + half)

    cutout = data[y1:y2, x1:x2]

    folder = cutout_folder / star_name
    folder.mkdir(exist_ok=True)

    output = folder / f"{Path(filename).stem}_cutout.fits"

    header = header.copy()
    header["STARX"] = float(x)
    header["STARY"] = float(y)

    fits.writeto(
        output,
        cutout,
        header=header,
        overwrite=True
    )


# ============================================================
# FIND IMAGES
# ============================================================

files = sorted(
    f for f in input_folder.glob("*.fits")
    if target_name in f.name
)

if not files:
    raise RuntimeError(f"No {target_name} FITS files found.")

positions = stars.copy()

print(f"\nFound {len(files)} images\n")


# ============================================================
# PROCESS IMAGES
# ============================================================

results = []

for number, image in enumerate(files, 1):

    print(f"[{number}/{len(files)}] {image.name}")

    with fits.open(image) as hdul:
        data = hdul[0].data.astype(float)
        header = hdul[0].header.copy()

    fluxes = {}

    for name, (old_x, old_y) in positions.items():

        new_x, new_y = find_centroid(
            data,
            old_x,
            old_y
        )

        shift = np.hypot(
            new_x - old_x,
            new_y - old_y
        )

        if shift > maximum_shift:

            new_x, new_y = old_x, old_y

            print(
                f"  {name}: rejected shift "
                f"{shift:.2f}px"
            )

        else:

            print(
                f"  {name}: "
                f"X={new_x:.2f}, "
                f"Y={new_y:.2f}, "
                f"shift={shift:.2f}px"
            )

        positions[name] = (new_x, new_y)

        fluxes[name] = measure_star(
            data,
            new_x,
            new_y
        )

        save_cutout(
            data,
            header,
            new_x,
            new_y,
            name,
            image.name
        )

    # --------------------------------------------------------
    # FLUX COMPARISON
    # --------------------------------------------------------

    target_flux = fluxes["TOI-4791b"]
    comparison_1_flux = fluxes["Comparison_1"]
    comparison_2_flux = fluxes["Comparison_2"]

    comparison_sum = (
        comparison_1_flux +
        comparison_2_flux
    )

    if (
        np.isfinite(target_flux)
        and np.isfinite(comparison_1_flux)
        and np.isfinite(comparison_2_flux)
        and comparison_sum > 0
    ):
        relative_flux = target_flux / comparison_sum
    else:
        relative_flux = np.nan

    print(
        f"  Target flux:       {target_flux:.3f}"
    )

    print(
        f"  Comparison 1:      {comparison_1_flux:.3f}"
    )

    print(
        f"  Comparison 2:      {comparison_2_flux:.3f}"
    )

    print(
        f"  Comparison sum:    {comparison_sum:.3f}"
    )

    print(
        f"  Relative flux:     {relative_flux:.6f}\n"
    )

    # --------------------------------------------------------
    # SAVE RESULT IN MEMORY
    # --------------------------------------------------------

    results.append([
        image.name,
        header.get("JD", header.get("JD_UTC", np.nan)),
        target_flux,
        comparison_1_flux,
        comparison_2_flux,
        comparison_sum,
        relative_flux
    ])


# ============================================================
# SAVE FLUXES
# ============================================================

flux_file = output_folder / "star_fluxes.csv"

with open(flux_file, "w", newline="") as file:

    writer = csv.writer(file)

    writer.writerow([
        "IMAGE",
        "JD_UTC",
        "TOI-4791b_FLUX",
        "Comparison_1_FLUX",
        "Comparison_2_FLUX",
        "Comparison_SUM",
        "Relative_FLUX"
    ])

    writer.writerows(results)


# ============================================================
# FINISHED
# ============================================================

print("=" * 60)
print("FINISHED")
print("=" * 60)

print(f"\nFluxes saved to:")
print(flux_file)

print(f"\nCutouts saved to:")
print(cutout_folder)