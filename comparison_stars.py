from astropy.io import fits
from astropy.table import Table
from pathlib import Path
import numpy as np


# ============================================================
# FOLDERS
# ============================================================

data_folder = Path("/mnt/c/Data")

input_folder = data_folder / "Reduced"
output_folder = data_folder / "Photometry_Output"

output_folder.mkdir(
    parents=True,
    exist_ok=True
)

cutout_folder = output_folder / "Cutouts"

cutout_folder.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# TARGET
# ============================================================

target_name = "TOI-4791b"


# ============================================================
# INITIAL STAR POSITIONS
#
# These are approximate positions in the FIRST image.
# The code will calculate a more precise centroid and then
# track the stars through the remaining images.
# ============================================================

stars = {
    "TOI-4791b": {
        "x": 3170.0,
        "y": 2087.0
    },

    "Comparison_1": {
        "x": 4788.0,
        "y": 2489.89
    },

    "Comparison_2": {
        "x": 2390.56,
        "y": 1199.44
    }
}


# ============================================================
# STAR TRACKING SETTINGS
# ============================================================

# Size of the region searched around the previous position.
# Example: 25 means a 25 x 25 pixel search region.
search_size = 25


# Size of the region used for calculating the centroid.
# This should be large enough to contain the star.
centroid_size = 15


# Minimum number of valid pixels required.
minimum_pixels = 5


# ============================================================
# APERTURE SETTINGS
# ============================================================

aperture_radius = 8.0


# ============================================================
# BACKGROUND SETTINGS
# ============================================================

background_inner_radius = 12.0
background_outer_radius = 18.0


# ============================================================
# CUTOUT SETTINGS
# ============================================================

cutout_size = 50


# ============================================================
# FIND REDUCED TOI-4791b IMAGES
# ============================================================

image_files = sorted(
    file
    for file in input_folder.glob("*.fits")
    if file.is_file()
    and target_name in file.name
)


if len(image_files) == 0:

    raise FileNotFoundError(
        f"No reduced FITS images containing "
        f"{target_name} were found in:\n"
        f"{input_folder}"
    )


# ============================================================
# INFORMATION
# ============================================================

print("=" * 70)
print("STAR TRACKING AND APERTURE PHOTOMETRY")
print("=" * 70)

print()

print(f"Target: {target_name}")

print()

print("Input folder:")
print(f"  {input_folder}")

print()

print("Output folder:")
print(f"  {output_folder}")

print()

print(
    f"Found {len(image_files)} reduced "
    f"{target_name} images."
)

print()

print("Images:")

for file in image_files:

    print(
        f"  {file.name}"
    )

print()


# ============================================================
# INITIAL POSITIONS
# ============================================================

print("-" * 70)
print("INITIAL STAR POSITIONS")
print("-" * 70)

for star_name, position in stars.items():

    print(
        f"{star_name}: "
        f"x={position['x']:.2f}, "
        f"y={position['y']:.2f}"
    )

print()


# ============================================================
# FIND STAR CENTROID
# ============================================================

def find_centroid(
    data,
    x,
    y,
    search_size,
    centroid_size
):

    height, width = data.shape

    half_search = search_size // 2

    # --------------------------------------------------------
    # Search region
    # --------------------------------------------------------

    x_min = max(
        0,
        int(round(x)) - half_search
    )

    x_max = min(
        width,
        int(round(x)) + half_search + 1
    )

    y_min = max(
        0,
        int(round(y)) - half_search
    )

    y_max = min(
        height,
        int(round(y)) + half_search + 1
    )


    search_data = data[
        y_min:y_max,
        x_min:x_max
    ]


    if search_data.size == 0:

        raise ValueError(
            "Search region is empty."
        )


    # --------------------------------------------------------
    # Remove invalid values
    # --------------------------------------------------------

    valid = np.isfinite(search_data)

    if np.sum(valid) < minimum_pixels:

        raise ValueError(
            "Not enough valid pixels in search region."
        )


    # --------------------------------------------------------
    # Estimate local background
    #
    # Use the median of the search region.
    # --------------------------------------------------------

    background = np.median(
        search_data[valid]
    )


    # --------------------------------------------------------
    # Subtract background
    # --------------------------------------------------------

    signal = (
        search_data - background
    )


    signal[~valid] = 0


    # Negative values cannot contribute to the centroid.
    signal[signal < 0] = 0


    # --------------------------------------------------------
    # Find brightest pixel
    # --------------------------------------------------------

    brightest_index = np.unravel_index(
        np.argmax(signal),
        signal.shape
    )

    brightest_y = (
        y_min + brightest_index[0]
    )

    brightest_x = (
        x_min + brightest_index[1]
    )


    # --------------------------------------------------------
    # Smaller region around brightest pixel
    # --------------------------------------------------------

    half_centroid = centroid_size // 2

    cx_min = max(
        0,
        brightest_x - half_centroid
    )

    cx_max = min(
        width,
        brightest_x + half_centroid + 1
    )

    cy_min = max(
        0,
        brightest_y - half_centroid
    )

    cy_max = min(
        height,
        brightest_y + half_centroid + 1
    )


    centroid_data = data[
        cy_min:cy_max,
        cx_min:cx_max
    ]


    # --------------------------------------------------------
    # Calculate local background again
    # --------------------------------------------------------

    valid = np.isfinite(
        centroid_data
    )

    if np.sum(valid) < minimum_pixels:

        raise ValueError(
            "Not enough valid pixels around star."
        )


    local_background = np.median(
        centroid_data[valid]
    )


    signal = (
        centroid_data
        - local_background
    )

    signal[~valid] = 0

    signal[signal < 0] = 0


    total_signal = np.sum(
        signal
    )


    if total_signal <= 0:

        raise ValueError(
            "No positive stellar signal found."
        )


    # --------------------------------------------------------
    # Coordinate grid
    # --------------------------------------------------------

    yy, xx = np.mgrid[
        cy_min:cy_max,
        cx_min:cx_max
    ]


    # --------------------------------------------------------
    # Weighted centroid
    # --------------------------------------------------------

    centroid_x = (
        np.sum(
            xx * signal
        )
        / total_signal
    )

    centroid_y = (
        np.sum(
            yy * signal
        )
        / total_signal
    )


    return (
        centroid_x,
        centroid_y
    )


# ============================================================
# MEASURE STAR FLUX
# ============================================================

def measure_star(
    data,
    x,
    y,
    aperture_radius,
    background_inner_radius,
    background_outer_radius
):

    height, width = data.shape


    # --------------------------------------------------------
    # Region containing aperture + background annulus
    # --------------------------------------------------------

    y_min = max(
        0,
        int(
            np.floor(
                y - background_outer_radius
            )
        )
    )

    y_max = min(
        height,
        int(
            np.ceil(
                y + background_outer_radius + 1
            )
        )
    )

    x_min = max(
        0,
        int(
            np.floor(
                x - background_outer_radius
            )
        )
    )

    x_max = min(
        width,
        int(
            np.ceil(
                x + background_outer_radius + 1
            )
        )
    )


    # --------------------------------------------------------
    # Coordinate grid
    # --------------------------------------------------------

    yy, xx = np.mgrid[
        y_min:y_max,
        x_min:x_max
    ]


    distances = np.sqrt(
        (xx - x) ** 2
        +
        (yy - y) ** 2
    )


    # --------------------------------------------------------
    # Aperture
    # --------------------------------------------------------

    aperture_mask = (
        distances <= aperture_radius
    )


    # --------------------------------------------------------
    # Background annulus
    # --------------------------------------------------------

    background_mask = (
        (distances >= background_inner_radius)
        &
        (distances <= background_outer_radius)
    )


    image_region = data[
        y_min:y_max,
        x_min:x_max
    ]


    aperture_pixels = (
        image_region[aperture_mask]
    )

    background_pixels = (
        image_region[background_mask]
    )


    # --------------------------------------------------------
    # Remove NaN / infinite values
    # --------------------------------------------------------

    aperture_pixels = aperture_pixels[
        np.isfinite(aperture_pixels)
    ]

    background_pixels = background_pixels[
        np.isfinite(background_pixels)
    ]


    if len(aperture_pixels) == 0:

        raise ValueError(
            "No valid pixels inside aperture."
        )


    if len(background_pixels) == 0:

        raise ValueError(
            "No valid pixels inside background annulus."
        )


    # --------------------------------------------------------
    # Background
    # --------------------------------------------------------

    background_median = np.median(
        background_pixels
    )


    # --------------------------------------------------------
    # Raw flux
    # --------------------------------------------------------

    raw_flux = np.sum(
        aperture_pixels
    )


    # --------------------------------------------------------
    # Background contribution
    # --------------------------------------------------------

    background_flux = (
        background_median
        *
        len(aperture_pixels)
    )


    # --------------------------------------------------------
    # Corrected flux
    # --------------------------------------------------------

    corrected_flux = (
        raw_flux
        -
        background_flux
    )


    return (
        raw_flux,
        corrected_flux,
        background_median,
        len(aperture_pixels)
    )


# ============================================================
# SAVE STAR CUTOUT
# ============================================================

def save_star_cutout(
    data,
    header,
    x,
    y,
    star_name,
    filename
):

    # --------------------------------------------------------
    # Center
    # --------------------------------------------------------

    x_center = int(
        round(x)
    )

    y_center = int(
        round(y)
    )


    half_size = cutout_size // 2


    # --------------------------------------------------------
    # Boundaries
    # --------------------------------------------------------

    x_min = max(
        0,
        x_center - half_size
    )

    x_max = min(
        data.shape[1],
        x_center + half_size
    )

    y_min = max(
        0,
        y_center - half_size
    )

    y_max = min(
        data.shape[0],
        y_center + half_size
    )


    # --------------------------------------------------------
    # Extract cutout
    # --------------------------------------------------------

    cutout = data[
        y_min:y_max,
        x_min:x_max
    ]


    # --------------------------------------------------------
    # Header
    # --------------------------------------------------------

    cutout_header = header.copy()


    cutout_header["STARX"] = (
        x,
        "Star X position in original image"
    )

    cutout_header["STARY"] = (
        y,
        "Star Y position in original image"
    )

    cutout_header["XMIN"] = (
        x_min,
        "X coordinate of cutout origin"
    )

    cutout_header["YMIN"] = (
        y_min,
        "Y coordinate of cutout origin"
    )


    # --------------------------------------------------------
    # Star folder
    # --------------------------------------------------------

    star_folder = (
        cutout_folder
        / star_name
    )

    star_folder.mkdir(
        parents=True,
        exist_ok=True
    )


    # --------------------------------------------------------
    # Create unique filename
    # --------------------------------------------------------

    base_name = filename.name

    if base_name.lower().endswith(".fits"):

        base_name = base_name[:-5]


    output_file = (
        star_folder
        /
        f"{star_name}_{base_name}_cutout.fits"
    )


    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    fits.writeto(
        output_file,
        cutout,
        header=cutout_header,
        overwrite=True
    )


    print(
        f"    Cutout saved: "
        f"{output_file.name}"
    )


# ============================================================
# RESULTS
# ============================================================

results = {
    star_name: {
        "image": [],
        "x": [],
        "y": [],
        "raw_flux": [],
        "flux": [],
        "background": [],
        "n_pixels": []
    }
    for star_name in stars
}


# ============================================================
# CURRENT STAR POSITIONS
# ============================================================

current_positions = {
    star_name: (
        position["x"],
        position["y"]
    )
    for star_name, position in stars.items()
}


# ============================================================
# PROCESS ALL IMAGES
# ============================================================

for image_number, filename in enumerate(
    image_files,
    start=1
):

    print()
    print("=" * 70)

    print(
        f"IMAGE {image_number}/{len(image_files)}"
    )

    print("=" * 70)

    print(
        filename.name
    )

    print()


    # --------------------------------------------------------
    # Read image
    # --------------------------------------------------------

    try:

        with fits.open(filename) as hdul:

            data = hdul[0].data
            header = hdul[0].header.copy()

    except Exception as error:

        print(
            f"ERROR reading image: {error}"
        )

        continue


    if data is None:

        print(
            "ERROR: image contains no data."
        )

        continue


    data = np.asarray(
        data,
        dtype=np.float64
    )


    # ========================================================
    # FIND STAR POSITIONS
    # ========================================================

    print("-" * 70)
    print("FINDING STAR POSITIONS")
    print("-" * 70)

    print()


    for star_name in stars:

        old_x, old_y = (
            current_positions[star_name]
        )


        try:

            new_x, new_y = find_centroid(
                data,
                old_x,
                old_y,
                search_size,
                centroid_size
            )


            # ------------------------------------------------
            # Distance moved
            # ------------------------------------------------

            movement = np.sqrt(
                (new_x - old_x) ** 2
                +
                (new_y - old_y) ** 2
            )


            # ------------------------------------------------
            # Update position
            # ------------------------------------------------

            current_positions[star_name] = (
                new_x,
                new_y
            )


            print(
                f"{star_name}:"
            )

            print(
                f"    Previous: "
                f"x={old_x:.3f}, "
                f"y={old_y:.3f}"
            )

            print(
                f"    New:      "
                f"x={new_x:.3f}, "
                f"y={new_y:.3f}"
            )

            print(
                f"    Movement: "
                f"{movement:.3f} pixels"
            )


        except Exception as error:

            print(
                f"    ERROR tracking "
                f"{star_name}: {error}"
            )

            continue


    print()


    # ========================================================
    # SAVE CUTOUTS
    # ========================================================

    print("-" * 70)
    print("SAVING STAR CUTOUTS")
    print("-" * 70)

    print()


    for star_name in stars:

        x, y = (
            current_positions[star_name]
        )


        try:

            save_star_cutout(
                data,
                header,
                x,
                y,
                star_name,
                filename
            )

        except Exception as error:

            print(
                f"    ERROR saving "
                f"{star_name} cutout: "
                f"{error}"
            )


    print()


    # ========================================================
    # MEASURE FLUX
    # ========================================================

    print("-" * 70)
    print("MEASURING STAR FLUX")
    print("-" * 70)

    print()


    for star_name in stars:

        x, y = (
            current_positions[star_name]
        )


        try:

            (
                raw_flux,
                corrected_flux,
                background,
                n_pixels
            ) = measure_star(
                data,
                x,
                y,
                aperture_radius,
                background_inner_radius,
                background_outer_radius
            )


        except Exception as error:

            print(
                f"    ERROR measuring "
                f"{star_name}: {error}"
            )

            continue


        # ----------------------------------------------------
        # Save results
        # ----------------------------------------------------

        results[star_name]["image"].append(
            filename.name
        )

        results[star_name]["x"].append(
            x
        )

        results[star_name]["y"].append(
            y
        )

        results[star_name]["raw_flux"].append(
            raw_flux
        )

        results[star_name]["flux"].append(
            corrected_flux
        )

        results[star_name]["background"].append(
            background
        )

        results[star_name]["n_pixels"].append(
            n_pixels
        )


        # ----------------------------------------------------
        # Print measurements
        # ----------------------------------------------------

        print(
            f"{star_name}:"
        )

        print(
            f"    X = {x:.3f}"
        )

        print(
            f"    Y = {y:.3f}"
        )

        print(
            f"    Raw flux = "
            f"{raw_flux:.2f}"
        )

        print(
            f"    Corrected flux = "
            f"{corrected_flux:.2f}"
        )

        print(
            f"    Background = "
            f"{background:.2f}"
        )

        print(
            f"    Pixels = "
            f"{n_pixels}"
        )

        print()


# ============================================================
# SAVE INDIVIDUAL PHOTOMETRY FILES
# ============================================================

print()
print("=" * 70)
print("SAVING INDIVIDUAL PHOTOMETRY")
print("=" * 70)

print()


for star_name in stars:

    table = Table()


    table["IMAGE"] = results[
        star_name
    ]["image"]


    table["X"] = results[
        star_name
    ]["x"]


    table["Y"] = results[
        star_name
    ]["y"]


    table["RAW_FLUX"] = results[
        star_name
    ]["raw_flux"]


    table["FLUX"] = results[
        star_name
    ]["flux"]


    table["BACKGROUND"] = results[
        star_name
    ]["background"]


    table["N_PIXELS"] = results[
        star_name
    ]["n_pixels"]


    output_file = (
        output_folder
        /
        f"{star_name}.fits"
    )


    table.write(
        output_file,
        overwrite=True
    )


    print(
        f"Saved: {output_file}"
    )


# ============================================================
# SAVE COMBINED PHOTOMETRY TABLE
# ============================================================

combined_table = Table()


combined_table["IMAGE"] = results[
    "TOI-4791b"
]["image"]


# ------------------------------------------------------------
# Add position and flux information for every star
# ------------------------------------------------------------

for star_name in stars:

    combined_table[
        f"{star_name}_X"
    ] = results[
        star_name
    ]["x"]


    combined_table[
        f"{star_name}_Y"
    ] = results[
        star_name
    ]["y"]


    combined_table[
        f"{star_name}_RAW_FLUX"
    ] = results[
        star_name
    ]["raw_flux"]


    combined_table[
        f"{star_name}_FLUX"
    ] = results[
        star_name
    ]["flux"]


    combined_table[
        f"{star_name}_BACKGROUND"
    ] = results[
        star_name
    ]["background"]


# ============================================================
# SAVE COMBINED FILE
# ============================================================

combined_output = (
    output_folder
    /
    "comparison_stars.fits"
)


combined_table.write(
    combined_output,
    overwrite=True
)


print()

print(
    "Saved combined table:"
)

print(
    f"  {combined_output}"
)


# ============================================================
# FINISHED
# ============================================================

print()
print("=" * 70)
print("PHOTOMETRY FINISHED")
print("=" * 70)

print()

print("Photometry files:")

for star_name in stars:

    print(
        f"  {output_folder / f'{star_name}.fits'}"
    )

print(
    f"  {combined_output}"
)

print()

print("Cutouts:")

for star_name in stars:

    print(
        f"  {cutout_folder / star_name}"
    )

print()