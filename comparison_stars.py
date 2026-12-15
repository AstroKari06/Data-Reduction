from astropy.io import fits
from astropy.table import Table
from astropy.time import Time
from pathlib import Path
import numpy as np


# ============================================================
# PATHS
# ============================================================

data_folder = Path("/mnt/c/Data")

input_folder = data_folder / "Reduced"
output_folder = data_folder / "Photometry_Output"

output_folder.mkdir(parents=True, exist_ok=True)

cutout_folder = output_folder / "Cutouts"
cutout_folder.mkdir(parents=True, exist_ok=True)


# ============================================================
# SETTINGS
# ============================================================

target_name = "TOI-4791b"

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


# Star tracking
search_size = 25
centroid_size = 15
minimum_pixels = 5


# Photometry
aperture_radius = 8.0
background_inner_radius = 12.0
background_outer_radius = 18.0


# Cutouts
cutout_size = 50


# ============================================================
# FIND INPUT IMAGES
# ============================================================

image_files = sorted(
    file
    for file in input_folder.glob("*.fits")
    if file.is_file()
    and target_name in file.name
)

print()
print("============================================================")
print("PHOTOMETRY")
print("============================================================")
print()

print(f"Input folder: {input_folder}")
print(f"Output folder: {output_folder}")
print()

print(f"Found {len(image_files)} images.")

if len(image_files) == 0:
    print("No images found.")
    raise SystemExit


# ============================================================
# RESULTS STORAGE
# ============================================================

results = {
    "TOI-4791b": [],
    "Comparison_1": [],
    "Comparison_2": []
}


# ============================================================
# FIND CENTROID
# ============================================================

def find_centroid(data, x, y, search_size, centroid_size):

    height, width = data.shape

    half_search = search_size // 2

    x_center = int(round(x))
    y_center = int(round(y))

    x1 = max(0, x_center - half_search)
    x2 = min(width, x_center + half_search + 1)

    y1 = max(0, y_center - half_search)
    y2 = min(height, y_center + half_search + 1)

    search = data[y1:y2, x1:x2]

    if search.size == 0:
        return None

    finite = np.isfinite(search)

    if not np.any(finite):
        return None

    background = np.median(search[finite])

    signal = search - background

    signal[~finite] = 0

    signal[signal < 0] = 0

    if np.sum(signal) <= 0:
        return None

    brightest_y, brightest_x = np.unravel_index(
        np.argmax(signal),
        signal.shape
    )

    brightest_x += x1
    brightest_y += y1

    half_centroid = centroid_size // 2

    cx1 = max(0, brightest_x - half_centroid)
    cx2 = min(width, brightest_x + half_centroid + 1)

    cy1 = max(0, brightest_y - half_centroid)
    cy2 = min(height, brightest_y + half_centroid + 1)

    region = data[cy1:cy2, cx1:cx2]

    finite = np.isfinite(region)

    if not np.any(finite):
        return None

    background = np.median(region[finite])

    signal = region - background

    signal[~finite] = 0
    signal[signal < 0] = 0

    total_signal = np.sum(signal)

    if total_signal <= 0:
        return None

    yy, xx = np.indices(signal.shape)

    centroid_x = np.sum(xx * signal) / total_signal + cx1
    centroid_y = np.sum(yy * signal) / total_signal + cy1

    return centroid_x, centroid_y


# ============================================================
# MEASURE STAR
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

    radius = int(np.ceil(background_outer_radius))

    x_center = int(round(x))
    y_center = int(round(y))

    x1 = max(0, x_center - radius)
    x2 = min(width, x_center + radius + 1)

    y1 = max(0, y_center - radius)
    y2 = min(height, y_center + radius + 1)

    region = data[y1:y2, x1:x2]

    yy, xx = np.indices(region.shape)

    dx = xx + x1 - x
    dy = yy + y1 - y

    distance = np.sqrt(dx**2 + dy**2)

    aperture_mask = distance <= aperture_radius

    background_mask = (
        (distance >= background_inner_radius)
        &
        (distance <= background_outer_radius)
    )

    finite_mask = np.isfinite(region)

    aperture_mask &= finite_mask
    background_mask &= finite_mask

    if np.sum(aperture_mask) < minimum_pixels:
        return None

    if np.sum(background_mask) == 0:
        return None

    aperture_values = region[aperture_mask]
    background_values = region[background_mask]

    background = np.median(background_values)

    raw_flux = np.sum(aperture_values)

    background_flux = background * np.sum(aperture_mask)

    corrected_flux = raw_flux - background_flux

    return {
        "raw_flux": float(raw_flux),
        "flux": float(corrected_flux),
        "background": float(background),
        "n_pixels": int(np.sum(aperture_mask))
    }


# ============================================================
# SAVE CUTOUT
# ============================================================

def save_star_cutout(
    data,
    header,
    x,
    y,
    star_name,
    image_file
):

    height, width = data.shape

    half_size = cutout_size // 2

    x_center = int(round(x))
    y_center = int(round(y))

    x1 = max(0, x_center - half_size)
    x2 = min(width, x_center + half_size)

    y1 = max(0, y_center - half_size)
    y2 = min(height, y_center + half_size)

    cutout = data[y1:y2, x1:x2]

    star_folder = cutout_folder / star_name
    star_folder.mkdir(parents=True, exist_ok=True)

    base_name = image_file.stem

    output_file = (
        star_folder
        / f"{star_name}_{base_name}_cutout.fits"
    )

    new_header = header.copy()

    new_header["STARX"] = float(x)
    new_header["STARY"] = float(y)
    new_header["XMIN"] = int(x1)
    new_header["YMIN"] = int(y1)

    fits.writeto(
        output_file,
        cutout,
        header=new_header,
        overwrite=True
    )


# ============================================================
# PROCESS IMAGES
# ============================================================

previous_positions = {
    star_name: (
        star_data["x"],
        star_data["y"]
    )
    for star_name, star_data in stars.items()
}


for image_number, image_file in enumerate(image_files):

    print()
    print("------------------------------------------------------------")
    print(f"Image {image_number + 1}/{len(image_files)}")
    print(image_file.name)
    print("------------------------------------------------------------")

    try:

        with fits.open(image_file) as hdul:

            data = hdul[0].data.astype(float)
            header = hdul[0].header.copy()

    except Exception as error:

        print(f"ERROR opening image: {error}")
        continue


    if data is None or data.ndim != 2:

        print("ERROR: image does not contain 2D image data.")
        continue


    # --------------------------------------------------------
    # Process each star
    # --------------------------------------------------------

    for star_name in stars:

        previous_x, previous_y = previous_positions[star_name]

        print()
        print(f"  {star_name}")
        print(
            f"  Previous position: "
            f"x={previous_x:.2f}, y={previous_y:.2f}"
        )


        # ----------------------------------------------------
        # Find current position
        # ----------------------------------------------------

        position = find_centroid(
            data,
            previous_x,
            previous_y,
            search_size,
            centroid_size
        )


        if position is None:

            print("  Could not find star.")

            results[star_name].append({
                "image": image_file.name,
                "x": np.nan,
                "y": np.nan,
                "raw_flux": np.nan,
                "flux": np.nan,
                "background": np.nan,
                "n_pixels": 0
            })

            continue


        x, y = position

        previous_positions[star_name] = (x, y)

        print(
            f"  Current position: "
            f"x={x:.2f}, y={y:.2f}"
        )


        # ----------------------------------------------------
        # Photometry
        # ----------------------------------------------------

        measurement = measure_star(
            data,
            x,
            y,
            aperture_radius,
            background_inner_radius,
            background_outer_radius
        )


        if measurement is None:

            print("  Photometry failed.")

            results[star_name].append({
                "image": image_file.name,
                "x": x,
                "y": y,
                "raw_flux": np.nan,
                "flux": np.nan,
                "background": np.nan,
                "n_pixels": 0
            })

            continue


        print(
            f"  Raw flux:       {measurement['raw_flux']:.3f}"
        )

        print(
            f"  Corrected flux: {measurement['flux']:.3f}"
        )

        print(
            f"  Background:     {measurement['background']:.3f}"
        )


        # ----------------------------------------------------
        # Save result
        # ----------------------------------------------------

        results[star_name].append({
            "image": image_file.name,
            "x": x,
            "y": y,
            "raw_flux": measurement["raw_flux"],
            "flux": measurement["flux"],
            "background": measurement["background"],
            "n_pixels": measurement["n_pixels"]
        })


        # ----------------------------------------------------
        # Save cutout
        # ----------------------------------------------------

        save_star_cutout(
            data,
            header,
            x,
            y,
            star_name,
            image_file
        )


# ============================================================
# SAVE INDIVIDUAL FITS TABLES
# ============================================================

print()
print("============================================================")
print("SAVING FITS TABLES")
print("============================================================")


for star_name in results:

    table = Table({
        "IMAGE": [
            row["image"]
            for row in results[star_name]
        ],

        "X": [
            row["x"]
            for row in results[star_name]
        ],

        "Y": [
            row["y"]
            for row in results[star_name]
        ],

        "RAW_FLUX": [
            row["raw_flux"]
            for row in results[star_name]
        ],

        "FLUX": [
            row["flux"]
            for row in results[star_name]
        ],

        "BACKGROUND": [
            row["background"]
            for row in results[star_name]
        ],

        "N_PIXELS": [
            row["n_pixels"]
            for row in results[star_name]
        ]
    })


    output_file = output_folder / f"{star_name}.fits"

    table.write(
        output_file,
        format="fits",
        overwrite=True
    )

    print(f"Saved: {output_file}")


# ============================================================
# CREATE COMBINED FITS TABLE
# ============================================================

combined_columns = {
    "IMAGE": [
        row["image"]
        for row in results["TOI-4791b"]
    ]
}


for star_name in results:

    combined_columns[f"{star_name}_X"] = [
        row["x"]
        for row in results[star_name]
    ]

    combined_columns[f"{star_name}_Y"] = [
        row["y"]
        for row in results[star_name]
    ]

    combined_columns[f"{star_name}_RAW_FLUX"] = [
        row["raw_flux"]
        for row in results[star_name]
    ]

    combined_columns[f"{star_name}_FLUX"] = [
        row["flux"]
        for row in results[star_name]
    ]

    combined_columns[f"{star_name}_BACKGROUND"] = [
        row["background"]
        for row in results[star_name]
    ]


combined_table = Table(combined_columns)

combined_file = output_folder / "comparison_stars.fits"

combined_table.write(
    combined_file,
    format="fits",
    overwrite=True
)

print(f"Saved: {combined_file}")


# ============================================================
# CREATE ASTROIMAGEJ MEASUREMENT FILE
# ============================================================

print()
print("============================================================")
print("CREATING ASTROIMAGEJ MEASUREMENTS")
print("============================================================")


aij_file = output_folder / "AIJ_measurements.txt"


with open(aij_file, "w") as f:

    # --------------------------------------------------------
    # Header
    # --------------------------------------------------------

    f.write(
        "IMAGE\t"
        "JD\t"
        "BJD_TDB\t"
        "AIRMASS\t"

        "TOI-4791b_X\t"
        "TOI-4791b_Y\t"
        "TOI-4791b_FLUX\t"

        "Comparison_1_X\t"
        "Comparison_1_Y\t"
        "Comparison_1_FLUX\t"

        "Comparison_2_X\t"
        "Comparison_2_Y\t"
        "Comparison_2_FLUX\n"
    )


    # --------------------------------------------------------
    # One row per image
    # --------------------------------------------------------

    for image_number, image_file in enumerate(image_files):

        with fits.open(image_file) as hdul:

            header = hdul[0].header


        # ----------------------------------------------------
        # Observation time
        # ----------------------------------------------------

        date_obs = header.get("DATE-OBS")

        jd = np.nan
        bjd_tdb = np.nan

        if date_obs is not None:

            try:

                time = Time(
                    date_obs,
                    format="isot",
                    scale="utc"
                )

                jd = time.jd
                bjd_tdb = time.tdb.jd

            except Exception:

                try:

                    time = Time(
                        date_obs,
                        format="fits",
                        scale="utc"
                    )

                    jd = time.jd
                    bjd_tdb = time.tdb.jd

                except Exception:

                    pass


        # ----------------------------------------------------
        # Airmass
        # ----------------------------------------------------

        airmass = header.get("AIRMASS", np.nan)


        # ----------------------------------------------------
        # Measurements
        # ----------------------------------------------------

        values = [
            image_file.name,
            jd,
            bjd_tdb,
            airmass
        ]


        for star_name in [
            "TOI-4791b",
            "Comparison_1",
            "Comparison_2"
        ]:

            row = results[star_name][image_number]

            values.extend([
                row["x"],
                row["y"],
                row["flux"]
            ])


        # ----------------------------------------------------
        # Write row
        # ----------------------------------------------------

        formatted_values = []

        for value in values:

            if isinstance(value, str):

                formatted_values.append(value)

            elif value is None:

                formatted_values.append("NaN")

            else:

                try:

                    if np.isfinite(value):

                        formatted_values.append(
                            f"{value:.8f}"
                        )

                    else:

                        formatted_values.append("NaN")

                except (TypeError, ValueError):

                    formatted_values.append(str(value))


        f.write(
            "\t".join(formatted_values)
            + "\n"
        )


print()
print(f"AIJ measurement file saved:")
print(f"  {aij_file}")


# ============================================================
# CREATE SIMPLE RELATIVE-FLUX FILE
# ============================================================

print()
print("============================================================")
print("CREATING RELATIVE FLUX")
print("============================================================")


relative_file = output_folder / "AIJ_relative_flux.txt"


with open(relative_file, "w") as f:

    f.write(
        "IMAGE\t"
        "JD\t"
        "BJD_TDB\t"
        "TOI_FLUX\t"
        "COMPARISON_FLUX\t"
        "RELATIVE_FLUX\n"
    )


    for image_number, image_file in enumerate(image_files):

        with fits.open(image_file) as hdul:

            header = hdul[0].header


        date_obs = header.get("DATE-OBS")

        jd = np.nan
        bjd_tdb = np.nan

        if date_obs is not None:

            try:

                time = Time(
                    date_obs,
                    format="isot",
                    scale="utc"
                )

                jd = time.jd
                bjd_tdb = time.tdb.jd

            except Exception:

                try:

                    time = Time(
                        date_obs,
                        format="fits",
                        scale="utc"
                    )

                    jd = time.jd
                    bjd_tdb = time.tdb.jd

                except Exception:

                    pass


        target_flux = results["TOI-4791b"][image_number]["flux"]

        comparison_1_flux = results["Comparison_1"][
            image_number
        ]["flux"]

        comparison_2_flux = results["Comparison_2"][
            image_number
        ]["flux"]


        comparison_flux = (
            comparison_1_flux
            +
            comparison_2_flux
        )


        if (
            np.isfinite(target_flux)
            and np.isfinite(comparison_flux)
            and comparison_flux != 0
        ):

            relative_flux = (
                target_flux / comparison_flux
            )

        else:

            relative_flux = np.nan


        values = [
            image_file.name,
            jd,
            bjd_tdb,
            target_flux,
            comparison_flux,
            relative_flux
        ]


        formatted_values = []

        for value in values:

            if isinstance(value, str):

                formatted_values.append(value)

            elif value is None:

                formatted_values.append("NaN")

            else:

                try:

                    if np.isfinite(value):

                        formatted_values.append(
                            f"{value:.10f}"
                        )

                    else:

                        formatted_values.append("NaN")

                except (TypeError, ValueError):

                    formatted_values.append(str(value))


        f.write(
            "\t".join(formatted_values)
            + "\n"
        )


print()
print(f"Relative flux file saved:")
print(f"  {relative_file}")


# ============================================================
# FINISHED
# ============================================================

print()
print("============================================================")
print("DONE")
print("============================================================")
print()
print("Output files:")
print()
print(f"  {output_folder / 'TOI-4791b.fits'}")
print(f"  {output_folder / 'Comparison_1.fits'}")
print(f"  {output_folder / 'Comparison_2.fits'}")
print(f"  {combined_file}")
print(f"  {aij_file}")
print(f"  {relative_file}")
print()
print(f"Cutouts:")
print(f"  {cutout_folder}")
print()