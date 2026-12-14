# Stomata counter

Counts stomata in photos of leaf epidermal impressions or peels and reports stomatal density (stomata/mm²) as an Excel workbook with statistics, CSV tables and a results page that shows every photo with the detected stomata boxed.

It runs on your own computer, from a terminal.

## Install (once, before class)

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/).

   macOS or Linux:

   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

   Windows (PowerShell):

   ```powershell
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```

2. Open a new terminal and install the counter. It downloads several hundred MB, so do this on a good connection.

   ```bash
   uv tool install --with-executables-from ultralytics git+https://github.com/waleedsoil/stomata-detection-pipeline@v2.0.0
   ```

   If the terminal then says `stomata` is not found, run `uv tool update-shell` and open a new terminal.

## Count your photos

### 1. Arrange them

One folder per treatment or run. Name each photo `plant_replicate`:

```
ClassPhotos/
├── Control/
│   ├── P01_1.jpg
│   └── P01_2.jpg
└── Drought/
    ├── P02_1.jpg
    └── P02_2.jpg
```

JPG, PNG, TIFF and BMP work. HEIC (the iPhone default) does not: set the camera to "Most Compatible" or export as JPG. Files it cannot read are listed, not silently skipped.

### 2. Know your field area

The area of leaf visible in one photo, in mm²: width × height of the field of view, measured with a stage micrometer. It is different for every microscope, camera and magnification, and every density depends on it.

### 3. Run it

Type `stomata`, press Enter, and answer the questions. Or in one line:

```bash
stomata count ClassPhotos --area 0.48
```

The results page opens when it is done.

| File in the results folder | What it is |
| :--- | :--- |
| `index.html` | Every photo with boxes, counts and flags; mean density per group |
| `stomata_density_report.xlsx` | Density per plant, summary statistics, tests, run settings |
| `images.xlsx` | One row per photo; edit this to correct results |
| `density_by_run_tidy.csv` | One row per plant and run, for R, JASP or SPSS |
| `master_density_log_WIDE.csv` | One row per plant with runs side by side |

### 4. Check and correct

Look at the photos listed under **Check these**: nothing found, or replicates of one plant differing by more than 25%.

Open `images.xlsx`. Type the right number into `corrected_count`, or fix `plant`, `run` or `replicate` if a file name was read wrongly. Save, close Excel, then:

```bash
stomata report path/to/results
```

The model is not run again, and your corrections are kept.

## Statistics in the workbook

Replicates are averaged first, so each plant counts once.

| You have | The `Summary` sheet shows |
| :--- | :--- |
| Any group | n, mean, SD, standard error, 95% confidence interval, CV, minimum, median, maximum, bar chart |
| Two groups of different plants | Welch t-test |
| The same plants measured twice (`--paired`) | Paired t-test |
| Three or more groups | One-way ANOVA (no post-hoc test) |

The values are live formulas. Designs with two factors or repeated measures over three or more runs are not covered; load the tidy CSV into JASP or R.

## Options

| Option | Meaning |
| :--- | :--- |
| `--area` | Field area of one photo in mm² (required) |
| `-o` | Results folder; default is a new `stomata_results_<time>` |
| `--paired` | The same plants appear in both runs |
| `--conf` | Detection confidence, default 0.55 |
| `-m` | Your own trained model |
| `--id-regex` | Pattern for the plant number, if the names above do not fit |
| `--no-images` | Do not save the boxed photos |

`stomata <command> --help` lists everything.

## How accurate is it?

**Not yet measured on photos the model has not seen.** The bundled model was trained on very few images from one species and one microscope, and the scores published with earlier versions appear to have been measured on the training images. Treat its counts as a first pass until you have checked it on your own material:

```bash
stomata validate my_photos my_labels
```

Label about 20 photos by hand first (see below). `validate` reports the mean error per photo, its direction, and how many photos are within one stoma.

## Train it on your own species

```bash
uvx --from labelimgplusplus labelimgpp my_photos my_labels/classes.txt my_labels
```

Set the save format to **YOLO**. To correct the model's guesses instead of starting from nothing, run `stomata draft my_photos my_labels` first (not for photos you will use with `validate`).

```bash
stomata check my_photos my_labels
stomata split my_photos my_labels -o yolo_dataset
```

`split` prints the `yolo detect train` command to run next. Use the resulting `best.pt` with `stomata count ... -m best.pt`.

## Development

```bash
uv sync
uv run pytest
uv run stomata count sample_data/Demo_Experiment --area 0.48
```

## Authors (CRediT)

- **Waleed Ramzan**, lead developer: conceptualization, software, methodology, data curation, validation, visualization. ORCID [0009-0006-9274-645X](https://orcid.org/0009-0006-9274-645X)
- **Ahmad Tariq**, supporting developer: software, initial model training. ORCID [0009-0008-1066-5539](https://orcid.org/0009-0008-1066-5539)
- **Irsa Ejaz**, principal investigator: supervision, resources, review. ORCID [0000-0002-7622-9309](https://orcid.org/0000-0002-7622-9309)

To cite the software, use **Cite this repository** on GitHub.

## Licence

[GNU AGPL-3.0](LICENSE), matching [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics), on which the detector is built. Copyright 2026 Waleed Ramzan, Ahmad Tariq and Irsa Ejaz. Your photos, counts and reports are yours.
