# Stomata counter

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25247901.svg)](https://doi.org/10.5281/zenodo.25247901)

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
   uv tool install --with-executables-from ultralytics https://github.com/waleedsoil/stomata-detection-pipeline/archive/refs/tags/v2.0.1.zip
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

On 20 photos that were not used for training, with 561 stomata counted by hand:

| Measure | Result |
| --- | --- |
| Mean error per photo | 0.75 stomata |
| Mean percent error | 2.9% |
| Bias (model minus hand count) | +0.35 stomata per photo |
| Photos within one stoma | 17 of 20 |

Read these with their limits:

- The photos come from one experiment and one microscope, and are not public.
- The bundled model was trained on very few images from one species.
- The hand counts were revised after comparing them with the model's detections, which can favour the model.

Check it on your own material before relying on the counts:

```bash
stomata validate my_photos my_labels
```

Label about 20 photos by hand first (steps 1 to 3 below, without `stomata draft`). `validate` reports the mean error per photo, its direction, and how many photos are within one stoma.

## Train it on your own species

Put the photos you will train on in one folder, here `my_photos`. Keep the photos you use for `validate` in a different folder and never train on them.

### 1. Make the labels folder

Create a folder `my_labels`, and in it a text file `classes.txt` with one line:

```
stomata
```

### 2. Draw the boxes

```bash
uvx --from labelimgplusplus labelimgpp my_photos my_labels/classes.txt my_labels
```

In the labelling window:

- **File** menu: change the save format until it says **YOLO** (Ctrl+Y, on a Mac Cmd+Y). It starts as PascalVOC.
- Right-hand panel: tick **Use default label** and choose `stomata`.
- **View** menu: tick **Save on Navigate**.
- Press **W** and drag a box around each stoma, including those cut off at the edge. **D** goes to the next photo.

To start from the model's guesses instead of empty photos, run `stomata draft my_photos my_labels` before this step, then correct its boxes. Do not do this for `validate` photos.

### 3. Check the labels

```bash
stomata check my_photos my_labels
```

It draws your boxes into a `label_check` folder.

### 4. Split and train

```bash
stomata split my_photos my_labels -o yolo_dataset
```

`split` prints a `yolo detect train` command. Run it. Training on a laptop without a graphics card is slow; when it ends it prints where it saved `best.pt`.

### 5. Use your model

```bash
stomata validate my_test_photos my_test_labels -m path/to/best.pt
stomata count ClassPhotos --area 0.48 -m path/to/best.pt
```

### Comparing retraining recipes

If you have only a few hand-labelled photos, this trains five models, each scored on photos it did not see, then one final model on everything (run from a clone of this repository):

```bash
uv run python scripts/cross_validate.py my_test_photos my_test_labels --extra my_photos my_labels
```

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

To cite the software, use **Cite this repository** on GitHub, or the DOI [10.5281/zenodo.25247901](https://doi.org/10.5281/zenodo.25247901), which always points to the latest version.

## Licence

[GNU AGPL-3.0](LICENSE), matching [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics), on which the detector is built. Copyright 2026 Waleed Ramzan, Ahmad Tariq and Irsa Ejaz. Your photos, counts and reports are yours.
