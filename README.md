# photo-organizer-ai

Puts a messy photo folder in order on your own computer: folders by date, exact copies set apart, and a web page to compare each pair before you delete anything. An experimental part groups photos by person and finds cats and dogs.

![The duplicate viewer, with drawn test pictures](docs/viewer.png)

## 1. Organize a folder

Needs Python 3.9 or later. The real run moves files, so try it first on a copy of a few photos.

```bash
git clone https://github.com/Davidtar12/photo-organizer-ai.git
cd photo-organizer-ai
python -m venv venv
venv\Scripts\activate          # macOS and Linux: source venv/bin/activate
pip install -r requirements.txt

# Simulation: moves nothing, only writes reports
python photo-organizer.py --root "C:\path\to\photos" --dry-run

# Real run: moves the files
python photo-organizer.py --root "C:\path\to\photos"
```

In your photo folder you get:

```
Organized/2024/03-March/   photos and videos, by the date they were taken
duplicates/                exact copies; one of each stays in Organized
photo_reports/             summary.html, a map, and lists of events and bursts
duplicates.csv             the pairs, for the viewer
```

- This script deletes nothing. A file that it cannot read stays where it was and is listed in `photo_reports/extraction_issues.json`.
- Only exact copies are set apart. Photos taken within 3 seconds of each other are listed as a group in `similar_groups.json`.
- A photo without a date inside, and every video, goes by the date of the file.

Useful options: `--max-photos 100` to try a few, `--event-gap-hours 2` to split events, `--no-map`, `--allow-truncated` for damaged JPEG files. `--help` lists them all.

**iPhone photos (HEIC).** Run `pip install pillow-heif` and set the variable `PHOTO_ORG_ENABLE_HEIF=1`.

**Folders by place.** With `pip install geopy`, the folder also gets the nearest place name: `Organized/2024/03-March/Plaza de Bolívar`. To find the names, the script sends the coordinates of your photos, not the photos, to OpenStreetMap's public service, also in a simulation. Without geopy it sends nothing.

## 2. Review the copies

Needs Node.js 18 or later.

```bash
cd duplicate-viewer-app
pip install -r backend/requirements.txt
npm install
$env:PHOTO_ROOT = "C:\path\to\photos"     # macOS and Linux: export PHOTO_ROOT=/path/to/photos
npm run start-all
```

Open http://localhost:3000.

> **Deleting is permanent.** *Keep* on one photo deletes the other at once, without asking, and nothing goes to the recycle bin. The [viewer's README](duplicate-viewer-app/README.md) says what each button and key does.

## 3. Find people, cats and dogs (experimental)

Needs Python 3.10 or 3.11 and its own environment, because its packages are older. On Windows, installing `insightface` also needs the Microsoft C++ Build Tools.

```bash
python -m venv face_browser/venv
face_browser\venv\Scripts\activate          # macOS and Linux: source face_browser/venv/bin/activate
pip install -r face_browser/backend/requirements.txt
```

**People.** Finds the faces, groups them by person and shows the groups on a web page. You do not label anything first.

```bash
$env:FACE_BROWSER_ORGANIZED_DIR = "C:\path\to\photos\Organized"
$env:FACE_BROWSER_TRASH_DIR = "C:\path\to\photos\trash"     # photos that you delete on the page are moved here
python face_browser/run_pipeline.py
python run_backend.py
```

Open http://localhost:5052. The first run downloads the models, about 280 MB. It works without a graphics card; with an NVIDIA card, see the note in the requirements file.

**Cats and dogs.** Copies the photos that show one to `pets/cats` and `pets/dogs`. The originals stay where they are.

```bash
python extract_dogs_cats.py --path "C:\path\to\photos" --output pets
```

The pet pages of the web app stay empty unless you train your own model with `train_dog_classifier.py`.

## What was tested

On Windows 11, December 2026, with drawn pictures and public test images: part 1 with Python 3.9 and 3.12, part 2 with Node.js 22 and Chrome, part 3 with Python 3.11, without a graphics card and with only five pictures. Not tested on macOS or Linux.

The other scripts in this folder are tools I wrote for my own library. Several delete files, and most have the folder written inside: read them before you run them. The other `.md` files are notes from that time; follow this page instead.

## Built with

Python · InsightFace · YOLOv8 (Ultralytics) · FAISS · Flask · React
AI-assisted development (Claude, GitHub Copilot) — architecture, requirements, QA validation and debugging by me.

## License

[MIT](LICENSE) for this code. Two things it uses have their own terms:

- `ultralytics` (YOLOv8) is AGPL-3.0: if you distribute a program that includes it, the whole program follows the AGPL.
- The face model that InsightFace downloads (`buffalo_l`) is [for non-commercial research only](https://github.com/deepinsight/insightface#license).
