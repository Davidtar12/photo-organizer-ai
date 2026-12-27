# Duplicate viewer

A web page that shows each photo beside its exact copy and deletes the one you choose. It runs on your own computer.

![The list of pairs, with drawn test pictures](../docs/viewer.png)

## Run it

First let `photo-organizer.py` find the copies ([main README](../README.md)). It writes `duplicates.csv` in your photo folder. A simulation (`--dry-run`) is enough.

```bash
cd duplicate-viewer-app
pip install -r backend/requirements.txt
npm install
```

Tell the server which photo folder to use, then start both parts:

```bash
$env:PHOTO_ROOT = "C:\path\to\photos"     # macOS and Linux: export PHOTO_ROOT=/path/to/photos
npm run start-all
```

Open http://localhost:3000.

## Deleting is permanent

There is no undo and nothing goes to the recycle bin.

| Where | Action | What it deletes |
|---|---|---|
| List | Select and *Delete Selected* | The copy of each selected pair, after one question |
| Pair | *Keep* on a photo | **The other photo, at once** |
| Pair | *Delete* on a photo, or key `1` (the copy) or `2` (the original) | That photo, at once |
| Pair | *Delete Both*, or key `3` | Both, after one question |

Keys `←` and `→` move between pairs.

## What the server can touch

It answers only on your computer (`127.0.0.1:5000`), only to this page (`localhost:3000`), and opens or deletes only files inside `PHOTO_ROOT`.

## Development

`npm run dev` starts only the page, `npm run build` checks the types and builds it. The page is `src/AppNew.tsx`; the server is `backend/server.py`.
