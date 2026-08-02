# Search by Face

A working face-search project: point it at a folder of photos, then search
by uploading a face and get back the closest-matching photos.

Tested end-to-end on a 5-person sample set — correctly retrieves the same
person (similarity 1.000 for an exact match) and ranks different people
much lower (0.5 down to 0.005 in testing).

## How it works

1. **Detect** — MTCNN finds every face in every photo.
2. **Embed** — each face is turned into a 512-dim vector using a model
   pretrained on VGGFace2 (same person → similar vectors).
3. **Index** — vectors are stored alongside their source image path.
4. **Search** — a query face is embedded the same way, then compared to
   every vector in the index by cosine similarity. Closest matches win.

This is *similarity search*, not classification — it works on people it's
never seen before, unlike a classifier trained on fixed identities.

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install facenet-pytorch faiss-cpu gradio
```

(`faiss-cpu` isn't used yet in this version — brute-force numpy search is
fast enough for a personal photo collection. Swap it in later if you scale
to tens of thousands of faces — see "Next steps" below.)

## Usage

### Option A — command line

```bash
python face_engine.py /path/to/photos /path/to/query_face.jpg
```

Organize `/path/to/photos` however you like. If you group photos into
subfolders by person (`photos/alice/*.jpg`, `photos/bob/*.jpg`), the folder
name gets stored as a label — useful for the sanity check below, not
required for search to work.

### Option B — web app

```bash
python app.py
```

Opens a local URL. Tab 1 builds the index from a folder path you type in.
Tab 2 lets you upload a query photo and see the top 5 matches with scores.

## Before you trust it: run the sanity check

Do this on a small, controlled set (a few photos each of 3-4 people you
know) before scaling up to your whole photo library:

```python
from face_engine import FaceIndex

index = FaceIndex()
index.build_from_folder("small_test_set/")
index.same_vs_different_check("alice", "bob")
```

This prints the average similarity for same-person pairs vs different-person
pairs. Same-person should be clearly higher. If it isn't, something's wrong
upstream (bad crops, wrong images) — fix that before trusting search results
on a bigger dataset.

## Next steps (once the basics work)

- **Scale up**: swap the brute-force numpy comparison in `search()` for
  `faiss` once you have thousands of faces — it's already installed.
- **Threshold tuning**: right now search always returns top-k, even for a
  bad match. Add a minimum similarity cutoff (e.g. "no match" below 0.6)
  once you've seen enough real scores to pick a sensible number.
- **Fine-tune the embedder**: if faces in your dataset are unusual (odd
  angles, lighting, ages), fine-tuning `InceptionResnetV1` on your own data
  will do better than the off-the-shelf VGGFace2 weights.
- **Handle multiple faces per query photo**: currently only the first
  detected face in a query image is used — extend this to let the user
  pick which face if there's more than one.

## A note on data

Only use this on photos of yourself, friends, and family who are aware and
comfortable with it, or on a standard research dataset built for this
purpose (e.g. LFW — Labeled Faces in the Wild). Face search on photos of
strangers or public figures without consent raises real privacy concerns
that are worth taking seriously — this code is a technical demo, not a
license to build a surveillance tool.
