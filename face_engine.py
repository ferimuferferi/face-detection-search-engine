import os
import pickle
import glob
import numpy as np
from PIL import Image
import torch
from facenet_pytorch import MTCNN, InceptionResnetV1
# os, glob -> finding files on disk
# MTCNN -> face detector
# InceptionResnetV1 -> face embedder

IMG_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


class FaceIndex:
    def __init__(self, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.mtcnn = MTCNN(image_size=160, margin=20, keep_all=True, device=self.device)
        self.embedder = InceptionResnetV1(pretrained="vggface2").eval().to(self.device)

        self.embeddings = []
        self.records = []

    def _detect_and_embed(self, image_path):
        """Returns a list of (embedding, box) for every face found in the image."""
        try:
            img = Image.open(image_path).convert("RGB")
        except Exception as e:
            print(f"  [skip] couldn't open {image_path}: {e}")
            return []

        boxes, _ = self.mtcnn.detect(img)
        if boxes is None:
            return []

        # extract aligned face crops as a batch tensor, shape (n_faces, 3, 160, 160)
        faces = self.mtcnn.extract(img, boxes, save_path=None)
        if faces is None:
            return []

        results = []
        with torch.no_grad():
            embeddings = self.embedder(faces.to(self.device)).cpu().numpy()
        for emb, box in zip(embeddings, boxes):
            results.append((emb, box))
        return results


    def build_from_folder(self, folder_path, verbose=True):
        """
        Walks folder_path recursively and indexes every face found in every image.
        Subfolder name is stored as a hint label if you organise photos by person,
        e.g. folder/alice/*.jpg, folder/bob/*.jpg — purely optional, not required.
        """
        image_paths = []
        for ext in IMG_EXTENSIONS:
            image_paths.extend(glob.glob(os.path.join(folder_path, "**", f"*{ext}"), recursive=True))

        if verbose:
            print(f"Found {len(image_paths)} images in {folder_path}")

        for i, path in enumerate(image_paths):
            faces = self._detect_and_embed(path)
            label = os.path.basename(os.path.dirname(path))
            for emb, box in faces:
                self.embeddings.append(emb)
                self.records.append({"path": path, "box": box.tolist(), "label": label})
            if verbose and (i + 1) % 10 == 0:
                print(f"  processed {i+1}/{len(image_paths)} images, "
                      f"{len(self.embeddings)} faces indexed so far")

        if verbose:
            print(f"Done. Indexed {len(self.embeddings)} faces from {len(image_paths)} images.")


    def search(self, query_image_path, top_k=5):
        """
        Returns top_k matches as (record, similarity_score), sorted best-first.
        record is the dict {"path", "box", "label"} of the matching indexed face.
        """
        if not self.embeddings:
            raise ValueError("Index is empty — call build_from_folder() first.")

        query_faces = self._detect_and_embed(query_image_path)
        if not query_faces:
            raise ValueError(f"No face detected in query image: {query_image_path}")

        # if multiple faces in the query image, just use the first one found
        query_emb, _ = query_faces[0]

        db = np.stack(self.embeddings)
        q = query_emb / np.linalg.norm(query_emb)
        db_norm = db / np.linalg.norm(db, axis=1, keepdims=True)
        sims = db_norm @ q

        order = np.argsort(-sims)[:top_k]
        return [(self.records[i], float(sims[i])) for i in order]

    # Sanity check helper
    def same_vs_different_check(self, label_a, label_b):
        
        idx_a = [i for i, r in enumerate(self.records) if r["label"] == label_a]
        idx_b = [i for i, r in enumerate(self.records) if r["label"] == label_b]
        if not idx_a or not idx_b:
            raise ValueError("Couldn't find both labels among indexed records.")

        db = np.stack(self.embeddings)
        db_norm = db / np.linalg.norm(db, axis=1, keepdims=True)

        same_sims = []
        for i in idx_a:
            for j in idx_a:
                if i < j:
                    same_sims.append(db_norm[i] @ db_norm[j])

        diff_sims = []
        for i in idx_a:
            for j in idx_b:
                diff_sims.append(db_norm[i] @ db_norm[j])

        print(f"Same-person ({label_a}) avg similarity:      {np.mean(same_sims):.3f}")
        print(f"Different-person ({label_a} vs {label_b}) avg: {np.mean(diff_sims):.3f}")
        print("^ same-person number should be clearly higher. If not, something's off.")


    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump({"embeddings": self.embeddings, "records": self.records}, f)
        print(f"Saved {len(self.embeddings)} face embeddings to {path}")

    @classmethod
    def load(cls, path, device=None):
        idx = cls(device=device)
        with open(path, "rb") as f:
            data = pickle.load(f)
        idx.embeddings = data["embeddings"]
        idx.records = data["records"]
        return idx


if __name__ == "__main__":
    import sys
    if len(sys.argv) != 3:
        print("Usage: python face_engine.py <photos_folder> <query_image>")
        sys.exit(1)

    folder, query = sys.argv[1], sys.argv[2]
    index = FaceIndex()
    index.build_from_folder(folder)
    index.save("face_index.pkl")

    results = index.search(query, top_k=5)
    print("\nTop matches:")
    for record, score in results:
        print(f"  {score:.3f}  {record['path']}")
