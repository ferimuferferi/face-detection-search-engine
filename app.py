import gradio as gr
from face_engine import FaceIndex

INDEX_PATH = "face_index.pkl"
engine = None


def build_index(folder_path):
    global engine
    if not folder_path:
        return "Please enter a folder path."
    engine = FaceIndex()
    try:
        engine.build_from_folder(folder_path, verbose=False)
    except Exception as e:
        return f"Error: {e}"
    engine.save(INDEX_PATH)
    return f"Indexed {len(engine.embeddings)} faces from folder: {folder_path}"


def search(query_image):
    global engine
    if engine is None:
        try:
            engine = FaceIndex.load(INDEX_PATH)
        except FileNotFoundError:
            return [], "No index found yet — build one in the 'Build Index' tab first."

    if query_image is None:
        return [], "Upload a photo with a face in it."

    try:
        results = engine.search(query_image, top_k=5)
    except ValueError as e:
        return [], str(e)

    gallery_items = [(r["path"], f"{score:.3f} similarity — {r['label']}") for r, score in results]
    summary = "\n".join(f"{score:.3f}  {r['path']}" for r, score in results)
    return gallery_items, summary


with gr.Blocks(title="Search by Face") as demo:
    gr.Markdown("# Search by Face\nBuild a face index from a photo folder, then search it with a query photo.")

    with gr.Tab("1. Build Index"):
        folder_input = gr.Textbox(label="Path to photo folder", placeholder="/home/user/photos")
        build_btn = gr.Button("Build Index")
        build_output = gr.Textbox(label="Status")
        build_btn.click(build_index, inputs=folder_input, outputs=build_output)

    with gr.Tab("2. Search"):
        query_input = gr.Image(label="Query face photo", type="filepath")
        search_btn = gr.Button("Search")
        results_gallery = gr.Gallery(label="Top matches", columns=5)
        results_summary = gr.Textbox(label="Scores")
        search_btn.click(search, inputs=query_input, outputs=[results_gallery, results_summary])

if __name__ == "__main__":
    demo.launch()