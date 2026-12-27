import streamlit as st

from pathlib import Path
from PIL import Image
import json
import re
import base64

from pipeline.main_pipeline import MainPipeline
from config import get_output_dir


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Layered Representations",
    page_icon="🖼️",
    layout="wide"
)


# --------------------------------------------------
# PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
EXAMPLE_DIR = BASE_DIR / "examples"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
EXAMPLE_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# EXAMPLE IMAGES
# --------------------------------------------------

EXAMPLES = [
    {"name": "Street", "file": "street.jpg"},
    {"name": "Living Room", "file": "living_room.jpg"},
    {"name": "Park", "file": "park.jpg"},
    {"name": "City Road", "file": "city_road.jpg"}
]


# --------------------------------------------------
# CUSTOM STYLING
# --------------------------------------------------

st.markdown("""
<style>

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

.main-title {
    font-size: 2.1rem;
    font-weight: 700;
    margin-bottom: 5px;
}

.subtitle {
    color: #A0A0A0;
    font-size: 0.95rem;
    margin-bottom: 25px;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# HELPER: EXAMPLE IMAGE
# --------------------------------------------------

def get_example_path(filename):

    path = EXAMPLE_DIR / filename

    if path.exists():
        return path

    return None


# --------------------------------------------------
# HELPER: GENERATED LAYERS
# --------------------------------------------------

def get_generated_layers(output_dir):

    layers_dir = Path(output_dir) / "layers"

    if not layers_dir.exists():
        return []

    excluded_names = {
        "reconstructed.png",
        "background.png",
        "original.png"
    }

    image_files = []

    for path in layers_dir.glob("*.png"):

        if path.name.lower() not in excluded_names:
            image_files.append(path)

    def sort_key(path):

        match = re.match(r"^(\d+)_", path.stem)

        if match:
            return int(match.group(1))

        return 999999

    image_files.sort(key=sort_key)

    return image_files


# --------------------------------------------------
# HELPER: READ MANIFEST
# --------------------------------------------------

def get_layer_metadata(output_dir):

    manifest_path = Path(output_dir) / "manifest.json"

    if not manifest_path.exists():
        return {}

    try:

        with open(manifest_path, "r", encoding="utf-8") as file:
            manifest = json.load(file)

    except Exception:
        return {}

    metadata = {}

    filename_keys = [
        "filename",
        "file_name",
        "file",
        "image",
        "path",
        "output_file"
    ]

    name_keys = [
        "name",
        "layer_name",
        "class_name",
        "object_name"
    ]

    depth_keys = [
        "depth",
        "mean_depth",
        "average_depth",
        "depth_m",
        "mean_depth_m",
        "average_depth_m",
        "average_depth_meters"
    ]

    def search_records(data):

        if isinstance(data, dict):

            filename = None
            name = None
            depth = None

            for key in filename_keys:

                if key in data and isinstance(data[key], str):
                    filename = Path(data[key]).stem
                    break

            for key in name_keys:

                if key in data and isinstance(data[key], str):
                    name = data[key]
                    break

            for key in depth_keys:

                if key in data:

                    try:
                        depth = float(data[key])
                        break

                    except (ValueError, TypeError):
                        pass

            if filename:

                metadata[filename] = {
                    "name": name,
                    "depth": depth
                }

            for value in data.values():
                search_records(value)

        elif isinstance(data, list):

            for item in data:
                search_records(item)

    search_records(manifest)

    return metadata


# --------------------------------------------------
# HELPER: LAYER NAME AND DEPTH
# --------------------------------------------------

def get_layer_info(layer_path, metadata):

    stem = layer_path.stem

    info = metadata.get(stem, {})

    name = info.get("name")

    if not name:
        name = re.sub(r"^\d+_", "", stem)
        name = name.replace("_", " ").title()

    depth = info.get("depth")

    return name, depth


# --------------------------------------------------
# HELPER: CONVERT IMAGE TO BASE64
# --------------------------------------------------

def image_to_base64(image_path):

    with open(image_path, "rb") as file:
        encoded = base64.b64encode(file.read()).decode("utf-8")

    return "data:image/png;base64," + encoded


# --------------------------------------------------
# HELPER: ORIGINAL IMAGE ASPECT RATIO
# --------------------------------------------------

def get_image_aspect_ratio(image_path):

    with Image.open(image_path) as img:
        return img.width / img.height


# --------------------------------------------------
# HELPER: BUILD LAYER PAYLOADS
# --------------------------------------------------

def build_layers_payload(layer_files, metadata):

    layers = []

    for index, layer_path in enumerate(layer_files, start=1):

        name, depth = get_layer_info(layer_path, metadata)

        depth_text = (
            f"{depth:.3f} m"
            if depth is not None
            else "Not available"
        )

        layers.append({
            "index": index,
            "name": name,
            "depth": depth_text,
            "image": image_to_base64(layer_path)
        })

    return layers


# --------------------------------------------------
# SHARED THEME SYNC SCRIPT
# --------------------------------------------------

THEME_SYNC_SCRIPT = r"""
<script>
function syncStreamlitTheme() {
    try {
        const parentDoc = window.parent.document;
        const stApp = parentDoc.querySelector('.stApp') || parentDoc.body;
        const bgColor = window.parent.getComputedStyle(stApp).backgroundColor;

        const rgb = bgColor.match(/\d+/g);
        if (rgb && rgb.length >= 3) {
            const r = parseInt(rgb[0], 10);
            const g = parseInt(rgb[1], 10);
            const b = parseInt(rgb[2], 10);

            const brightness = (r * 299 + g * 587 + b * 114) / 1000;
            const isLight = brightness > 128;

            const root = document.documentElement;
            root.style.setProperty('--text-color', isLight ? 'black' : 'white');
            root.style.setProperty(
                '--border-color',
                isLight ? 'rgba(0, 0, 0, 0.22)' : 'rgba(255, 255, 255, 0.24)'
            );
            root.style.setProperty(
                '--cell-bg',
                isLight ? 'rgba(0, 0, 0, 0.025)' : 'rgba(255, 255, 255, 0.03)'
            );
            root.style.setProperty(
                '--hover-bg',
                isLight ? 'rgba(49, 133, 245, 0.12)' : 'rgba(49, 133, 245, 0.16)'
            );
        }
    } catch (e) {
        const isLight = window.matchMedia('(prefers-color-scheme: light)').matches;
        const root = document.documentElement;
        root.style.setProperty('--text-color', isLight ? 'black' : 'white');
        root.style.setProperty(
            '--border-color',
            isLight ? 'rgba(0, 0, 0, 0.22)' : 'rgba(255, 255, 255, 0.24)'
        );
    }
}

syncStreamlitTheme();

try {
    const observer = new MutationObserver(syncStreamlitTheme);
    observer.observe(window.parent.document.body, {
        attributes: true,
        attributeFilter: ['class', 'style']
    });
    const stApp = window.parent.document.querySelector('.stApp');
    if (stApp) {
        observer.observe(stApp, {
            attributes: true,
            attributeFilter: ['class', 'style']
        });
    }
} catch (e) {}

window.matchMedia('(prefers-color-scheme: light)').addEventListener('change', syncStreamlitTheme);
</script>
"""


# --------------------------------------------------
# SLIDER VIEWER (SAME ROW AS ORIGINAL IMAGE)
# --------------------------------------------------

def display_layer_slider(layers, aspect_ratio):

    if not layers:
        st.warning("No generated layers are available.")
        return

    layers_json = json.dumps(layers).replace("</", "<\\/")

    viewer_width = 520
    viewer_height = viewer_width / aspect_ratio
    iframe_height = int(viewer_height + 190)

    slider_html = r"""
<!DOCTYPE html>
<html>
<head>
<meta charset="UTF-8">
<style>
:root {
    --text-color: #ffffff;
    --border-color: rgba(255, 255, 255, 0.24);
    --cell-bg: rgba(255, 255, 255, 0.03);
}

* {
    box-sizing: border-box;
}

html, body {
    margin: 0;
    padding: 0;
    width: 100%;
    font-family: Arial, sans-serif;
    background: transparent !important;
    color: var(--text-color) !important;
}

.viewer {
    width: 100%;
    max-width: 520px;
    margin: 0;
}

.image-container {
    width: 100%;
    aspect-ratio: __ASPECT_RATIO__;
    display: flex;
    justify-content: center;
    align-items: center;
    overflow: hidden;
    border-radius: 10px;
    border: 1px solid var(--border-color);
    background: var(--cell-bg) !important;
    cursor: zoom-in;
}

#layerImage {
    display: block;
    width: 100%;
    height: 100%;
    object-fit: contain;
    background: transparent !important;
}

.layer-title {
    margin-top: 9px;
    font-size: 16px;
    font-weight: 650;
    color: var(--text-color) !important;
}

.layer-depth {
    margin-top: 4px;
    font-size: 13px;
    color: var(--text-color) !important;
    opacity: 0.78;
}

.slider-area {
    width: 100%;
    padding: 12px 4px 0;
}

input[type=range] {
    appearance: none;
    -webkit-appearance: none;
    width: 100%;
    height: 12px;
    border-radius: 10px;
    background: #777;
    outline: none;
    cursor: pointer;
}

input[type=range]::-webkit-slider-thumb {
    appearance: none;
    -webkit-appearance: none;
    width: 25px;
    height: 25px;
    border-radius: 50%;
    background: #3185F5;
    border: 3px solid white;
    cursor: grab;
}

input[type=range]::-moz-range-thumb {
    width: 21px;
    height: 21px;
    border-radius: 50%;
    background: #3185F5;
    border: 3px solid white;
    cursor: grab;
}

.slider-labels {
    display: flex;
    justify-content: space-between;
    font-size: 11px;
    color: var(--text-color) !important;
    opacity: 0.75;
    margin-top: 7px;
}

.counter {
    font-size: 12px;
    color: var(--text-color) !important;
    opacity: 0.75;
    margin-top: 5px;
}
</style>
</head>
__THEME_SYNC__
<body>
<div class="viewer">
    <div class="image-container" onclick="openParentModal()">
        <img id="layerImage" src="" alt="Selected RGBA layer">
    </div>
    <div class="layer-title" id="layerName"></div>
    <div class="layer-depth" id="layerDepth"></div>
    <div class="slider-area">
        <input type="range" id="layerSlider" min="0" max="0" value="0" step="1">
        <div class="slider-labels">
            <span>First layer</span>
            <span>Last layer</span>
        </div>
        <div class="counter" id="layerCounter"></div>
    </div>
</div>

<script>
const layers = __LAYERS__;
const slider = document.getElementById("layerSlider");
const image = document.getElementById("layerImage");
let currentIndex = 0;

function updateLayer(index) {
    currentIndex = index;
    const layer = layers[index];
    image.src = layer.image;
    document.getElementById("layerName").textContent = layer.index + ". " + layer.name;
    document.getElementById("layerDepth").textContent = "Estimated depth: " + layer.depth;
    document.getElementById("layerCounter").textContent = "Layer " + (index + 1) + " of " + layers.length;
    slider.value = index;
}

function openParentModal() {
    window.parent.postMessage({
        type: "LAYER_MODAL_OPEN",
        image: layers[currentIndex].image,
        title: layers[currentIndex].index + ". " + layers[currentIndex].name
    }, "*");
}

slider.max = layers.length - 1;
slider.addEventListener("input", function() {
    updateLayer(Number(this.value));
});

updateLayer(0);
</script>
</body>
</html>
"""

    slider_html = (
        slider_html
        .replace("__THEME_SYNC__", THEME_SYNC_SCRIPT)
        .replace("__LAYERS__", layers_json)
        .replace("__ASPECT_RATIO__", str(aspect_ratio))
    )

    st.iframe(
        slider_html,
        height=iframe_height,
        width="stretch",
        tab_index=0,
        alt="Interactive RGBA layer slider viewer"
    )


# --------------------------------------------------
# FULL-WIDTH BORDERED GRID TABLE
# --------------------------------------------------

def display_layers_grid_table(layers, aspect_ratio):

    if not layers:
        st.warning("No generated layers are available.")
        return

    layers_json = json.dumps(layers).replace("</", "<\\/")

    gallery_width = 1400
    gallery_columns = 5
    thumbnail_width = (gallery_width - (gallery_columns * 24)) / gallery_columns
    thumbnail_height = thumbnail_width / aspect_ratio
    gallery_rows = (len(layers) + gallery_columns - 1) // gallery_columns
    iframe_height = int(gallery_rows * (thumbnail_height + 95) + 40)

    table_html = r"""
<!DOCTYPE html>
<html>
<head>
<meta charset="UTF-8">
<style>
:root {
    --text-color: #ffffff;
    --border-color: rgba(255, 255, 255, 0.24);
    --cell-bg: rgba(255, 255, 255, 0.03);
    --hover-bg: rgba(49, 133, 245, 0.16);
}

* {
    box-sizing: border-box;
}

html, body {
    margin: 0;
    padding: 0;
    width: 100%;
    font-family: Arial, sans-serif;
    background: transparent !important;
    color: var(--text-color) !important;
}

.gallery-table-wrap {
    width: 100%;
    overflow-x: auto;
    border-radius: 10px;
    border: 1px solid var(--border-color);
    background: transparent !important;
}

.gallery-grid-table {
    width: 100%;
    border-collapse: collapse;
    table-layout: fixed;
    background: transparent !important;
}

.gallery-grid-table td {
    border: 1px solid var(--border-color);
    padding: 10px;
    vertical-align: top;
    background: var(--cell-bg);
    transition: background 0.15s ease;
}

.gallery-grid-table td:hover {
    background: var(--hover-bg);
}

.gallery-grid-table td.empty-cell {
    background: transparent;
}

.cell-frame {
    width: 100%;
    aspect-ratio: __ASPECT_RATIO__;
    display: flex;
    align-items: center;
    justify-content: center;
    overflow: hidden;
    border-radius: 6px;
    border: 1px solid var(--border-color);
    background: transparent;
    cursor: zoom-in;
}

.cell-frame img {
    display: block;
    width: 100%;
    height: 100%;
    object-fit: contain;
    background: transparent;
}

.cell-meta {
    margin-top: 8px;
    padding-top: 6px;
    border-top: 1px solid var(--border-color);
}

.card-name {
    font-size: 13px;
    font-weight: 650;
    overflow-wrap: anywhere;
    color: var(--text-color) !important;
}

.card-depth {
    font-size: 11px;
    margin-top: 3px;
    color: var(--text-color) !important;
    opacity: 0.78;
}
</style>
</head>
__THEME_SYNC__
<body>
<div class="gallery-table-wrap">
    <table class="gallery-grid-table" id="galleryTable"></table>
</div>

<script>
const layers = __LAYERS__;

function getColumnCount() {
    const w = window.innerWidth;
    if (w <= 550) return 2;
    if (w <= 900) return 3;
    return 5;
}

function renderGalleryGridTable() {
    const table = document.getElementById("galleryTable");
    table.innerHTML = "";

    const cols = getColumnCount();
    const totalRows = Math.ceil(layers.length / cols);

    for (let r = 0; r < totalRows; r++) {
        const tr = document.createElement("tr");

        for (let c = 0; c < cols; c++) {
            const index = r * cols + c;
            const td = document.createElement("td");

            if (index >= layers.length) {
                td.className = "empty-cell";
                tr.appendChild(td);
                continue;
            }

            const layer = layers[index];

            const frame = document.createElement("div");
            frame.className = "cell-frame";
            frame.onclick = function() {
                window.parent.postMessage({
                    type: "LAYER_MODAL_OPEN",
                    image: layer.image,
                    title: layer.index + ". " + layer.name
                }, "*");
            };

            const img = document.createElement("img");
            img.src = layer.image;
            img.alt = layer.name;
            frame.appendChild(img);

            const meta = document.createElement("div");
            meta.className = "cell-meta";

            const title = document.createElement("div");
            title.className = "card-name";
            title.textContent = layer.index + ". " + layer.name;

            const depth = document.createElement("div");
            depth.className = "card-depth";
            depth.textContent = "Depth: " + layer.depth;

            meta.appendChild(title);
            meta.appendChild(depth);

            td.appendChild(frame);
            td.appendChild(meta);
            tr.appendChild(td);
        }

        table.appendChild(tr);
    }
}

window.addEventListener("resize", renderGalleryGridTable);
renderGalleryGridTable();
</script>
</body>
</html>
"""

    table_html = (
        table_html
        .replace("__THEME_SYNC__", THEME_SYNC_SCRIPT)
        .replace("__LAYERS__", layers_json)
        .replace("__ASPECT_RATIO__", str(aspect_ratio))
    )

    st.iframe(
        table_html,
        height=iframe_height,
        width="stretch",
        tab_index=0,
        alt="Bordered grid table of all generated RGBA layers"
    )


# --------------------------------------------------
# PARENT MODAL LISTENER FOR IFRAME ZOOM
# --------------------------------------------------

def inject_parent_modal_listener():

    st.markdown("""
<script>
(function() {
    const parentDoc = window.parent.document;
    const parentWin = window.parent;

    if (parentWin.__layerModalListenerAttached) return;
    parentWin.__layerModalListenerAttached = true;

    parentWin.addEventListener("message", function(event) {
        const data = event.data;
        if (!data || data.type !== "LAYER_MODAL_OPEN") return;

        let modal = parentDoc.getElementById("layerZoomModal");
        if (!modal) {
            modal = parentDoc.createElement("div");
            modal.id = "layerZoomModal";
            modal.style.cssText = [
                "display:none",
                "position:fixed",
                "inset:0",
                "z-index:999999",
                "background:rgba(0,0,0,0.94)",
                "flex-direction:column",
                "justify-content:center",
                "align-items:center",
                "padding:24px",
                "cursor:zoom-out"
            ].join(";");

            const closeBtn = parentDoc.createElement("span");
            closeBtn.innerHTML = "&times;";
            closeBtn.style.cssText = [
                "position:absolute",
                "top:16px",
                "right:28px",
                "color:#fff",
                "font-size:38px",
                "line-height:1",
                "cursor:pointer"
            ].join(";");
            closeBtn.onclick = function() { modal.style.display = "none"; };

            const title = parentDoc.createElement("div");
            title.id = "layerZoomModalTitle";
            title.style.cssText = "color:#fff;font-size:16px;font-weight:600;margin-bottom:12px;";

            const img = parentDoc.createElement("img");
            img.id = "layerZoomModalImg";
            img.style.cssText = "max-width:92vw;max-height:82vh;object-fit:contain;cursor:default;";
            img.onclick = function(e) { e.stopPropagation(); };

            modal.appendChild(closeBtn);
            modal.appendChild(title);
            modal.appendChild(img);
            modal.onclick = function() { modal.style.display = "none"; };
            parentDoc.body.appendChild(modal);

            parentDoc.addEventListener("keydown", function(e) {
                if (e.key === "Escape") modal.style.display = "none";
            });
        }

        parentDoc.getElementById("layerZoomModalTitle").textContent = data.title || "";
        parentDoc.getElementById("layerZoomModalImg").src = data.image || "";
        modal.style.display = "flex";
    });
})();
</script>
""", unsafe_allow_html=True)


# --------------------------------------------------
# MAIN APPLICATION
# --------------------------------------------------

def main():

    inject_parent_modal_listener()

    if "uploader_key" not in st.session_state:
        st.session_state["uploader_key"] = 0

    if "input_source_mode" not in st.session_state:
        st.session_state["input_source_mode"] = "upload"

    # --------------------------------------------------
    # HEADER
    # --------------------------------------------------

    st.markdown(
        '<div class="main-title">🖼️ Layered Representations from a Single Image</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Transform a single RGB image into semantically grouped RGBA layers with depth ordering and reconstruction.</div>',
        unsafe_allow_html=True
    )

    # --------------------------------------------------
    # IMAGE SELECTION
    # --------------------------------------------------

    st.markdown("### Choose an image")

    upload_col, example_col = st.columns(
        [1.4, 4],
        gap="large"
    )

    with upload_col:

        st.markdown("#### Upload your image")

        uploaded_file = st.file_uploader(
            "Choose an image",
            type=["jpg", "jpeg", "png", "webp"],
            key=f"uploaded_image_{st.session_state['uploader_key']}",
            label_visibility="collapsed"
        )

        if uploaded_file is not None:
            st.session_state["input_source_mode"] = "upload"
            st.session_state.pop("selected_example", None)
            st.success("Image uploaded successfully")

    with example_col:

        st.markdown("#### Or select an example")

        example_columns = st.columns(4)

        for index, example in enumerate(EXAMPLES):

            example_path = get_example_path(example["file"])

            with example_columns[index]:

                if example_path is not None:

                    example_image = Image.open(
                        example_path
                    ).convert("RGB")

                    st.image(
                        example_image,
                        width="stretch"
                    )

                    if st.button(
                        f"Use {example['name']}",
                        key=f"example_{index}",
                        use_container_width=True
                    ):

                        st.session_state["input_source_mode"] = "example"
                        st.session_state["selected_example"] = str(
                            example_path
                        )
                        st.session_state["uploader_key"] += 1

                        st.session_state.pop("processed_input", None)
                        st.session_state.pop("processed_output", None)
                        st.session_state.pop("processed_layers", None)

                        st.rerun()

                else:

                    st.info(
                        f"{example['name']} image not found"
                    )

    # --------------------------------------------------
    # DETERMINE SELECTED INPUT
    # --------------------------------------------------

    input_path = None

    if (
        st.session_state.get("input_source_mode") == "upload"
        and uploaded_file is not None
    ):

        safe_name = Path(uploaded_file.name).name

        input_path = UPLOAD_DIR / safe_name

        with open(input_path, "wb") as file:
            file.write(uploaded_file.getbuffer())

    elif (
        st.session_state.get("input_source_mode") == "example"
        and "selected_example" in st.session_state
    ):

        input_path = Path(
            st.session_state["selected_example"]
        )

    # --------------------------------------------------
    # PROCESSING BUTTON
    # --------------------------------------------------

    if input_path is not None:

        st.divider()

        st.markdown("### Ready to process")

        st.caption(
            f"Selected image: {input_path.name}"
        )

        if st.button(
            "🚀 Start Processing Pipeline",
            type="primary",
            use_container_width=True
        ):

            try:

                with st.spinner(
                    "Running object detection, segmentation, depth estimation and layer generation..."
                ):

                    pipeline = MainPipeline(input_path)

                    pipeline.run()

                    output_dir = Path(
                        get_output_dir(input_path.stem)
                    )

                    layer_files = get_generated_layers(
                        output_dir
                    )

                    st.session_state["processed_input"] = str(
                        input_path
                    )

                    st.session_state["processed_output"] = str(
                        output_dir
                    )

                    st.session_state["processed_layers"] = [
                        str(path) for path in layer_files
                    ]

                st.success(
                    "Pipeline completed successfully!"
                )

            except Exception as error:

                st.error(
                    f"Pipeline failed: {error}"
                )

                st.exception(error)

    # --------------------------------------------------
    # DISPLAY PROCESSING RESULTS
    # --------------------------------------------------

    if (
        "processed_input" in st.session_state
        and "processed_output" in st.session_state
        and "processed_layers" in st.session_state
    ):

        input_path = Path(
            st.session_state["processed_input"]
        )

        output_dir = Path(
            st.session_state["processed_output"]
        )

        layer_files = [
            Path(path)
            for path in st.session_state["processed_layers"]
        ]

        if input_path.exists():

            st.divider()

            st.markdown("## Processing Results")

            metadata = get_layer_metadata(output_dir)
            layers = build_layers_payload(layer_files, metadata)
            aspect_ratio = get_image_aspect_ratio(input_path)

            # ROW 1: ORIGINAL IMAGE + INTERACTIVE LAYER SLIDER

            orig_col, slider_col = st.columns([1, 1.35], gap="large")

            with orig_col:
                st.markdown("### Original Image")
                st.image(input_path, width="stretch")

            with slider_col:
                st.markdown("### Interactive Layer Slider")
                display_layer_slider(layers, aspect_ratio)

            # ROW 2: FULL-WIDTH BORDERED GRID TABLE

            st.markdown("### All Generated Layers")
            display_layers_grid_table(layers, aspect_ratio)

            # --------------------------------------------------
            # DOWNLOAD OUTPUT
            # --------------------------------------------------

            zip_files = list(
                output_dir.glob("*.zip")
            )

            if zip_files:

                st.divider()

                zip_path = zip_files[0]

                with open(zip_path, "rb") as file:

                    st.download_button(
                        "⬇️ Download all generated layers",
                        data=file.read(),
                        file_name=zip_path.name,
                        mime="application/zip",
                        use_container_width=True
                    )


# --------------------------------------------------
# RUN APPLICATION
# --------------------------------------------------

if __name__ == "__main__":
    main()