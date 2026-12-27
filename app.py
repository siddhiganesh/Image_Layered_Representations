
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
# SINGLE LAYER VIEWER AND FULL-WIDTH GALLERY
# --------------------------------------------------

def display_layer_interface(layer_files, metadata, original_path):

    if not layer_files:
        st.warning("No generated layers are available.")
        return

    aspect_ratio = get_image_aspect_ratio(original_path)

    layers = []

    for layer_path in layer_files:

        name, depth = get_layer_info(layer_path, metadata)

        depth_text = (
            f"{depth:.3f} m"
            if depth is not None
            else "Not available"
        )

        layers.append({
            "name": name,
            "depth": depth_text,
            "image": image_to_base64(layer_path)
        })

    layers_json = json.dumps(layers).replace("</", "<\\/")

    # --------------------------------------------------
    # IFRAME HEIGHT CALCULATION
    # --------------------------------------------------

    viewer_width = 520
    gallery_width = 1400
    gallery_columns = 5

    viewer_height = viewer_width / aspect_ratio

    thumbnail_width = (
        gallery_width - (12 * (gallery_columns - 1))
    ) / gallery_columns

    thumbnail_height = thumbnail_width / aspect_ratio

    gallery_rows = (
        len(layers) + gallery_columns - 1
    ) // gallery_columns

    iframe_height = int(
        viewer_height
        + 120
        + gallery_rows * (thumbnail_height + 65)
        + 140
    )

    # --------------------------------------------------
    # HTML VIEWER
    # --------------------------------------------------

    viewer_html = r"""
<!DOCTYPE html>
<html>

<head>

<meta charset="UTF-8">

<style>

:root {
    --text-color: #ffffff;
}

@media (prefers-color-scheme: light) {
    :root {
        --text-color: black;
    }
}

* {
    box-sizing: border-box;
}

/* -----------------------------------------------
   TRANSPARENT PAGE AND TEXT
------------------------------------------------ */

html,
body {
    margin: 0;
    padding: 0;
    width: 100%;
    font-family: Arial, sans-serif;
    background: transparent !important;
    background-color: transparent !important;
    color: var(--text-color) !important;
}

body,
body *,
.main-container,
.main-container * {
    color: var(--text-color) !important;
}

/* -----------------------------------------------
   MAIN CONTAINER
------------------------------------------------ */

.main-container {
    width: 100%;
    max-width: none;
    margin: 0;
    padding: 0;
    background: transparent !important;
    background-color: transparent !important;
}

/* -----------------------------------------------
   MAIN IMAGE VIEWER
------------------------------------------------ */

.viewer {
    width: 100%;
    max-width: 520px;
    margin: auto;
    background: transparent !important;
}

.image-container {
    width: 100%;
    aspect-ratio: __ASPECT_RATIO__;
    display: flex;
    justify-content: center;
    align-items: center;
    overflow: hidden;
    border-radius: 10px;
    background: transparent !important;
    background-color: transparent !important;
    cursor: zoom-in;
}

#layerImage {
    display: block;
    width: 100%;
    height: 100%;
    object-fit: contain;
    background: transparent !important;
    cursor: zoom-in;
}

/* -----------------------------------------------
   LAYER TITLE
------------------------------------------------ */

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
    opacity: 0.7;
}

/* -----------------------------------------------
   SLIDER
------------------------------------------------ */

.slider-area {
    width: 100%;
    padding: 12px 4px 0;
    background: transparent !important;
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
    opacity: 0.7;
    margin-top: 7px;
}

.counter {
    font-size: 12px;
    color: var(--text-color) !important;
    opacity: 0.7;
    margin-top: 5px;
}

/* -----------------------------------------------
   FULL-WIDTH GALLERY
------------------------------------------------ */

.gallery-heading {
    font-size: 17px;
    font-weight: 650;
    margin-top: 35px;
    margin-bottom: 14px;
    color: var(--text-color) !important;
    background: transparent !important;
}

.gallery {
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 16px;
    width: 100%;
    max-width: none;
    margin: 0;
    padding: 0;
    background: transparent !important;
}

.card {
    min-width: 0;
    background: transparent !important;
}

.card img {
    display: block;
    width: 100%;
    aspect-ratio: __ASPECT_RATIO__;
    object-fit: contain;
    border-radius: 7px;
    background: transparent !important;
    cursor: zoom-in;
}

.card-name {
    font-size: 13px;
    font-weight: 650;
    margin-top: 7px;
    overflow-wrap: anywhere;
    color: var(--text-color) !important;
    background: transparent !important;
}

.card-depth {
    font-size: 11px;
    margin-top: 4px;
    color: var(--text-color) !important;
    opacity: 0.7;
    background: transparent !important;
}

/* -----------------------------------------------
   ENLARGED IMAGE MODAL
------------------------------------------------ */

.modal {
    display: none;
    position: fixed;
    z-index: 99999;
    inset: 0;
    width: 100%;
    height: 100%;
    background: rgba(0,0,0,0.95);
    justify-content: center;
    align-items: center;
    cursor: zoom-out;
}

.modal img {
    max-width: 95%;
    max-height: 90%;
    object-fit: contain;
    cursor: default;
}

.close-modal {
    position: absolute;
    top: 15px;
    right: 25px;
    color: white !important;
    font-size: 35px;
    cursor: pointer;
}

/* -----------------------------------------------
   RESPONSIVE GALLERY
------------------------------------------------ */

@media (max-width: 900px) {

    .gallery {
        grid-template-columns: repeat(3, minmax(0, 1fr));
    }

}

@media (max-width: 550px) {

    .gallery {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }

}

</style>

</head>
<script>
function syncStreamlitTheme() {
    try {
        // Access the parent Streamlit app's computed background color
        const parentDoc = window.parent.document;
        const stApp = parentDoc.querySelector('.stApp') || parentDoc.body;
        const bgColor = window.parent.getComputedStyle(stApp).backgroundColor;

        // Parse RGB values (e.g., "rgb(14, 17, 23)")
        const rgb = bgColor.match(/\d+/g);
        if (rgb && rgb.length >= 3) {
            const r = parseInt(rgb[0], 10);
            const g = parseInt(rgb[1], 10);
            const b = parseInt(rgb[2], 10);

            // Calculate perceived brightness (luminance)
            const brightness = (r * 299 + g * 587 + b * 114) / 1000;

            // If background is light (> 128), use black text; otherwise white
            const textColor = brightness > 128 ? 'black' : 'white';
            document.documentElement.style.setProperty('--text-color', textColor);
        }
    } catch (e) {
        // Fallback to OS preference if cross-origin blocks parent access
        const isLight = window.matchMedia('(prefers-color-scheme: light)').matches;
        document.documentElement.style.setProperty('--text-color', isLight ? 'black' : 'white');
    }
}

// Run immediately on load
syncStreamlitTheme();

// Re-run whenever the user toggles the theme inside Streamlit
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

// Also listen for OS-level theme changes as a backup
window.matchMedia('(prefers-color-scheme: light)').addEventListener('change', syncStreamlitTheme);
</script>


<body>

<div class="main-container">

    <!-- MAIN VIEWER -->

    <div class="viewer">

        <div class="image-container" onclick="openModal(currentIndex)">

            <img
                id="layerImage"
                src=""
                alt="Selected RGBA layer"
            >

        </div>

        <div class="layer-title" id="layerName"></div>

        <div class="layer-depth" id="layerDepth"></div>

        <div class="slider-area">

            <input
                type="range"
                id="layerSlider"
                min="0"
                max="0"
                value="0"
                step="1"
            >

            <div class="slider-labels">
                <span>First layer</span>
                <span>Last layer</span>
            </div>

            <div class="counter" id="layerCounter"></div>

        </div>

    </div>

    <!-- ALL LAYER THUMBNAILS -->

    <div class="gallery-heading">
        All Generated Layers
    </div>

    <div class="gallery" id="gallery"></div>

</div>

<!-- ENLARGED IMAGE -->

<div class="modal" id="imageModal" onclick="closeModal()">

    <span class="close-modal" onclick="closeModal()">&times;</span>

    <img
        id="modalImage"
        src=""
        alt="Enlarged RGBA layer"
        onclick="event.stopPropagation()"
    >

</div>

<script>

const layers = __LAYERS__;

const slider = document.getElementById("layerSlider");
const image = document.getElementById("layerImage");

let currentIndex = 0;


// UPDATE MAIN VIEWER

function updateLayer(index) {

    currentIndex = index;

    const layer = layers[index];

    image.src = layer.image;

    document.getElementById("layerName").textContent =
        layer.name;

    document.getElementById("layerDepth").textContent =
        "Estimated depth: " + layer.depth;

    document.getElementById("layerCounter").textContent =
        "Layer " + (index + 1) + " of " + layers.length;

    slider.value = index;

}


// SLIDER

slider.max = layers.length - 1;

slider.addEventListener("input", function() {

    updateLayer(Number(this.value));

});


// BUILD THUMBNAIL GALLERY

const gallery = document.getElementById("gallery");

layers.forEach(function(layer, index) {

    const card = document.createElement("div");

    card.className = "card";

    const img = document.createElement("img");

    img.src = layer.image;
    img.alt = layer.name;

    img.onclick = function() {

        openModal(index);

    };

    const title = document.createElement("div");

    title.className = "card-name";
    title.textContent = layer.name;

    const depth = document.createElement("div");

    depth.className = "card-depth";
    depth.textContent = "Depth: " + layer.depth;

    card.appendChild(img);
    card.appendChild(title);
    card.appendChild(depth);

    gallery.appendChild(card);

});


// OPEN ENLARGED IMAGE

function openModal(index) {

    document.getElementById("modalImage").src =
        layers[index].image;

    document.getElementById("imageModal").style.display =
        "flex";

}


// CLOSE ENLARGED IMAGE

function closeModal() {

    document.getElementById("imageModal").style.display =
        "none";

}


// CLOSE WITH ESCAPE

document.addEventListener("keydown", function(event) {

    if (event.key === "Escape") {

        closeModal();

    }

});


// INITIALLY DISPLAY FIRST LAYER

updateLayer(0);

</script>

</body>
</html>
"""

    # --------------------------------------------------
    # INSERT DYNAMIC DATA
    # --------------------------------------------------

    viewer_html = viewer_html.replace(
        "__LAYERS__",
        layers_json
    )

    viewer_html = viewer_html.replace(
        "__ASPECT_RATIO__",
        str(aspect_ratio)
    )

    # --------------------------------------------------
    # DISPLAY SINGLE IFRAME
    # --------------------------------------------------

    st.iframe(
        viewer_html,
        height=iframe_height,
        width="stretch",
        tab_index=0,
        alt="Interactive RGBA layer viewer and full-width gallery"
    )


# --------------------------------------------------
# MAIN APPLICATION
# --------------------------------------------------

def main():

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
            label_visibility="collapsed"
        )

        if uploaded_file is not None:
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

                        st.session_state["selected_example"] = str(
                            example_path
                        )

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

    if uploaded_file is not None:

        safe_name = Path(uploaded_file.name).name

        input_path = UPLOAD_DIR / safe_name

        with open(input_path, "wb") as file:
            file.write(uploaded_file.getbuffer())

        st.session_state.pop("selected_example", None)

    elif "selected_example" in st.session_state:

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

            # ORIGINAL IMAGE

            st.markdown("### Original Image")

            st.image(
                input_path,
                width=350
            )

            # FULL-WIDTH GENERATED LAYERS

            st.markdown("### Generated RGBA Layers")

            metadata = get_layer_metadata(output_dir)

            display_layer_interface(
                layer_files,
                metadata,
                input_path
            )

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
