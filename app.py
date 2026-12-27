import streamlit as st

from pathlib import Path
from PIL import Image
import contextlib
import io
import json
import math
import re
import sys
import time
import base64

from pipeline.main_pipeline import MainPipeline
from config import get_output_dir

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Layered Representations",
    page_icon="🖼",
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
    return path if path.exists() else None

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

    image_files = [
        path for path in layers_dir.glob("*.png")
        if path.name.lower() not in excluded_names
    ]

    def sort_key(path):
        match = re.match(r"^(\d+)_", path.stem)
        return int(match.group(1)) if match else 999999

    image_files.sort(key=sort_key)
    return image_files

# --------------------------------------------------
# HELPER: STDOUT TEE FOR PIPELINE LOGS
# --------------------------------------------------

class _TeeStream(io.TextIOBase):
    def __init__(self, primary, buffer):
        self.primary = primary
        self.buffer = buffer

    def write(self, s):
        self.buffer.write(s)
        try:
            self.primary.write(s)
        except Exception:
            pass
        return len(s)

    def flush(self):
        try:
            self.primary.flush()
        except Exception:
            pass

# --------------------------------------------------
# HELPER: PARSE DEPTHS FROM LOG & CACHE
# --------------------------------------------------

def parse_depths_from_log(log_text):
    ranks = {}
    by_name = {}
    pattern = re.compile(r"Rank\s+(\d+):\s+(\S+)\s+\|\s+Depth:\s+([^\r\n]+)")

    for rank_str, name, val_str in pattern.findall(log_text or ""):
        rank = int(rank_str)
        clean_name = name.strip()
        raw_val = val_str.strip()
        depth_val = None

        try:
            parsed = float(raw_val)
            depth_val = parsed if math.isfinite(parsed) else None
        except ValueError:
            depth_val = None

        ranks[str(rank)] = {
            "name": clean_name,
            "depth": depth_val,
            "raw_depth": raw_val
        }
        by_name[clean_name.lower()] = depth_val

    return {"ranks": ranks, "by_name": by_name}

def save_depths_cache(output_dir, parsed_depths):
    cache_path = Path(output_dir) / "depths.json"
    try:
        cache_path.write_text(json.dumps(parsed_depths, indent=2), encoding="utf-8")
    except Exception:
        pass

def get_layer_metadata(output_dir, log_text=""):
    output_path = Path(output_dir)

    # 1. Optional manifest.json if present
    manifest_path = output_path / "manifest.json"
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            metadata = {}
            filename_keys = ["filename", "file_name", "file", "image", "path", "output_file"]
            name_keys = ["name", "layer_name", "class_name", "object_name"]
            depth_keys = ["depth", "mean_depth", "average_depth", "depth_m", "mean_depth_m", "average_depth_m"]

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
                                val = float(data[key])
                                depth = val if math.isfinite(val) else None
                                break
                            except (ValueError, TypeError):
                                pass
                    if filename:
                        metadata[filename] = {"name": name, "depth": depth}
                    for value in data.values():
                        search_records(value)
                elif isinstance(data, list):
                    for item in data:
                        search_records(item)

            search_records(manifest)
            if metadata:
                return {"source": "manifest", "data": metadata}
        except Exception:
            pass

    # 2. Cached depths.json from an earlier run
    cache_path = output_path / "depths.json"
    if cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if cached.get("ranks"):
                return {"source": "log", "data": cached}
        except Exception:
            pass

    # 3. Parse directly from captured pipeline stdout
    parsed = parse_depths_from_log(log_text)
    return {"source": "log", "data": parsed}

# --------------------------------------------------
# HELPER: LAYER NAME AND DEPTH
# --------------------------------------------------

def get_layer_info(layer_path, metadata):
    stem = layer_path.stem
    match = re.match(r"^(\d+)_(.+)$", stem)
    rank_str = match.group(1) if match else None
    raw_layer_name = match.group(2) if match else stem

    source = metadata.get("source")
    data = metadata.get("data", {})

    if source == "manifest":
        info = data.get(stem, {})
        name = info.get("name") or raw_layer_name.replace("_", " ").title()
        depth = info.get("depth")
        return name, depth, False

    ranks = data.get("ranks", {})
    by_name = data.get("by_name", {})

    rank_entry = ranks.get(rank_str) if rank_str else None
    layer_key = raw_layer_name.lower()

    name = (rank_entry or {}).get("name") or raw_layer_name.replace("_", " ").title()

    if rank_entry is not None:
        depth = rank_entry.get("depth")
        is_inf = str(rank_entry.get("raw_depth", "")).lower() in {"inf", "+inf", "infinity"}
        return name, depth, is_inf

    if layer_key in by_name:
        return name, by_name[layer_key], False

    return name, None, False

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
        name, depth, is_inf = get_layer_info(layer_path, metadata)

        if depth is not None:
            depth_text = f"{depth:.3f} m"
        elif is_inf:
            depth_text = "inf (unbounded)"
        else:
            depth_text = "Not available"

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
# SHARED MODAL HELPER (PARENT FIRST, LOCAL FALLBACK)
# --------------------------------------------------

MODAL_HELPER_SCRIPT = r"""
<script>
function showFallbackModal(imageSrc, titleText) {
    let modal = document.getElementById("localLayerModal");
    if (!modal) {
        modal = document.createElement("div");
        modal.id = "localLayerModal";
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

        const closeBtn = document.createElement("span");
        closeBtn.innerHTML = "&times;";
        closeBtn.style.cssText = "position:absolute;top:14px;right:24px;color:#fff;font-size:36px;line-height:1;cursor:pointer;";
        closeBtn.addEventListener("click", function(e) {
            e.stopPropagation();
            modal.style.display = "none";
        });

        const title = document.createElement("div");
        title.id = "localLayerModalTitle";
        title.style.cssText = "color:#fff;font-size:15px;font-weight:600;margin-bottom:10px;";

        const img = document.createElement("img");
        img.id = "localLayerModalImg";
        img.style.cssText = "max-width:92vw;max-height:80vh;object-fit:contain;cursor:default;";
        img.addEventListener("click", function(e) { e.stopPropagation(); });

        modal.appendChild(closeBtn);
        modal.appendChild(title);
        modal.appendChild(img);
        modal.addEventListener("click", function(e) {
            if (e.target === modal) modal.style.display = "none";
        });
        document.body.appendChild(modal);

        document.addEventListener("keydown", function(e) {
            if (e.key === "Escape") modal.style.display = "none";
        });
    }

    document.getElementById("localLayerModalTitle").textContent = titleText || "";
    document.getElementById("localLayerModalImg").src = imageSrc || "";
    modal.style.display = "flex";
}

function openLayerZoomModal(imageSrc, titleText) {
    try {
        const parentWin = window.parent;
        if (parentWin && typeof parentWin.__openLayerZoomModal === "function") {
            parentWin.__openLayerZoomModal(imageSrc, titleText);
            return;
        }
        if (parentWin) {
            parentWin.postMessage({
                type: "LAYER_MODAL_OPEN",
                image: imageSrc,
                title: titleText
            }, "*");
        }
    } catch (e) {}

    showFallbackModal(imageSrc, titleText);
}
</script>
"""

# --------------------------------------------------
# SLIDER VIEWER (SAME ROW AS ORIGINAL IMAGE)
# --------------------------------------------------
def display_layer_slider(layers, aspect_ratio):
    if not layers:
        st.warning("No generated layers are available.")
        return

    viewer_width = 520
    viewer_height = viewer_width / aspect_ratio
    iframe_height = int(viewer_height + 190)

    with st.container(key="layer_slider_spinner_wrap"):
        st.markdown(
            "<style>"
            "@keyframes layer-slider-spin{to{transform:rotate(360deg);}}"
            "@keyframes layer-slider-spinner-fallback{to{opacity:0;visibility:hidden;}}"
            ".st-key-layer_slider_spinner_wrap{position:relative;z-index:10;pointer-events:none;}"
            f".st-key-layer_slider_frame{{margin-top:-{iframe_height + 16}px;position:relative;z-index:1;}}"
            "</style>"
            f'<div id="layerSliderSpinner" style="width:100%;max-width:520px;height:{iframe_height}px;'
            "display:flex;flex-direction:column;gap:10px;justify-content:center;align-items:center;"
            "background:#14181f;color:#ffffff;border-radius:10px;box-sizing:border-box;"
            "padding-bottom:190px;pointer-events:none;font-family:Arial,sans-serif;"
            'animation:layer-slider-spinner-fallback 0.3s ease 12s forwards;">'
            '<div style="width:34px;height:34px;border:3px solid rgba(255,255,255,0.24);'
            "border-top-color:#3185F5;border-radius:50%;"
            'animation:layer-slider-spin 0.8s linear infinite;"></div>'
            '<div style="font-size:12px;opacity:0.9;">Loading layers...</div>'
            "</div>",
            unsafe_allow_html=True,
        )
    time.sleep(0.2)

    layers_json = json.dumps(layers).replace("</", "<\\/")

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
* { box-sizing: border-box; }
html, body {
    margin: 0; padding: 0; width: 100%;
    font-family: Arial, sans-serif;
    background: transparent !important;
    color: var(--text-color) !important;
}
.viewer { width: 100%; max-width: 520px; margin: 0; }
.image-container {
    width: 100%; aspect-ratio: __ASPECT_RATIO__;
    display: flex; justify-content: center; align-items: center;
    overflow: hidden; border-radius: 10px;
    border: 1px solid var(--border-color);
    background: var(--cell-bg) !important; cursor: zoom-in;
    position: relative;
}
.spinner-overlay {
    position: absolute;
    inset: 0;
    display: flex;
    flex-direction: column;
    gap: 10px;
    justify-content: center;
    align-items: center;
    background: #14181f;
    z-index: 10;
}
.spinner-overlay.is-hidden {
    display: none;
}
.spinner-ring {
    width: 34px;
    height: 34px;
    border: 3px solid var(--border-color);
    border-top-color: #3185F5;
    border-radius: 50%;
    animation: spin 0.8s linear infinite;
}
.spinner-text {
    font-size: 12px;
    opacity: 0.9;
}
@keyframes spin {
    to { transform: rotate(360deg); }
}
#layerImage { display: block; width: 100%; height: 100%; object-fit: contain; background: transparent !important; }
.layer-title { margin-top: 9px; font-size: 16px; font-weight: 650; color: var(--text-color) !important; }
.layer-depth { margin-top: 4px; font-size: 13px; color: var(--text-color) !important; opacity: 0.78; }
.slider-area { width: 100%; padding: 12px 4px 0; }
input[type=range] {
    appearance: none;
    -webkit-appearance: none;
    width: 100%;
    height: 20px;
    border-radius: 12px;
    background: #777;
    outline: none;
    cursor: pointer;
}
input[type=range]::-webkit-slider-thumb {
    appearance: none;
    -webkit-appearance: none;
    width: 32px;
    height: 32px;
    margin-top: -6px;
    border-radius: 50%;
    background: #3185F5;
    border: 3px solid white;
    cursor: grab;
}
input[type=range]::-moz-range-track {
    height: 20px;
    border-radius: 12px;
    background: #777;
}
input[type=range]::-moz-range-thumb {
    width: 32px;
    height: 32px;
    border-radius: 50%;
    background: #3185F5;
    border: 3px solid white;
    cursor: grab;
}
.slider-labels { display: flex; justify-content: space-between; font-size: 11px; opacity: 0.75; margin-top: 7px; }
.counter { font-size: 12px; opacity: 0.75; margin-top: 5px; }
</style>
</head>
__THEME_SYNC__
__MODAL_HELPER__
<body>
<div class="viewer">
    <div class="image-container" id="sliderImageBox">
        <div class="spinner-overlay" id="sliderSpinner">
            <div class="spinner-ring"></div>
            <div class="spinner-text">Loading layers...</div>
        </div>
        <img id="layerImage" src="" alt="Selected RGBA layer">
    </div>
    <div class="layer-title" id="layerName"></div>
    <div class="layer-depth" id="layerDepth"></div>
    <div class="slider-area">
        <input type="range" id="layerSlider" min="0" max="0" value="0" step="1" disabled>
        <div class="slider-labels"><span>First layer</span><span>Last layer</span></div>
        <div class="counter" id="layerCounter"></div>
    </div>
</div>
<script id="layersData" type="application/json">__LAYERS__</script>
<script>
let layers = [];
const slider = document.getElementById("layerSlider");
const image = document.getElementById("layerImage");
const spinner = document.getElementById("sliderSpinner");
let currentIndex = 0;
let fallbackTimer = null;
let parentSpinnerHidden = false;

function hideParentSpinner() {
    if (parentSpinnerHidden) return;
    let tries = 0;
    const timer = setInterval(() => {
        try {
            const el = window.parent.document.getElementById("layerSliderSpinner");
            if (el) {
                el.style.visibility = "hidden";
                parentSpinnerHidden = true;
                clearInterval(timer);
                return;
            }
        } catch (e) {
            clearInterval(timer);
            return;
        }
        tries += 1;
        if (tries > 50) clearInterval(timer);
    }, 100);
}

function setLoading(loading) {
    if (!spinner) return;
    spinner.classList.toggle("is-hidden", !loading);
}

function renderLayer(index) {
    currentIndex = index;
    const layer = layers[index];
    document.getElementById("layerName").textContent = layer.index + ". " + layer.name;
    document.getElementById("layerDepth").textContent = "Estimated depth: " + layer.depth;
    document.getElementById("layerCounter").textContent = "Layer " + (index + 1) + " of " + layers.length;
    slider.value = index;

    setLoading(true);
    clearTimeout(fallbackTimer);
    fallbackTimer = setTimeout(() => setLoading(false), 3000);

    image.onload = () => {
        clearTimeout(fallbackTimer);
        setLoading(false);
        hideParentSpinner();
    };
    image.onerror = () => {
        clearTimeout(fallbackTimer);
        setLoading(false);
        hideParentSpinner();
    };

    image.src = layer.image;
    if (typeof image.decode === "function") {
        image.decode().then(() => {
            clearTimeout(fallbackTimer);
            setLoading(false);
            hideParentSpinner();
        }).catch(() => {});
    }
}

document.getElementById("sliderImageBox").addEventListener("click", function() {
    if (!layers.length) return;
    const layer = layers[currentIndex];
    openLayerZoomModal(layer.image, layer.index + ". " + layer.name);
});

slider.addEventListener("input", function() {
    renderLayer(Number(this.value));
});

function initLayers() {
    layers = JSON.parse(document.getElementById("layersData").textContent);
    slider.max = Math.max(0, layers.length - 1);
    slider.disabled = false;
    renderLayer(0);
}

requestAnimationFrame(() => {
    requestAnimationFrame(() => {
        setTimeout(initLayers, 30);
    });
});
</script>
</body>
</html>
"""
    slider_html = (
        slider_html
        .replace("__THEME_SYNC__", THEME_SYNC_SCRIPT)
        .replace("__MODAL_HELPER__", MODAL_HELPER_SCRIPT)
        .replace("__LAYERS__", layers_json)
        .replace("__ASPECT_RATIO__", str(aspect_ratio))
    )

    with st.container(key="layer_slider_frame"):
        st.iframe(slider_html, height=iframe_height, width="stretch", tab_index=0)

def inject_parent_modal_listener():
    bridge_html = r"""
<script>
(function() {
    const parentDoc = window.parent.document;
    const parentWin = window.parent;

    function ensureModal() {
        let modal = parentDoc.getElementById("layerZoomModal");
        if (modal) return modal;

        modal = parentDoc.createElement("div");
        modal.id = "layerZoomModal";
        modal.style.cssText = [
            "display:none", "position:fixed", "inset:0", "z-index:999999",
            "background:rgba(0,0,0,0.94)", "flex-direction:column",
            "justify-content:center", "align-items:center", "padding:24px", "cursor:zoom-out"
        ].join(";");

        const closeBtn = parentDoc.createElement("span");
        closeBtn.innerHTML = "&times;";
        closeBtn.style.cssText = "position:absolute;top:16px;right:28px;color:#fff;font-size:38px;line-height:1;cursor:pointer;";
        closeBtn.addEventListener("click", function(e) { e.stopPropagation(); modal.style.display = "none"; });

        const title = parentDoc.createElement("div");
        title.id = "layerZoomModalTitle";
        title.style.cssText = "color:#fff;font-size:16px;font-weight:600;margin-bottom:12px;cursor:default;";
        title.addEventListener("click", function(e) { e.stopPropagation(); });

        const img = parentDoc.createElement("img");
        img.id = "layerZoomModalImg";
        img.style.cssText = "max-width:92vw;max-height:82vh;object-fit:contain;cursor:default;";
        img.addEventListener("click", function(e) { e.stopPropagation(); });

        modal.appendChild(closeBtn);
        modal.appendChild(title);
        modal.appendChild(img);

        modal.addEventListener("click", function(e) {
            if (e.target === modal) modal.style.display = "none";
        });

        parentDoc.body.appendChild(modal);
        parentDoc.addEventListener("keydown", function(e) {
            if (e.key === "Escape") modal.style.display = "none";
        });

        return modal;
    }

    parentWin.__openLayerZoomModal = function(imageSrc, titleText) {
        const modal = ensureModal();
        parentDoc.getElementById("layerZoomModalTitle").textContent = titleText || "";
        parentDoc.getElementById("layerZoomModalImg").src = imageSrc || "";
        modal.style.display = "flex";
    };

    if (!parentWin.__layerModalMessageBound) {
        parentWin.__layerModalMessageBound = true;
        parentWin.addEventListener("message", function(event) {
            const data = event.data;
            if (!data || data.type !== "LAYER_MODAL_OPEN") return;
            parentWin.__openLayerZoomModal(data.image, data.title);
        });
    }
})();
</script>
"""
    st.iframe(bridge_html, height=1, width="stretch", tab_index=0)

# --------------------------------------------------
# MAIN APPLICATION
# --------------------------------------------------

def display_layers_grid_table(layers, aspect_ratio):
    if not layers:
        st.warning("No generated layers are available.")
        return

    gallery_width = 1400
    gallery_columns = 5
    thumbnail_width = (gallery_width - (gallery_columns * 24)) / gallery_columns
    thumbnail_height = thumbnail_width / aspect_ratio
    gallery_rows = (len(layers) + gallery_columns - 1) // gallery_columns
    iframe_height = int(gallery_rows * (thumbnail_height + 95) + 40)

    with st.container(key="layers_grid_spinner_wrap"):
        st.markdown(
            "<style>"
            "@keyframes layers-grid-spin{to{transform:rotate(360deg);}}"
            "@keyframes layers-grid-spinner-fallback{to{opacity:0;visibility:hidden;}}"
            ".st-key-layers_grid_spinner_wrap{position:relative;z-index:10;pointer-events:none;}"
            f".st-key-layers_grid_frame{{margin-top:-{iframe_height + 16}px;position:relative;z-index:1;}}"
            "</style>"
            f'<div id="layersGridSpinner" style="width:100%;height:{iframe_height}px;'
            "display:flex;flex-direction:column;gap:10px;justify-content:flex-start;align-items:center;"
            "background:#14181f;color:#ffffff;border-radius:10px;box-sizing:border-box;"
            "padding-top:110px;pointer-events:none;font-family:Arial,sans-serif;"
            'animation:layers-grid-spinner-fallback 0.3s ease 12s forwards;">'
            '<div style="width:34px;height:34px;border:3px solid rgba(255,255,255,0.24);'
            "border-top-color:#3185F5;border-radius:50%;"
            'animation:layers-grid-spin 0.8s linear infinite;"></div>'
            '<div style="font-size:12px;opacity:0.9;">Loading layers...</div>'
            "</div>",
            unsafe_allow_html=True,
        )
    time.sleep(0.2)

    layers_json = json.dumps(layers).replace("</", "<\\/")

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
* { box-sizing: border-box; }
html, body {
    margin: 0; padding: 0; width: 100%;
    font-family: Arial, sans-serif;
    background: transparent !important;
    color: var(--text-color) !important;
}
.gallery-table-wrap {
    width: 100%; overflow-x: auto; border-radius: 10px;
    border: 1px solid var(--border-color); background: transparent !important;
    position: relative; min-height: 220px;
}
.grid-spinner-overlay {
    position: absolute;
    inset: 0;
    display: flex;
    flex-direction: column;
    gap: 10px;
    justify-content: flex-start;
    align-items: center;
    padding-top: 110px;
    background: #14181f;
    color: #ffffff;
    z-index: 10;
    border-radius: 10px;
}
.grid-spinner-overlay.is-hidden {
    display: none;
}
.grid-spinner-ring {
    width: 34px;
    height: 34px;
    border: 3px solid rgba(255, 255, 255, 0.24);
    border-top-color: #3185F5;
    border-radius: 50%;
    animation: grid-spin 0.8s linear infinite;
}
.grid-spinner-text {
    font-size: 12px;
    opacity: 0.9;
}
@keyframes grid-spin {
    to { transform: rotate(360deg); }
}
.gallery-grid-table { width: 100%; border-collapse: collapse; table-layout: fixed; }
.gallery-grid-table td {
    border: 1px solid var(--border-color); padding: 10px; vertical-align: top;
    background: var(--cell-bg); transition: background 0.15s ease; cursor: zoom-in;
}
.gallery-grid-table td:hover { background: var(--hover-bg); }
.gallery-grid-table td.empty-cell { background: transparent; cursor: default; }
.cell-frame {
    width: 100%; aspect-ratio: __ASPECT_RATIO__;
    display: flex; align-items: center; justify-content: center;
    overflow: hidden; border-radius: 6px; border: 1px solid var(--border-color);
}
.cell-frame img { display: block; width: 100%; height: 100%; object-fit: contain; }
.cell-meta { margin-top: 8px; padding-top: 6px; border-top: 1px solid var(--border-color); }
.card-name { font-size: 13px; font-weight: 650; overflow-wrap: anywhere; }
.card-depth { font-size: 11px; margin-top: 3px; opacity: 0.78; }
</style>
</head>
__THEME_SYNC__
__MODAL_HELPER__
<body>
<div class="gallery-table-wrap">
    <div class="grid-spinner-overlay" id="gridSpinner">
        <div class="grid-spinner-ring"></div>
        <div class="grid-spinner-text">Loading layers...</div>
    </div>
    <table class="gallery-grid-table" id="galleryTable"></table>
</div>
<script>
const layers = __LAYERS__;
let lastColumnCount = null;
let gridImagesLoaded = false;
let pendingImages = 0;
let parentGridSpinnerHidden = false;
let gridFallbackTimer = null;

function hideParentGridSpinner() {
    if (parentGridSpinnerHidden) return;
    let tries = 0;
    const timer = setInterval(() => {
        try {
            const el = window.parent.document.getElementById("layersGridSpinner");
            if (el) {
                el.style.visibility = "hidden";
                parentGridSpinnerHidden = true;
                clearInterval(timer);
                return;
            }
        } catch (e) {
            clearInterval(timer);
            return;
        }
        tries += 1;
        if (tries > 50) clearInterval(timer);
    }, 100);
}

function finishGridLoading() {
    if (gridImagesLoaded) return;
    gridImagesLoaded = true;
    clearTimeout(gridFallbackTimer);
    const spinner = document.getElementById("gridSpinner");
    if (spinner) spinner.classList.add("is-hidden");
    hideParentGridSpinner();
}

function onGridImageSettled() {
    pendingImages -= 1;
    if (pendingImages <= 0) finishGridLoading();
}

function getColumnCount() {
    const w = window.innerWidth;
    if (w <= 550) return 2;
    if (w <= 900) return 3;
    return 5;
}
function renderGalleryGridTable() {
    const table = document.getElementById("galleryTable");
    const cols = getColumnCount();
    if (cols === lastColumnCount && table.children.length > 0) return;
    lastColumnCount = cols;
    table.innerHTML = "";

    if (!gridImagesLoaded) {
        pendingImages = layers.length;
        if (pendingImages === 0) finishGridLoading();
    }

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
            td.addEventListener("click", function() {
                openLayerZoomModal(layer.image, layer.index + ". " + layer.name);
            });
            const frame = document.createElement("div");
            frame.className = "cell-frame";
            const img = document.createElement("img");
            img.alt = layer.name;
            if (!gridImagesLoaded) {
                img.onload = onGridImageSettled;
                img.onerror = onGridImageSettled;
            }
            img.src = layer.image;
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
gridFallbackTimer = setTimeout(finishGridLoading, 12000);
renderGalleryGridTable();
</script>
</body>
</html>
"""
    table_html = (
        table_html
        .replace("__THEME_SYNC__", THEME_SYNC_SCRIPT)
        .replace("__MODAL_HELPER__", MODAL_HELPER_SCRIPT)
        .replace("__LAYERS__", layers_json)
        .replace("__ASPECT_RATIO__", str(aspect_ratio))
    )

    with st.container(key="layers_grid_frame"):
        st.iframe(table_html, height=iframe_height, width="stretch", tab_index=0)

def main():
    inject_parent_modal_listener()

    if "uploader_key" not in st.session_state:
        st.session_state["uploader_key"] = 0
    if "input_source_mode" not in st.session_state:
        st.session_state["input_source_mode"] = "upload"

    st.markdown('<div class="main-title">🖼 Layered Representations from a Single Image</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">Transform a single RGB image into semantically grouped RGBA layers with depth ordering and reconstruction.</div>', unsafe_allow_html=True)

    st.markdown("### Choose an image")
    upload_col, example_col = st.columns([1.4, 4], gap="large")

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
                    st.image(Image.open(example_path).convert("RGB"), width="stretch")
                    if st.button(f"Use {example['name']}", key=f"example_{index}", use_container_width=True):
                        st.session_state["input_source_mode"] = "example"
                        st.session_state["selected_example"] = str(example_path)
                        st.session_state["uploader_key"] += 1
                        for key in ("processed_input", "processed_output", "processed_layers", "pipeline_log"):
                            st.session_state.pop(key, None)
                        st.rerun()
                else:
                    st.info(f"{example['name']} image not found")

    input_path = None
    if st.session_state.get("input_source_mode") == "upload" and uploaded_file is not None:
        safe_name = Path(uploaded_file.name).name
        input_path = UPLOAD_DIR / safe_name
        with open(input_path, "wb") as file:
            file.write(uploaded_file.getbuffer())
    elif st.session_state.get("input_source_mode") == "example" and "selected_example" in st.session_state:
        input_path = Path(st.session_state["selected_example"])

    if input_path is not None:
        st.divider()
        st.markdown("### Ready to process")
        st.caption(f"Selected image: {input_path.name}")

        if st.button("🚀 Start Processing Pipeline", type="primary", use_container_width=True):
            try:
                log_buffer = io.StringIO()
                tee = _TeeStream(sys.stdout, log_buffer)

                with st.spinner("Running object detection, segmentation, depth estimation and layer generation..."):
                    with contextlib.redirect_stdout(tee):
                        pipeline = MainPipeline(input_path)
                        pipeline.run()

                    log_text = log_buffer.getvalue()
                    output_dir = Path(get_output_dir(input_path.stem))
                    layer_files = get_generated_layers(output_dir)

                    parsed_depths = parse_depths_from_log(log_text)
                    save_depths_cache(output_dir, parsed_depths)

                    st.session_state["processed_input"] = str(input_path)
                    st.session_state["processed_output"] = str(output_dir)
                    st.session_state["processed_layers"] = [str(path) for path in layer_files]
                    st.session_state["pipeline_log"] = log_text

                st.success("Pipeline completed successfully!")
                st.session_state["scroll_to_results"] = True
                
            except Exception as error:
                st.error(f"Pipeline failed: {error}")
                st.exception(error)

    if (
        "processed_input" in st.session_state
        and "processed_output" in st.session_state
        and "processed_layers" in st.session_state
    ):
        input_path = Path(st.session_state["processed_input"])
        output_dir = Path(st.session_state["processed_output"])
        layer_files = [Path(path) for path in st.session_state["processed_layers"]]
        log_text = st.session_state.get("pipeline_log", "")

        if input_path.exists():
            st.divider()
            st.markdown('<div id="processing-results-anchor"></div>', unsafe_allow_html=True)
            

            if st.session_state.pop("scroll_to_results", False):
                scroll_script = r"""
                <script>
                (function() {
                    const parentDoc = window.parent.document;
                    const target = parentDoc.getElementById("processing-results-anchor");
                    if (target) {
                        target.scrollIntoView({ behavior: "smooth", block: "start" });
                    }
                })();
                </script>
                """
                st.iframe(scroll_script, height=1, width="stretch", tab_index=0)
            st.markdown("## Processing Results")

            metadata = get_layer_metadata(output_dir, log_text=log_text)
            layers = build_layers_payload(layer_files, metadata)
            aspect_ratio = get_image_aspect_ratio(input_path)

            orig_col, slider_col = st.columns([1, 1.35], gap="large")
            with orig_col:
                st.markdown("### Original Image")
                st.image(input_path, width="stretch")
            with slider_col:
                st.markdown("### Interactive Layer Slider")
                display_layer_slider(layers, aspect_ratio)

            st.markdown("### All Generated Layers")
            display_layers_grid_table(layers, aspect_ratio)

            zip_files = list(output_dir.glob("*.zip"))
            if zip_files:
                st.divider()
                zip_path = zip_files[0]
                with open(zip_path, "rb") as file:
                    st.download_button(
                        "⬇ Download all generated layers",
                        data=file.read(),
                        file_name=zip_path.name,
                        mime="application/zip",
                        use_container_width=True
                    )

if __name__ == "__main__":
    main()