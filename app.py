import streamlit as st
import time
from pathlib import Path
import json
import zipfile
import io

# Import components from the pipeline
from pipeline.main_pipeline import MainPipeline
from utils.image_utils import load_image, save_image
from utils.file_utils import zip_directory

st.set_page_config(
    page_title="Layered Representations from a Single Image",
    layout="wide"
)

def main():
    st.title("🖼️ Layered Representations from a Single Image")
    st.markdown("""
    Upload an RGB image to process it through a multi-stage pipeline:
    1. Object Detection & Segmentation (yolo26x-seg)
    2. Depth Estimation (MiDaS Small)
    3. Background Extraction
    4. Depth Ordering
    5. RGBA Layer Generation
    6. Reconstruction & Evaluation
    """)

    uploaded_file = st.file_uploader("Upload an RGB Image (JPG, PNG, WEBP)", type=["jpg", "jpeg", "png", "webp"])

    if uploaded_file is not None:
        input_path = Path(f"uploads/{uploaded_file.name}")
        input_path.parent.mkdir(exist_ok=True)
        
        try:
            # Save the uploaded file temporarily
            with open(input_path, "wb") as f:
                f.write(uploaded_file.getbuffer())

            st.subheader("1. Original Image")
            original_img = load_image(input_path)
            st.image(original_img, caption=f"Original Image ({original_img.size[0]}x{original_img.size[1]})", use_column_width=True)

            if st.button("🚀 Start Processing Pipeline"):
                with st.spinner("🚀 Running complex layered representation pipeline... This may take several minutes."):
                    pipeline = MainPipeline(input_path)
                    pipeline.run()

        except Exception as e:
            st.error(f"An error occurred during processing: {e}")

if __name__ == "__main__":
    main()
