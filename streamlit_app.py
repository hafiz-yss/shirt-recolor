import streamlit as st
from streamlit_image_coordinates import streamlit_image_coordinates
import PIL.Image
import PIL.ImageDraw
import PIL.ImageOps
import numpy as np
import cv2
import io
import os

# Import custom modules
from src.segmentation import get_person_mask, refine_mask_to_shirt
from src.color_transformer import change_shirt_color

st.set_page_config(page_title="Clothing Color Changer", layout="wide")

st.title("👕 Interactive Clothing Color Changer")
st.markdown("""
**Region Growing Mode:** Click on the shirt to expand the mask!
- **Red dots** = Growth Seeds (Shirt)
- **Blue dots** = Growth Barriers (Skin/Other)
- **Similarity Threshold:** Higher = bigger regions (handles wrinkles/shadows).
""")

# --- Memory Optimization: Cache the Segmentation Model ---
@st.cache_resource
def load_segmentation_model():
    from src.segmentation import _model_handler
    return _model_handler.load_model()

load_segmentation_model()

# --- Session State Initialization ---
if "fg_seeds" not in st.session_state:
    st.session_state.fg_seeds = []
if "bg_seeds" not in st.session_state:
    st.session_state.bg_seeds = []
if "person_mask" not in st.session_state:
    st.session_state.person_mask = None
if "original_image" not in st.session_state:
    st.session_state.original_image = None
if "last_processed_image" not in st.session_state:
    st.session_state.last_processed_image = None

# --- Sidebar Controls ---
with st.sidebar:
    st.header("Controls")
    
    uploaded_file = st.file_uploader("Upload an Image", type=["jpg", "jpeg", "png"])
    
    if uploaded_file:
        image = PIL.Image.open(uploaded_file)
        image = PIL.ImageOps.exif_transpose(image).convert("RGB")
        
        if st.session_state.original_image is None or \
           st.session_state.original_image.size != image.size or \
           not np.array_equal(np.array(st.session_state.original_image), np.array(image)):
            st.session_state.original_image = image
            st.session_state.fg_seeds = []
            st.session_state.bg_seeds = []
            st.session_state.person_mask = None
            st.session_state.last_processed_image = None
            
    mode = st.radio("Selection Mode", ["Shirt Seed", "Background Barrier"])
    
    # NEW: Similarity Threshold for Region Growing
    threshold = st.slider("Similarity Threshold", min_value=1, max_value=100, value=20, 
                         help="Higher values allow the region to grow into darker shadows and highlights.")
    
    target_color = st.color_picker("Pick Target Color", "#FF0000")
    
    color_method = st.selectbox(
        "Color Transformation Method",
        ["CIELAB (Direct)", "HSV (Natural Hue Shift)"],
        index=0,
        help="CIELAB is better for white/black/gray shirts. HSV is better for vibrant colored shirts."
    )
    
    method_key = "lab" if "CIELAB" in color_method else "hsv"
    
    if st.button("Clear All Seeds"):
        st.session_state.fg_seeds = []
        st.session_state.bg_seeds = []
        st.rerun()

    st.divider()
    process_btn = st.button("Generate Result", type="primary")

# --- Main App Logic ---
if st.session_state.original_image:
    original_w, original_h = st.session_state.original_image.size
    max_ui_size = 800
    scale = min(max_ui_size / original_w, max_ui_size / original_h, 1.0)
    
    ui_size = (int(original_w * scale), int(original_h * scale))
    ui_image = st.session_state.original_image.resize(ui_size, PIL.Image.LANCZOS)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Interactive Selection")
        display_img = ui_image.copy()
        draw = PIL.ImageDraw.Draw(display_img)
        
        for (x, y) in st.session_state.fg_seeds:
            sx, sy = int(x * scale), int(y * scale)
            draw.ellipse([sx-4, sy-4, sx+4, sy+4], fill="red", outline="white", width=1)
        for (x, y) in st.session_state.bg_seeds:
            sx, sy = int(x * scale), int(y * scale)
            draw.ellipse([sx-4, sy-4, sx+4, sy+4], fill="blue", outline="white", width=1)
            
        value = streamlit_image_coordinates(display_img, key="img_coords")
        
        if value:
            real_x = int(value["x"] / scale)
            real_y = int(value["y"] / scale)
            new_seed = (real_x, real_y)
            
            if mode == "Shirt Seed":
                if new_seed not in st.session_state.fg_seeds:
                    st.session_state.fg_seeds.append(new_seed)
                    st.rerun()
            else:
                if new_seed not in st.session_state.bg_seeds:
                    st.session_state.bg_seeds.append(new_seed)
                    st.rerun()

    with col2:
        st.subheader("Results")
        
        if process_btn:
            with st.spinner("Processing..."):
                if st.session_state.person_mask is None:
                    person_mask, _ = get_person_mask(st.session_state.original_image)
                    st.session_state.person_mask = person_mask
                
                # REGION GROWING: Run refinement with the slider value
                shirt_mask = refine_mask_to_shirt(
                    st.session_state.original_image,
                    st.session_state.person_mask,
                    fg_seeds=st.session_state.fg_seeds,
                    bg_seeds=st.session_state.bg_seeds,
                    threshold=threshold
                )
                
                final_image = change_shirt_color(
                    st.session_state.original_image,
                    shirt_mask,
                    target_color,
                    method=method_key
                )
                
                st.session_state.last_processed_image = final_image
                st.session_state.last_shirt_mask = shirt_mask

        if st.session_state.last_processed_image:
            st.image(st.session_state.last_processed_image, caption="Color Changed Image")
            
            if st.checkbox("Show Shirt Mask"):
                st.image(st.session_state.last_shirt_mask * 255, caption="Refined Mask")
            
            buf = io.BytesIO()
            st.session_state.last_processed_image.save(buf, format="PNG")
            st.download_button(
                label="Download Result",
                data=buf.getvalue(),
                file_name="shirt_color_changed.png",
                mime="image/png"
            )
else:
    st.info("Please upload an image in the sidebar to get started.")
