import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import torch

from PIL import Image, ImageOps
from transformers import pipeline

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="2D to 3D Image Reconstruction",
    layout="wide"
)

st.title("2D to 3D Image Reconstruction")

st.write(
    "Upload an image to generate a depth map "
    "and an interactive 3D point cloud."
)

# ==========================================
# LOAD DEPTH ESTIMATION MODEL
# ==========================================

@st.cache_resource
def load_model():

    model = pipeline(
        task="depth-estimation",
        model="depth-anything/Depth-Anything-V2-Small-hf",
        device=-1
    )

    return model


@st.cache_data
def estimate_depth(image):

    model = load_model()

    result = model(image)

    depth = result["predicted_depth"]

    depth = depth.detach().cpu().numpy().squeeze()

    return depth


# ==========================================
# IMAGE UPLOAD
# ==========================================

uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is None:

    st.info("Upload an image to begin.")

    st.stop()


image = Image.open(uploaded_file)

image = ImageOps.exif_transpose(image)

image = image.convert("RGB")

image.thumbnail((640, 640))

# ==========================================
# DEPTH ESTIMATION
# ==========================================

try:

    with st.spinner("Generating depth map..."):

        depth = estimate_depth(image)

except Exception as error:

    st.error(f"Depth estimation failed: {error}")

    st.stop()


# ==========================================
# NORMALISE DEPTH
# ==========================================

depth_min = np.min(depth)
depth_max = np.max(depth)

depth_normalised = (
    (depth - depth_min)
    / (depth_max - depth_min + 1e-8)
)

depth_image = Image.fromarray(
    (depth_normalised * 255).astype(np.uint8)
)

# ==========================================
# DISPLAY ORIGINAL IMAGE AND DEPTH MAP
# ==========================================

col1, col2 = st.columns(2)

with col1:

    st.subheader("Original 2D Image")

    st.image(
        image,
        use_container_width=True
    )

with col2:

    st.subheader("Estimated Depth Map")

    st.image(
        depth_image,
        use_container_width=True
    )

# ==========================================
# 3D CONFIGURATION
# ==========================================

st.sidebar.header("3D Configuration")

resolution = st.sidebar.slider(
    "Point cloud resolution",
    min_value=50,
    max_value=300,
    value=150,
    step=25
)

depth_scale = st.sidebar.slider(
    "Depth scale",
    min_value=0.1,
    max_value=3.0,
    value=0.8,
    step=0.1
)

point_size = st.sidebar.slider(
    "Point size",
    min_value=1,
    max_value=8,
    value=3
)

invert_depth = st.sidebar.checkbox(
    "Invert depth",
    value=False
)

# ==========================================
# RESIZE IMAGE AND DEPTH MAP
# ==========================================

original_width, original_height = image.size

scale = resolution / max(
    original_width,
    original_height
)

width = max(1, int(original_width * scale))
height = max(1, int(original_height * scale))

image_small = image.resize(
    (width, height),
    Image.Resampling.LANCZOS
)

depth_small = Image.fromarray(
    depth_normalised.astype(np.float32)
).resize(
    (width, height),
    Image.Resampling.BILINEAR
)

rgb = np.asarray(image_small)

depth_array = np.asarray(
    depth_small,
    dtype=np.float32
)

if invert_depth:

    depth_array = 1 - depth_array

# ==========================================
# GENERATE XYZ COORDINATES
# ==========================================

x, y = np.meshgrid(
    np.arange(width),
    np.arange(height)
)

# Centre and normalise coordinates

x = (x - width / 2) / resolution

y = -(y - height / 2) / resolution

z = depth_array * depth_scale

# Flatten coordinate arrays

x = x.flatten()

y = y.flatten()

z = z.flatten()

# ==========================================
# ASSIGN ORIGINAL PIXEL COLOURS
# ==========================================

rgb_flat = rgb.reshape(-1, 3)

colours = [
    f"rgb({r},{g},{b})"
    for r, g, b in rgb_flat
]

# ==========================================
# RENDER INTERACTIVE 3D POINT CLOUD
# ==========================================

st.divider()

st.header("3D Image Reconstruction")

fig = go.Figure()

fig.add_trace(
    go.Scatter3d(
        x=x,
        y=y,
        z=z,
        mode="markers",
        marker=dict(
            size=point_size,
            color=colours,
            opacity=1
        ),
        hovertemplate=(
            "X: %{x:.4f}<br>"
            "Y: %{y:.4f}<br>"
            "Z: %{z:.4f}"
            "<extra></extra>"
        )
    )
)

fig.update_layout(
    height=750,
    template="plotly_white",

    scene=dict(

        xaxis_title="X",

        yaxis_title="Y",

        zaxis_title="Estimated Depth",

        aspectmode="data",

        camera=dict(
            eye=dict(
                x=1.2,
                y=1.2,
                z=2.0
            )
        )
    ),

    margin=dict(
        l=0,
        r=0,
        t=0,
        b=0
    ),

    uirevision="point_cloud"
)

st.plotly_chart(
    fig,
    use_container_width=True
)

# ==========================================
# SUMMARY
# ==========================================

col1, col2, col3 = st.columns(3)

col1.metric(
    "3D Points",
    f"{len(x):,}"
)

col2.metric(
    "Image Width",
    original_width
)

col3.metric(
    "Image Height",
    original_height
)

# ==========================================
# EXPORT COORDINATES
# ==========================================

st.header("Export 3D Coordinates")

df = pd.DataFrame({

    "X": x,

    "Y": y,

    "Z": z,

    "Red": rgb_flat[:, 0],

    "Green": rgb_flat[:, 1],

    "Blue": rgb_flat[:, 2]

})

st.dataframe(
    df.head(100),
    use_container_width=True
)

st.download_button(
    label="Download 3D Point Cloud CSV",
    data=df.to_csv(index=False).encode("utf-8"),
    file_name="3d_point_cloud.csv",
    mime="text/csv"
)

st.caption(
    "Coordinates represent relative estimated depth, "
    "not calibrated physical measurements."
)
