import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import mediapipe as mp
import trimesh
import requests
import json
import io

from PIL import Image, ImageOps

# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="SASL 3D Vector Laboratory",
    layout="wide"
)

st.title("SASL 3D Vector Laboratory")

st.markdown("""
Upload a photograph or import an STL mesh of a sign.
Select points in three-dimensional space to construct,
analyse and export vector representations of the sign.
""")

# =========================================================
# SESSION STATE
# =========================================================

if "selected_points" not in st.session_state:
    st.session_state.selected_points = []

if "source_id" not in st.session_state:
    st.session_state.source_id = None

if "plot_revision" not in st.session_state:
    st.session_state.plot_revision = 0


def reset_points():
    st.session_state.selected_points = []
    st.session_state.plot_revision += 1


def update_source(source_id):
    if st.session_state.source_id != source_id:
        st.session_state.source_id = source_id
        reset_points()


# =========================================================
# SIDEBAR
# =========================================================

st.sidebar.header("Configuration")

input_mode = st.sidebar.radio(
    "Select input source",
    [
        "Upload photograph",
        "GitHub STL mesh",
        "Upload STL mesh"
    ]
)

sign_label = st.sidebar.selectbox(
    "Sign label",
    list("ABCDEFGHIJKLMNOPQRSTUVWXYZ") + ["Other"]
)

point_size = st.sidebar.slider(
    "Point size",
    2, 12, 5
)

line_width = st.sidebar.slider(
    "Vector line width",
    1, 15, 6
)

show_labels = st.sidebar.checkbox(
    "Show point labels",
    value=True
)

show_axes = st.sidebar.checkbox(
    "Show coordinate axes",
    value=True
)

close_vector = st.sidebar.checkbox(
    "Connect final point to first point",
    value=False
)

# =========================================================
# MEDIAPIPE HAND LANDMARKS
# =========================================================

mp_hands = mp.solutions.hands

landmark_names = [
    "Wrist",
    "Thumb CMC",
    "Thumb MCP",
    "Thumb IP",
    "Thumb Tip",
    "Index MCP",
    "Index PIP",
    "Index DIP",
    "Index Tip",
    "Middle MCP",
    "Middle PIP",
    "Middle DIP",
    "Middle Tip",
    "Ring MCP",
    "Ring PIP",
    "Ring DIP",
    "Ring Tip",
    "Pinky MCP",
    "Pinky PIP",
    "Pinky DIP",
    "Pinky Tip"
]


@st.cache_data
def process_image(image_bytes):

    image = Image.open(io.BytesIO(image_bytes))
    image = ImageOps.exif_transpose(image).convert("RGB")

    image_array = np.array(image)

    with mp_hands.Hands(
        static_image_mode=True,
        max_num_hands=1,
        min_detection_confidence=0.5
    ) as hands:

        results = hands.process(image_array)

    if not results.multi_hand_landmarks:
        return image_array, None, None

    if not results.multi_hand_world_landmarks:
        return image_array, None, None

    world_landmarks = (
        results.multi_hand_world_landmarks[0]
    )

    image_landmarks = (
        results.multi_hand_landmarks[0]
    )

    coordinates = []

    for landmark in world_landmarks.landmark:

        coordinates.append([
            landmark.x,
            -landmark.y,
            -landmark.z
        ])

    pixel_landmarks = []

    height, width = image_array.shape[:2]

    for landmark in image_landmarks.landmark:

        pixel_landmarks.append([
            landmark.x * width,
            landmark.y * height
        ])

    return (
        image_array,
        np.array(coordinates),
        np.array(pixel_landmarks)
    )


# =========================================================
# GITHUB INTEGRATION
# =========================================================

@st.cache_data(ttl=600)
def get_github_meshes(owner, repository, branch):

    url = (
        f"https://api.github.com/repos/"
        f"{owner}/{repository}/git/trees/"
        f"{branch}?recursive=1"
    )

    response = requests.get(url, timeout=30)
    response.raise_for_status()

    data = response.json()

    files = []

    for item in data.get("tree", []):

        path = item.get("path", "")

        if (
            path.startswith("data/meshes/")
            and path.lower().endswith(".stl")
        ):
            files.append(path)

    return sorted(files)


@st.cache_data(ttl=600)
def download_github_mesh(
    owner,
    repository,
    branch,
    file_path
):

    url = (
        f"https://raw.githubusercontent.com/"
        f"{owner}/{repository}/{branch}/{file_path}"
    )

    response = requests.get(url, timeout=60)
    response.raise_for_status()

    return response.content


# =========================================================
# STL PROCESSING
# =========================================================

@st.cache_data
def process_mesh(mesh_bytes):

    mesh = trimesh.load(
        io.BytesIO(mesh_bytes),
        file_type="stl",
        force="mesh"
    )

    vertices = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.faces)

    if len(vertices) == 0 or len(faces) == 0:
        raise ValueError("The STL mesh is empty.")

    return vertices, faces


# =========================================================
# INITIALISE VARIABLES
# =========================================================

coordinates = None
faces = None
coordinate_units = None
source_name = None
is_mesh = False

# =========================================================
# MODE 1: UPLOAD PHOTOGRAPH
# =========================================================

if input_mode == "Upload photograph":

    st.header("Upload a hand sign")

    uploaded_image = st.file_uploader(
        "Upload a photograph",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_image is None:

        st.info(
            "Upload a clear photograph of a hand sign."
        )

        st.stop()

    image_bytes = uploaded_image.getvalue()

    import hashlib

    source_id = hashlib.sha256(
        image_bytes
    ).hexdigest()

    update_source(source_id)

    source_name = uploaded_image.name

    try:

        image, coordinates, pixel_landmarks = (
            process_image(image_bytes)
        )

    except Exception as error:

        st.error(f"Image processing failed: {error}")
        st.stop()

    if coordinates is None:

        st.image(image, width=450)

        st.error(
            "No hand was detected. Upload a clearer "
            "photograph with the entire hand visible."
        )

        st.stop()

    coordinate_units = "Estimated metres"

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Original photograph")

        st.image(
            image,
            use_container_width=True
        )

    with col2:

        st.subheader("Detected landmarks")

        image_figure = go.Figure()

        image_figure.add_trace(
            go.Image(z=image)
        )

        for start, end in mp_hands.HAND_CONNECTIONS:

            image_figure.add_trace(
                go.Scatter(
                    x=[
                        pixel_landmarks[start, 0],
                        pixel_landmarks[end, 0]
                    ],
                    y=[
                        pixel_landmarks[start, 1],
                        pixel_landmarks[end, 1]
                    ],
                    mode="lines",
                    line=dict(
                        color="cyan",
                        width=3
                    ),
                    hoverinfo="skip",
                    showlegend=False
                )
            )

        image_figure.add_trace(
            go.Scatter(
                x=pixel_landmarks[:, 0],
                y=pixel_landmarks[:, 1],
                mode="markers+text",
                text=list(range(21)),
                textposition="top center",
                marker=dict(
                    size=8,
                    color="red"
                ),
                showlegend=False
            )
        )

        image_figure.update_layout(
            height=450,
            margin=dict(
                l=0, r=0, t=0, b=0
            ),
            xaxis=dict(visible=False),
            yaxis=dict(visible=False)
        )

        st.plotly_chart(
            image_figure,
            use_container_width=True
        )

    st.success(
        "21 three-dimensional hand landmarks detected."
    )

# =========================================================
# MODE 2: GITHUB STL MESH
# =========================================================

elif input_mode == "GitHub STL mesh":

    st.header("GitHub mesh repository")

    owner = st.sidebar.text_input(
        "GitHub owner"
    )

    repository = st.sidebar.text_input(
        "Repository name"
    )

    branch = st.sidebar.text_input(
        "Branch",
        value="main"
    )

    if not owner or not repository:

        st.info(
            "Enter the GitHub owner and repository name."
        )

        st.stop()

    try:

        mesh_files = get_github_meshes(
            owner,
            repository,
            branch
        )

    except Exception as error:

        st.error(
            f"Unable to access repository: {error}"
        )

        st.stop()

    if not mesh_files:

        st.warning(
            "No STL files found in data/meshes/."
        )

        st.stop()

    letters = sorted({
        path.split("/")[2]
        for path in mesh_files
        if len(path.split("/")) >= 4
    })

    if not letters:

        st.error("No alphabet folders were found.")
        st.stop()

    selected_letter = st.selectbox(
        "Select alphabet folder",
        letters
    )

    filtered_meshes = [
        path for path in mesh_files
        if path.startswith(
            f"data/meshes/{selected_letter}/"
        )
    ]

    selected_mesh = st.selectbox(
        "Select mesh variation",
        filtered_meshes
    )

    source_id = (
        f"{owner}/{repository}/"
        f"{branch}/{selected_mesh}"
    )

    update_source(source_id)

    source_name = selected_mesh

    try:

        mesh_bytes = download_github_mesh(
            owner,
            repository,
            branch,
            selected_mesh
        )

        coordinates, faces = process_mesh(
            mesh_bytes
        )

    except Exception as error:

        st.error(f"Unable to load mesh: {error}")
        st.stop()

    is_mesh = True
    coordinate_units = "STL model units"

# =========================================================
# MODE 3: UPLOAD STL FILE
# =========================================================

elif input_mode == "Upload STL mesh":

    st.header("Upload a 3D mesh")

    uploaded_mesh = st.file_uploader(
        "Upload an STL file",
        type=["stl"]
    )

    if uploaded_mesh is None:

        st.info("Upload an STL mesh to continue.")
        st.stop()

    mesh_bytes = uploaded_mesh.getvalue()

    import hashlib

    source_id = hashlib.sha256(
        mesh_bytes
    ).hexdigest()

    update_source(source_id)

    source_name = uploaded_mesh.name

    try:

        coordinates, faces = process_mesh(
            mesh_bytes
        )

    except Exception as error:

        st.error(f"Unable to process mesh: {error}")
        st.stop()

    is_mesh = True
    coordinate_units = "STL model units"

# =========================================================
# 3D VECTOR SPACE
# =========================================================

st.divider()

st.header("Interactive 3D Vector Space")

st.caption(
    "Rotate the model using your mouse. "
    "Click selectable points to add coordinates "
    "to the vector sequence."
)

fig = go.Figure()

# =========================================================
# RENDER STL MESH
# =========================================================

if is_mesh:

    fig.add_trace(
        go.Mesh3d(
            x=coordinates[:, 0],
            y=coordinates[:, 1],
            z=coordinates[:, 2],
            i=faces[:, 0],
            j=faces[:, 1],
            k=faces[:, 2],
            color="lightblue",
            opacity=0.35,
            name="Hand mesh",
            hoverinfo="skip"
        )
    )

    # Limit selectable vertices for performance.

    max_vertices = 20000

    if len(coordinates) > max_vertices:

        indices = np.linspace(
            0,
            len(coordinates) - 1,
            max_vertices,
            dtype=int
        )

    else:

        indices = np.arange(len(coordinates))

    selectable = coordinates[indices]

    selectable_trace = len(fig.data)

    fig.add_trace(
        go.Scatter3d(
            x=selectable[:, 0],
            y=selectable[:, 1],
            z=selectable[:, 2],
            mode="markers",
            customdata=indices,
            marker=dict(
                size=point_size,
                color="royalblue",
                opacity=0.45
            ),
            name="Selectable mesh vertices"
        )
    )

# =========================================================
# RENDER HAND LANDMARKS
# =========================================================

else:

    for start, end in mp_hands.HAND_CONNECTIONS:

        fig.add_trace(
            go.Scatter3d(
                x=[
                    coordinates[start, 0],
                    coordinates[end, 0]
                ],
                y=[
                    coordinates[start, 1],
                    coordinates[end, 1]
                ],
                z=[
                    coordinates[start, 2],
                    coordinates[end, 2]
                ],
                mode="lines",
                line=dict(
                    color="gray",
                    width=5
                ),
                hoverinfo="skip",
                showlegend=False
            )
        )

    selectable_trace = len(fig.data)

    fig.add_trace(
        go.Scatter3d(
            x=coordinates[:, 0],
            y=coordinates[:, 1],
            z=coordinates[:, 2],
            mode=(
                "markers+text"
                if show_labels
                else "markers"
            ),
            text=list(range(21)),
            customdata=list(range(21)),
            hovertext=landmark_names,
            textposition="top center",
            marker=dict(
                size=point_size + 2,
                color="royalblue"
            ),
            name="Hand landmarks"
        )
    )

# =========================================================
# MANUAL POINT SELECTION
# =========================================================

# Streamlit's native Plotly selection does not reliably
# support 3D Scatter3d click events.
#
# Therefore, the point selector below provides a reliable
# way to add exact 3D coordinates without a custom component.

st.subheader("Manual annotation")

if is_mesh:

    selected_index = st.number_input(
        "Mesh vertex index",
        min_value=0,
        max_value=len(coordinates) - 1,
        value=0,
        step=1
    )

else:

    selected_index = st.selectbox(
        "Select a hand landmark",
        options=list(range(21)),
        format_func=lambda index: (
            f"{index}: {landmark_names[index]}"
        )
    )

selected_index = int(selected_index)

preview = coordinates[selected_index]

fig.add_trace(
    go.Scatter3d(
        x=[preview[0]],
        y=[preview[1]],
        z=[preview[2]],
        mode="markers",
        marker=dict(
            size=point_size + 5,
            color="orange"
        ),
        name="Current point"
    )
)

col1, col2, col3 = st.columns(3)

with col1:

    if st.button(
        "Add selected point",
        use_container_width=True
    ):

        point = coordinates[selected_index]

        st.session_state.selected_points.append({
            "source_index": selected_index,
            "x": float(point[0]),
            "y": float(point[1]),
            "z": float(point[2])
        })

with col2:

    if st.button(
        "Undo last point",
        use_container_width=True
    ):

        if st.session_state.selected_points:

            st.session_state.selected_points.pop()

with col3:

    if st.button(
        "Clear all points",
        use_container_width=True
    ):

        reset_points()

# =========================================================
# MANUALLY ENTER COORDINATES
# =========================================================

with st.expander("Enter custom XYZ coordinates"):

    with st.form("custom_coordinates"):

        c1, c2, c3 = st.columns(3)

        with c1:
            custom_x = st.number_input(
                "X coordinate",
                format="%.6f"
            )

        with c2:
            custom_y = st.number_input(
                "Y coordinate",
                format="%.6f"
            )

        with c3:
            custom_z = st.number_input(
                "Z coordinate",
                format="%.6f"
            )

        add_custom = st.form_submit_button(
            "Add custom point"
        )

        if add_custom:

            st.session_state.selected_points.append({
                "source_index": None,
                "x": float(custom_x),
                "y": float(custom_y),
                "z": float(custom_z)
            })

# =========================================================
# DRAW SELECTED POINTS AND VECTORS
# =========================================================

selected_points = st.session_state.selected_points

if selected_points:

    selected_array = np.array([
        [point["x"], point["y"], point["z"]]
        for point in selected_points
    ])

    point_labels = [
        f"P{i + 1}"
        for i in range(len(selected_array))
    ]

    fig.add_trace(
        go.Scatter3d(
            x=selected_array[:, 0],
            y=selected_array[:, 1],
            z=selected_array[:, 2],
            mode=(
                "markers+text"
                if show_labels
                else "markers"
            ),
            text=point_labels,
            textposition="top center",
            marker=dict(
                size=point_size + 4,
                color="red"
            ),
            name="Annotated points"
        )
    )

    line_array = selected_array.copy()

    if close_vector and len(line_array) > 2:

        line_array = np.vstack([
            line_array,
            line_array[0]
        ])

    fig.add_trace(
        go.Scatter3d(
            x=line_array[:, 0],
            y=line_array[:, 1],
            z=line_array[:, 2],
            mode="lines",
            line=dict(
                color="red",
                width=line_width
            ),
            name="Annotation vectors"
        )
    )

# =========================================================
# CONFIGURE 3D GRAPH
# =========================================================

fig.update_layout(
    height=750,
    template="plotly_white",
    uirevision=source_id,
    scene=dict(
        xaxis=dict(
            title="X",
            visible=show_axes
        ),
        yaxis=dict(
            title="Y",
            visible=show_axes
        ),
        zaxis=dict(
            title="Z",
            visible=show_axes
        ),
        aspectmode="data",
        camera=dict(
            eye=dict(
                x=1.5,
                y=1.5,
                z=1.5
            )
        )
    ),
    margin=dict(
        l=0,
        r=0,
        t=20,
        b=0
    )
)

st.plotly_chart(
    fig,
    use_container_width=True,
    key=f"vector_plot_{st.session_state.plot_revision}"
)

st.caption(
    f"Coordinate units: {coordinate_units}"
)

# =========================================================
# CALCULATE VECTOR INFORMATION
# =========================================================

st.divider()

st.header("Vector Analysis")

vector_data = []
angle_data = []

if len(selected_points) >= 2:

    points_array = np.array([
        [point["x"], point["y"], point["z"]]
        for point in selected_points
    ])

    pairs = [
        (i, i + 1)
        for i in range(len(points_array) - 1)
    ]

    if close_vector and len(points_array) > 2:

        pairs.append(
            (len(points_array) - 1, 0)
        )

    for i, j in pairs:

        vector = (
            points_array[j] - points_array[i]
        )

        magnitude = np.linalg.norm(vector)

        if magnitude > 0:

            direction = vector / magnitude

        else:

            direction = np.zeros(3)

        vector_data.append({
            "vector": f"P{i + 1} to P{j + 1}",
            "dx": float(vector[0]),
            "dy": float(vector[1]),
            "dz": float(vector[2]),
            "magnitude": float(magnitude),
            "unit_x": float(direction[0]),
            "unit_y": float(direction[1]),
            "unit_z": float(direction[2])
        })

    # Calculate angles between consecutive vectors.

    for i in range(len(vector_data) - 1):

        v1 = np.array([
            vector_data[i]["dx"],
            vector_data[i]["dy"],
            vector_data[i]["dz"]
        ])

        v2 = np.array([
            vector_data[i + 1]["dx"],
            vector_data[i + 1]["dy"],
            vector_data[i + 1]["dz"]
        ])

        denominator = (
            np.linalg.norm(v1)
            * np.linalg.norm(v2)
        )

        if denominator > 0:

            cosine = np.clip(
                np.dot(v1, v2) / denominator,
                -1,
                1
            )

            angle = np.degrees(
                np.arccos(cosine)
            )

            angle_data.append({
                "vector_1": vector_data[i]["vector"],
                "vector_2": vector_data[i + 1]["vector"],
                "angle_degrees": float(angle)
            })

# =========================================================
# SUMMARY METRICS
# =========================================================

total_length = sum(
    vector["magnitude"]
    for vector in vector_data
)

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Available points",
    len(coordinates)
)

col2.metric(
    "Annotated points",
    len(selected_points)
)

col3.metric(
    "Vectors",
    len(vector_data)
)

col4.metric(
    "Total vector length",
    f"{total_length:.4f}"
)

# =========================================================
# COORDINATE TABLE
# =========================================================

if selected_points:

    st.subheader("Selected point coordinates")

    points_df = pd.DataFrame(selected_points)

    points_df.insert(
        0,
        "point",
        [
            f"P{i + 1}"
            for i in range(len(points_df))
        ]
    )

    points_df["sign"] = sign_label
    points_df["units"] = coordinate_units

    st.dataframe(
        points_df,
        use_container_width=True
    )

    st.download_button(
        "Download point coordinates (CSV)",
        data=points_df.to_csv(
            index=False
        ).encode("utf-8"),
        file_name=f"SASL_{sign_label}_points.csv",
        mime="text/csv"
    )

# =========================================================
# VECTOR TABLE
# =========================================================

if vector_data:

    st.subheader("Vector components and magnitudes")

    vectors_df = pd.DataFrame(vector_data)

    vectors_df["sign"] = sign_label
    vectors_df["units"] = coordinate_units

    st.dataframe(
        vectors_df,
        use_container_width=True
    )

    st.download_button(
        "Download vectors (CSV)",
        data=vectors_df.to_csv(
            index=False
        ).encode("utf-8"),
        file_name=f"SASL_{sign_label}_vectors.csv",
        mime="text/csv"
    )

# =========================================================
# ANGLE TABLE
# =========================================================

if angle_data:

    st.subheader("Angles between consecutive vectors")

    angles_df = pd.DataFrame(angle_data)

    st.dataframe(
        angles_df,
        use_container_width=True
    )

    st.download_button(
        "Download angles (CSV)",
        data=angles_df.to_csv(
            index=False
        ).encode("utf-8"),
        file_name=f"SASL_{sign_label}_angles.csv",
        mime="text/csv"
    )

# =========================================================
# EXPORT COMPLETE ANNOTATION
# =========================================================

if selected_points:

    st.subheader("Export complete annotation")

    export_data = {
        "sign": sign_label,
        "source": source_name,
        "source_type": input_mode,
        "coordinate_units": coordinate_units,
        "number_of_points": len(selected_points),
        "number_of_vectors": len(vector_data),
        "total_vector_length": float(total_length),
        "points": selected_points,
        "vectors": vector_data,
        "angles": angle_data
    }

    st.download_button(
        "Download complete annotation (JSON)",
        data=json.dumps(
            export_data,
            indent=4
        ),
        file_name=f"SASL_{sign_label}_annotation.json",
        mime="application/json"
    )

else:

    st.info(
        "Select and add points to generate "
        "the coordinate and vector datasets."
    )

# =========================================================
# EXPORT ALL SOURCE COORDINATES
# =========================================================

with st.expander("Export original 3D coordinate space"):

    original_df = pd.DataFrame(
        coordinates,
        columns=["x", "y", "z"]
    )

    original_df.insert(
        0,
        "index",
        range(len(original_df))
    )

    if not is_mesh:

        original_df["landmark"] = landmark_names

    st.dataframe(
        original_df.head(100),
        use_container_width=True
    )

    st.download_button(
        "Download all original coordinates",
        data=original_df.to_csv(
            index=False
        ).encode("utf-8"),
        file_name=f"SASL_{sign_label}_3D_space.csv",
        mime="text/csv"
    )

st.divider()

st.caption(
    "SASL Human Language Technologies | "
    "3D Spatial Annotation Laboratory"
)
