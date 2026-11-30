import io
import numpy as np
import streamlit as st
import cv2
import torch
import plotly.graph_objects as go
from PIL import Image, ImageOps
from scipy.spatial import cKDTree

st.set_page_config(page_title='2D to 3D Reconstruction', layout='wide')
st.title('2D to 3D Image Reconstruction')
st.caption('MiDaS Small | Relative depth | 3D surface | Point cloud')

@st.cache_resource
def load_model():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = torch.hub.load('intel-isl/MiDaS:master', 'MiDaS_small', trust_repo=True)
    model.to(device).eval()
    transforms = torch.hub.load('intel-isl/MiDaS:master', 'transforms', trust_repo=True)
    return model, transforms.small_transform, device

@st.cache_data(show_spinner=False)
def reconstruct_depth(rgb):
    model, transform, device = load_model()
    batch = transform(rgb).to(device)
    with torch.inference_mode():
        prediction = model(batch)
        prediction = torch.nn.functional.interpolate(prediction.unsqueeze(1), size=rgb.shape[:2], mode='bicubic', align_corners=False).squeeze(0).squeeze(0)
    depth = prediction.cpu().numpy()
    if not np.isfinite(depth).all():
        raise ValueError('The model returned non-finite depth values.')
    normalised = cv2.normalize(depth, None, 0, 1, cv2.NORM_MINMAX)
    return cv2.GaussianBlur(normalised, (5, 5), 0)

@st.cache_data
def make_cloud(rgb, depth, step, clean):
    h, w = depth.shape
    focal = 0.9 * max(w, h)
    distance = cv2.normalize(1.0 / (depth + 0.05), None, 0.5, 5.0, cv2.NORM_MINMAX)
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    points = np.stack(((u-w/2)*distance/focal, -(v-h/2)*distance/focal, -distance), axis=-1).reshape(-1, 3)[::step]
    colours = rgb.reshape(-1, 3)[::step]
    valid = np.isfinite(points).all(axis=1)
    points, colours = points[valid], colours[valid]
    if clean and len(points)>20:
        distances, _ = cKDTree(points).query(points, k=21)
        mean_dist = distances[:, 1:].mean(axis=1)
        keep = mean_dist <= mean_dist.mean() + 2 * mean_dist.std()
        points, colours = points[keep], colours[keep]
    return points, colours

def ply_bytes(points, colours):
    header = f'ply\nformat ascii 1.0\nelement vertex {len(points)}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n'
    buffer = io.StringIO()
    buffer.write(header)
    np.savetxt(buffer, np.column_stack((points, colours)), fmt='%.7f %.7f %.7f %d %d %d')
    return buffer.getvalue().encode('ascii')

uploaded = st.file_uploader('Upload a 2D image', type=['jpg','jpeg','png'])
if uploaded is None:
    st.info('Upload a photograph to begin. The AI model loads only after an image is supplied.')
    st.stop()
try:
    image = ImageOps.exif_transpose(Image.open(uploaded)).convert('RGB')
    image.thumbnail((640,640))
    rgb = np.asarray(image).copy()
except Exception as exc:
    st.error(f'Image could not be opened: {exc}')
    st.stop()

st.image(image, caption='Uploaded image', width=350)
try:
    with st.spinner('Estimating depth. First run downloads the MiDaS model and may take several minutes.'):
        depth = reconstruct_depth(rgb)
except Exception as exc:
    st.error(f'MiDaS inference failed: {exc}')
    st.exception(exc)
    st.stop()

st.sidebar.header('Rendering settings')
resolution = st.sidebar.slider('Surface width', 50, 250, 150, 25)
step = st.sidebar.slider('Point sampling step', 1, 16, 4)
clean = st.sidebar.checkbox('Remove statistical outliers', True)
size = st.sidebar.slider('Point size', 1, 6, 2)
st.subheader('Estimated depth')
st.image(cv2.applyColorMap((np.clip(depth,0,1)*255).astype(np.uint8), cv2.COLORMAP_INFERNO)[:,:,::-1], caption='Relative inverse depth (smoothed)', width=450)

h,w = depth.shape
sw = resolution
sh = max(1, round(h*sw/w))
# Limit extreme portrait aspect ratios to keep rendering bounded.
if sh>500:
    sw,sh = max(1,round(sw*500/sh)),500
small_depth = cv2.resize(depth,(sw,sh),interpolation=cv2.INTER_AREA)
small_rgb = cv2.resize(rgb,(sw,sh),interpolation=cv2.INTER_AREA)
x,y = np.meshgrid(np.arange(sw),np.arange(sh))
surface = go.Figure(go.Surface(x=x,y=-y,z=small_depth*100,surfacecolor=cv2.cvtColor(small_rgb,cv2.COLOR_RGB2GRAY),colorscale='Viridis',showscale=False))
surface.update_layout(height=650,scene=dict(xaxis_title='X',yaxis_title='Y',zaxis_title='Relative depth',aspectmode='data'),margin=dict(l=0,r=0,t=0,b=0))
st.subheader('Interactive 3D surface')
st.plotly_chart(surface,use_container_width=True)

points,colours = make_cloud(rgb,depth,step,clean)
st.subheader('Coloured 3D point cloud')
# Bound the browser preview; exports retain every cleaned sampled point.
indices = np.linspace(0,len(points)-1,min(len(points),60000),dtype=int) if len(points) else np.array([],dtype=int)
p,c = points[indices],colours[indices]
fig = go.Figure(go.Scatter3d(x=p[:,0],y=p[:,1],z=p[:,2],mode='markers',marker=dict(size=size,color=[f'rgb({r},{g},{b})' for r,g,b in c],opacity=1)))
fig.update_layout(height=700,scene=dict(xaxis_title='X',yaxis_title='Y',zaxis_title='Z',aspectmode='data'),margin=dict(l=0,r=0,t=0,b=0))
st.plotly_chart(fig,use_container_width=True)
st.metric('Exportable points',f'{len(points):,}')
st.caption(f'Browser preview: {len(p):,} points. Coordinates use approximate relative distance, not calibrated physical units.')
buf=io.StringIO()
np.savetxt(buf,np.column_stack((points,colours)),delimiter=',',header='x,y,z,red,green,blue',comments='',fmt=['%.7f']*3+['%d']*3)
a,b=st.columns(2)
a.download_button('Download PLY',ply_bytes(points,colours),'image_point_cloud.ply','application/octet-stream')
b.download_button('Download CSV',buf.getvalue(),'image_point_cloud.csv','text/csv')
