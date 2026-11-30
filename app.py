import streamlit as st
import streamlit.components.v1 as components
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import trimesh, requests, io, json, base64
from PIL import Image
from pathlib import Path
import mediapipe as mp

st.set_page_config(page_title='SASL Vector Laboratory', layout='wide')
picker = components.declare_component('surface_picker', path=str(Path(__file__).parent/'picker'))
st.title('SASL 3D Vector Space Laboratory')
mode=st.sidebar.radio('Source', ['Camera / photograph','STL mesh'])
@st.cache_data(ttl=600)
def repository_files(repo, branch):
    r=requests.get(f'https://api.github.com/repos/{repo}/git/trees/{branch}',params={'recursive':'1'},timeout=30); r.raise_for_status()
    data=r.json()
    if data.get('truncated'): raise ValueError('Repository tree truncated. Upload STL locally instead.')
    return [x['path'] for x in data['tree'] if x['path'].startswith('data/meshes/') and x['path'].lower().endswith('.stl')]
@st.cache_data
def landmarks(raw):
    im=np.asarray(Image.open(io.BytesIO(raw)).convert('RGB'))
    with mp.solutions.hands.Hands(static_image_mode=True,max_num_hands=1,min_detection_confidence=.5) as h:
        result=h.process(im)
    if not result.multi_hand_world_landmarks: return None,None
    xyz=np.array([[p.x,-p.y,-p.z] for p in result.multi_hand_world_landmarks[0].landmark])
    xy=np.array([[p.x,p.y] for p in result.multi_hand_landmarks[0].landmark])
    return xyz-xyz[0],xy
fig=go.Figure(); raw=None; source=None; xyz=None; units=''; image_data=None; xy=None
if mode=='Camera / photograph':
    method=st.radio('Image input',['Camera','Upload'],horizontal=True)
    f=st.camera_input('Capture hand') if method=='Camera' else st.file_uploader('Hand photograph',type=['jpg','jpeg','png'])
    if f:
        raw=f.getvalue(); source=f.name; units='estimated metres, wrist-relative'
        xyz,xy=landmarks(raw)
        if xyz is None: st.error('No hand detected. Try a clear, well-lit photograph.'); st.stop()
        im=Image.open(io.BytesIO(raw)).convert('RGB'); b=io.BytesIO(); im.save(b,format='PNG'); image_data=base64.b64encode(b.getvalue()).decode()
        for a,b in mp.solutions.hands.HAND_CONNECTIONS:
            q=xyz[[a,b]]; fig.add_trace(go.Scatter3d(x=q[:,0],y=q[:,1],z=q[:,2],mode='lines',line=dict(color='gray',width=4),showlegend=False,hoverinfo='skip'))
        fig.add_trace(go.Scatter3d(x=xyz[:,0],y=xyz[:,1],z=xyz[:,2],mode='markers+text',text=list(range(21)),marker=dict(size=5,color='royalblue'),name='Landmarks'))
else:
    method=st.radio('Mesh input',['GitHub repository','Upload STL'],horizontal=True)
    if method=='GitHub repository':
        repo=st.text_input('GitHub owner/repository'); branch=st.text_input('Branch','main')
        if repo:
            try:
                paths=repository_files(repo.strip(),branch)
                if not paths: st.warning('No STL files found in data/meshes/.'); st.stop()
                letter=st.selectbox('Letter folder',sorted(set(p.split('/')[2] for p in paths)))
                source=st.selectbox('Mesh',[p for p in paths if p.split('/')[2]==letter])
                from urllib.parse import quote
                r=requests.get(f'https://raw.githubusercontent.com/{repo}/{quote(branch,safe="")}/{quote(source,safe="/")}',timeout=60); r.raise_for_status(); raw=r.content
            except Exception as e: st.error(str(e)); st.stop()
    else:
        f=st.file_uploader('STL file',type=['stl'])
        if f: raw=f.getvalue(); source=f.name
    if raw:
        units='STL model units (unspecified)'
        try: mesh=trimesh.load(io.BytesIO(raw),file_type='stl',force='mesh'); xyz=np.asarray(mesh.vertices); faces=np.asarray(mesh.faces)
        except Exception as e: st.error(str(e)); st.stop()
        if not len(faces): st.error('Empty mesh'); st.stop()
        fig.add_trace(go.Mesh3d(x=xyz[:,0],y=xyz[:,1],z=xyz[:,2],i=faces[:,0],j=faces[:,1],k=faces[:,2],color='lightgray',flatshading=False,name='STL'))
if raw is None: st.info('Choose a source to begin.'); st.stop()
import hashlib
sid=hashlib.sha256(raw).hexdigest()+mode
if st.session_state.get('source_id')!=sid:
    st.session_state.update(source_id=sid,points=[],seen=None,revision=0)
left,right=st.columns([3,2]);
with right:
    st.subheader('Annotation controls')
    label=st.text_input('Sign label',value='')
    if st.button('Undo last point') and st.session_state.points: st.session_state.points.pop()
    if st.button('Clear annotation'): st.session_state.points=[]; st.session_state.revision+=1
    st.caption('Mesh: click the visible surface. Photograph: click a detected landmark on the image or 3D view. Drag to rotate.')
with left:
    event=picker(vertices=xyz.tolist(),faces=faces.tolist() if mode=='STL mesh' else [],photo=image_data,xy=xy.tolist() if xy is not None else [],points=st.session_state.points,key=sid+str(st.session_state.revision),default=None)
    if event and event.get('id')!=st.session_state.seen:
        st.session_state.seen=event['id']; p=event.get('point')
        if p is not None and len(p)==3 and np.isfinite(p).all(): st.session_state.points.append(p); st.rerun()
    p=np.asarray(st.session_state.points)
    if len(p): fig.add_trace(go.Scatter3d(x=p[:,0],y=p[:,1],z=p[:,2],mode='lines+markers+text',text=[f'P{i+1}' for i in range(len(p))],line=dict(color='red',width=6),marker=dict(size=5),name='Annotation'))
    fig.update_layout(scene=dict(aspectmode='data',xaxis_title='X',yaxis_title='Y',zaxis_title='Z'),margin=dict(l=0,r=0,t=20,b=0),height=480)
    st.plotly_chart(fig,use_container_width=True)
with right:
    points=pd.DataFrame(st.session_state.points,columns=['x','y','z']); points.insert(0,'point',range(1,len(points)+1))
    st.write(units); st.dataframe(points,hide_index=True)
    d=np.diff(np.asarray(st.session_state.points).reshape(-1,3),axis=0)
    vectors=pd.DataFrame(d,columns=['dx','dy','dz']); vectors['magnitude']=np.linalg.norm(d,axis=1); vectors.insert(0,'from',range(1,len(d)+1)); vectors.insert(1,'to',range(2,len(d)+2))
    st.dataframe(vectors,hide_index=True)
    st.download_button('Points CSV',points.assign(sign=label,source=source,units=units).to_csv(index=False),'points.csv')
    st.download_button('Vectors CSV',vectors.assign(sign=label,source=source,units=units).to_csv(index=False),'vectors.csv')
    st.download_button('Complete JSON',json.dumps(dict(sign=label,source=source,units=units,points=points.to_dict('records'),vectors=vectors.to_dict('records')),indent=2),'annotation.json')

