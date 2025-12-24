"""
SAM3 Segmentation Studio - Streamlit Application
A modern UI for SAM3 image and video segmentation with text prompts.
"""

import streamlit as st
import cv2
import tempfile
import os
from PIL import Image
import numpy as np

# Page configuration
st.set_page_config(
    page_title="SAM3 Segmentation Studio",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern UI
st.markdown("""
<style>
    /* Main theme */
    .stApp {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
    }
    
    /* Header styling */
    .main-header {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 15px;
        margin-bottom: 2rem;
        text-align: center;
        box-shadow: 0 10px 40px rgba(102, 126, 234, 0.3);
    }
    
    .main-header h1 {
        color: white;
        font-size: 2.5rem;
        font-weight: 700;
        margin: 0;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.2);
    }
    
    .main-header p {
        color: rgba(255,255,255,0.9);
        font-size: 1.1rem;
        margin-top: 0.5rem;
    }
    
    /* Card styling */
    .upload-card {
        background: rgba(255,255,255,0.05);
        border: 1px solid rgba(255,255,255,0.1);
        border-radius: 15px;
        padding: 1.5rem;
        backdrop-filter: blur(10px);
        transition: all 0.3s ease;
    }
    
    .upload-card:hover {
        border-color: rgba(102, 126, 234, 0.5);
        box-shadow: 0 5px 20px rgba(102, 126, 234, 0.2);
    }
    
    /* Button styling */
    .stButton > button {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        padding: 0.75rem 2rem;
        border-radius: 10px;
        font-weight: 600;
        font-size: 1rem;
        transition: all 0.3s ease;
        width: 100%;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 30px rgba(102, 126, 234, 0.4);
    }
    
    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background: rgba(255,255,255,0.05);
        padding: 0.5rem;
        border-radius: 15px;
    }
    
    .stTabs [data-baseweb="tab"] {
        background: transparent;
        border-radius: 10px;
        padding: 0.5rem 1.5rem;
        color: rgba(255,255,255,0.7);
    }
    
    .stTabs [aria-selected="true"] {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
    }
    
    /* Status boxes */
    .status-box {
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
    
    .status-success {
        background: rgba(46, 204, 113, 0.2);
        border: 1px solid rgba(46, 204, 113, 0.5);
        color: #2ecc71;
    }
    
    .status-info {
        background: rgba(52, 152, 219, 0.2);
        border: 1px solid rgba(52, 152, 219, 0.5);
        color: #3498db;
    }
    
    .status-warning {
        background: rgba(241, 196, 15, 0.2);
        border: 1px solid rgba(241, 196, 15, 0.5);
        color: #f1c40f;
    }
    
    /* Sidebar styling */
    .css-1d391kg {
        background: rgba(255,255,255,0.02);
    }
    
    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    
    /* Result container */
    .result-container {
        background: rgba(255,255,255,0.05);
        border-radius: 15px;
        padding: 1rem;
        margin-top: 1rem;
    }
    
    /* Metric cards */
    .metric-card {
        background: linear-gradient(135deg, rgba(102, 126, 234, 0.2), rgba(118, 75, 162, 0.2));
        border-radius: 10px;
        padding: 1rem;
        text-align: center;
        border: 1px solid rgba(255,255,255,0.1);
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'model_loaded' not in st.session_state:
    st.session_state.model_loaded = False
if 'processor' not in st.session_state:
    st.session_state.processor = None

@st.cache_resource
def load_sam3_model(checkpoint_path="sam3.pt"):
    """Load SAM3 model with caching - CPU mode"""
    try:
        from sam3 import build_sam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor
        
        # Force CPU mode and use local checkpoint
        model = build_sam3_image_model(
            checkpoint_path=checkpoint_path,
            device="cpu",
            load_from_HF=False
        )
        # Also force CPU on processor
        processor = Sam3Processor(model, device="cpu")
        return processor, None
    except Exception as e:
        import traceback
        return None, f"{str(e)}\n{traceback.format_exc()}"

def process_image(processor, image_pil, prompt, show_boxes=True, show_masks=True, 
                  mask_alpha=0.5, line_width=3, show_conf=True):
    """Process image with SAM3"""
    from sam3.visualize.utils import draw_box_and_masks
    
    # Convert PIL to numpy for OpenCV
    image_np = np.array(image_pil)
    image_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
    
    # Run inference
    state = processor.set_image(image_pil)
    results = processor.set_text_prompt(state=state, prompt=prompt)
    
    # Draw results
    result_image = draw_box_and_masks(
        image_bgr,
        results=results,
        show_boxes=show_boxes,
        show_masks=show_masks,
        mask_alpha=mask_alpha,
        show_conf=show_conf,
        line_width=line_width,
        label=prompt
    )
    
    # Convert back to RGB for display
    result_rgb = cv2.cvtColor(result_image, cv2.COLOR_BGR2RGB)
    
    # Count detections
    num_detections = len(results.get('boxes', [])) if isinstance(results, dict) else 0
    
    return result_rgb, num_detections

def process_video(processor, video_path, prompt, progress_bar, status_text,
                  show_boxes=True, show_masks=True, line_width=3):
    """Process video with SAM3 frame by frame"""
    from sam3.visualize.utils import draw_box_and_masks
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None, "Error opening video file"
    
    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Create output video
    output_path = tempfile.NamedTemporaryFile(suffix='.mp4', delete=False).name
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1
        progress = frame_count / total_frames
        progress_bar.progress(progress)
        status_text.text(f"Processing frame {frame_count}/{total_frames}")
        
        # Convert to PIL
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image_pil = Image.fromarray(frame_rgb)
        
        # Run inference
        state = processor.set_image(image_pil)
        results = processor.set_text_prompt(state=state, prompt=prompt)
        
        # Draw results
        output_frame = draw_box_and_masks(
            frame,
            results=results,
            show_boxes=show_boxes,
            show_masks=show_masks,
            line_width=line_width,
            label=prompt
        )
        
        writer.write(output_frame)
    
    cap.release()
    writer.release()
    
    return output_path, None

# Main Header
st.markdown("""
<div class="main-header">
    <h1>🎯 SAM3 Segmentation Studio</h1>
    <p>Segment Anything with Text Prompts - Powered by Meta's SAM3</p>
</div>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.markdown("### ⚙️ Model Settings")
    
    model_path = st.text_input(
        "Model Path",
        value="sam3.pt",
        help="Path to the SAM3 checkpoint file"
    )
    
    if st.button("🚀 Load Model", key="load_model"):
        with st.spinner("Loading SAM3 model... This may take a moment."):
            processor, error = load_sam3_model(model_path)
            if error:
                st.error(f"❌ Failed to load model: {error}")
            else:
                st.session_state.processor = processor
                st.session_state.model_loaded = True
                st.success("✅ Model loaded successfully!")
    
    if st.session_state.model_loaded:
        st.markdown("""
        <div class="status-box status-success">
            ✅ Model Ready
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="status-box status-warning">
            ⚠️ Model Not Loaded
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    st.markdown("### 🎨 Visualization Settings")
    
    show_boxes = st.checkbox("Show Bounding Boxes", value=True)
    show_masks = st.checkbox("Show Segmentation Masks", value=True)
    show_conf = st.checkbox("Show Confidence Scores", value=True)
    mask_alpha = st.slider("Mask Opacity", 0.0, 1.0, 0.5, 0.1)
    line_width = st.slider("Line Width", 1, 10, 3)
    
    st.markdown("---")
    st.markdown("### 📝 About")
    st.markdown("""
    **SAM3** (Segment Anything 3) is a unified foundation model for promptable segmentation.
    
    - 🖼️ Supports images & videos
    - 📝 Text-based prompts
    - 🎯 Instance segmentation
    - 📦 Bounding box detection
    """)

# Main content area
tab1, tab2 = st.tabs(["🖼️ Image Segmentation", "🎬 Video Segmentation"])

# Image Tab
with tab1:
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 📤 Upload Image")
        
        uploaded_image = st.file_uploader(
            "Choose an image",
            type=['jpg', 'jpeg', 'png', 'webp'],
            key="image_uploader"
        )
        
        # Or use sample images
        st.markdown("**Or use a sample image:**")
        sample_images = {
            "🐕 Dogs": "assets/images/dogs.jpg",
            "🐦 Birds": "assets/images/birds.jpg",
            "🚗 Car": "assets/images/car.jpg",
            "🍎 Apples": "assets/images/apples.jpg",
            "🏠 House": "assets/images/house.jpg",
            "🦁 Zoo": "assets/images/zoo.jpg"
        }
        
        sample_choice = st.selectbox("Select Sample", ["None"] + list(sample_images.keys()))
        
        prompt = st.text_input(
            "🔍 Enter detection prompt",
            value="dog",
            placeholder="e.g., dog, person, car, bird...",
            help="Enter what you want to detect/segment"
        )
        
        process_btn = st.button("🎯 Run Segmentation", key="process_image", use_container_width=True)
    
    with col2:
        st.markdown("### 🎨 Result")
        result_placeholder = st.empty()
        metrics_placeholder = st.empty()
    
    if process_btn:
        if not st.session_state.model_loaded:
            st.error("⚠️ Please load the model first from the sidebar!")
        else:
            # Determine image source
            image_pil = None
            
            if uploaded_image is not None:
                image_pil = Image.open(uploaded_image).convert("RGB")
            elif sample_choice != "None":
                image_path = sample_images[sample_choice]
                if os.path.exists(image_path):
                    image_pil = Image.open(image_path).convert("RGB")
                else:
                    st.error(f"Sample image not found: {image_path}")
            
            if image_pil is not None:
                with st.spinner("🔄 Processing image..."):
                    try:
                        result_image, num_detections = process_image(
                            st.session_state.processor,
                            image_pil,
                            prompt,
                            show_boxes=show_boxes,
                            show_masks=show_masks,
                            mask_alpha=mask_alpha,
                            line_width=line_width,
                            show_conf=show_conf
                        )
                        
                        with result_placeholder.container():
                            st.image(result_image, caption=f"Segmentation Result: '{prompt}'", use_container_width=True)
                        
                        with metrics_placeholder.container():
                            mcol1, mcol2, mcol3 = st.columns(3)
                            with mcol1:
                                st.metric("🎯 Detections", num_detections)
                            with mcol2:
                                st.metric("📝 Prompt", prompt)
                            with mcol3:
                                st.metric("✅ Status", "Success")
                        
                        # Download button
                        result_pil = Image.fromarray(result_image)
                        import io
                        buf = io.BytesIO()
                        result_pil.save(buf, format='PNG')
                        st.download_button(
                            "📥 Download Result",
                            buf.getvalue(),
                            file_name=f"sam3_result_{prompt}.png",
                            mime="image/png",
                            use_container_width=True
                        )
                        
                    except Exception as e:
                        import traceback
                        st.error(f"❌ Error processing image: {str(e)}\n\n{traceback.format_exc()}")
            else:
                st.warning("⚠️ Please upload an image or select a sample image.")

# Video Tab
with tab2:
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 📤 Upload Video")
        
        uploaded_video = st.file_uploader(
            "Choose a video",
            type=['mp4', 'avi', 'mov', 'mkv'],
            key="video_uploader"
        )
        
        video_prompt = st.text_input(
            "🔍 Enter detection prompt",
            value="person",
            placeholder="e.g., person, car, dog...",
            key="video_prompt",
            help="Enter what you want to detect/segment in the video"
        )
        
        st.info("⚠️ **Note:** Video processing runs frame-by-frame and may take some time for longer videos.")
        
        process_video_btn = st.button("🎬 Process Video", key="process_video", use_container_width=True)
    
    with col2:
        st.markdown("### 🎨 Result")
        video_result_placeholder = st.empty()
        video_progress = st.empty()
        video_status = st.empty()
    
    if process_video_btn:
        if not st.session_state.model_loaded:
            st.error("⚠️ Please load the model first from the sidebar!")
        elif uploaded_video is None:
            st.warning("⚠️ Please upload a video file.")
        else:
            # Save uploaded video to temp file
            with tempfile.NamedTemporaryFile(suffix='.mp4', delete=False) as tmp_file:
                tmp_file.write(uploaded_video.read())
                video_path = tmp_file.name
            
            progress_bar = video_progress.progress(0)
            status_text = video_status.empty()
            
            try:
                output_path, error = process_video(
                    st.session_state.processor,
                    video_path,
                    video_prompt,
                    progress_bar,
                    status_text,
                    show_boxes=show_boxes,
                    show_masks=show_masks,
                    line_width=line_width
                )
                
                if error:
                    st.error(f"❌ Error: {error}")
                else:
                    status_text.text("✅ Processing complete!")
                    
                    # Display result video
                    with open(output_path, 'rb') as f:
                        video_bytes = f.read()
                    
                    video_result_placeholder.video(video_bytes)
                    
                    # Download button
                    st.download_button(
                        "📥 Download Processed Video",
                        video_bytes,
                        file_name=f"sam3_video_{video_prompt}.mp4",
                        mime="video/mp4",
                        use_container_width=True
                    )
                    
                    # Cleanup temp files
                    os.unlink(output_path)
                    
            except Exception as e:
                st.error(f"❌ Error processing video: {str(e)}")
            finally:
                os.unlink(video_path)

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: rgba(255,255,255,0.5); padding: 1rem;">
    <p>🎯 SAM3 Segmentation Studio | Powered by Meta's Segment Anything 3</p>
    <p>Built with ❤️ using Streamlit</p>
</div>
""", unsafe_allow_html=True)
