
import streamlit as st
import torch
import re

from transformers import (
    AutoProcessor,
    AutoModelForCausalLM,
    AutoTokenizer,
    AutoModelForSeq2SeqLM
)

from PIL import Image


# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="Smart Vision Caption AI",
    page_icon="🖼️",
    layout="centered"
)


# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>

/* Main background */
.stApp {
    background:
        radial-gradient(circle at 10% 5%, #eee8fa 0%, transparent 35%),
        radial-gradient(circle at 90% 20%, #e5efff 0%, transparent 35%),
        #f8f7f5;
}

/* Main content */
.block-container {
    max-width: 900px;
    padding-top: 2.5rem;
    padding-bottom: 3rem;
}

/* Typography */
html, body, [class*="css"] {
    font-family: 'Segoe UI', sans-serif;
    color: #302c40;
}

h1, h2, h3 {
    color: #302943 !important;
}

p, label, .stMarkdown {
    color: #625d70;
}

/* Hero section */
.hero-title {
    text-align: center;
    font-size: 42px;
    font-weight: 750;
    letter-spacing: -1.5px;
    color: #302943;
    margin-bottom: 8px;
}

.hero-title span {
    color: #8b70bd;
}

.hero-subtitle {
    text-align: center;
    color: #777187;
    font-size: 16px;
    line-height: 1.7;
    margin-bottom: 30px;
}

.hero-tag {
    text-align: center;
    color: #8b70bd;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 3px;
    margin-bottom: 12px;
}

/* Section headings */
.section-heading {
    font-size: 19px;
    font-weight: 700;
    color: #39334c;
    margin-top: 18px;
    margin-bottom: 12px;
}

/* Upload area */
[data-testid="stFileUploader"] {
    background: rgba(255,255,255,0.85);
    border: 1.5px dashed #c9b9e5;
    border-radius: 20px;
    padding: 22px;
    box-shadow: 0 8px 25px rgba(95,75,130,0.06);
}

[data-testid="stFileUploader"] section {
    background: transparent !important;
}

[data-testid="stFileUploader"] button {
    background: #eee8f8 !important;
    color: #302943 !important;
    border: 1px solid #d8c9ed !important;
    border-radius: 9px !important;
    font-weight: 700 !important;
}

/* Image preview */
[data-testid="stImage"] {
    background: white;
    padding: 10px;
    border-radius: 18px;
    border: 1px solid #ebe5f2;
    box-shadow: 0 10px 30px rgba(70,55,100,0.08);
}

/* All buttons: dark readable text */
.stButton > button,
.stDownloadButton > button {
    color: #302943 !important;
    font-weight: 700 !important;
    border-radius: 13px !important;
    transition: all 0.25s ease;
}

/* Generate and clear buttons */
.stButton > button {
    width: 100%;
    min-height: 52px;
    background: linear-gradient(110deg, #d9c8f0, #c9dcf8) !important;
    border: 1px solid #b9a7d8 !important;
    font-size: 16px;
    box-shadow: 0 6px 16px rgba(130,105,185,0.12);
}

.stButton > button:hover {
    background: linear-gradient(110deg, #cbb5e9, #b6cef2) !important;
    border: 1px solid #a48acb !important;
    transform: translateY(-2px);
    color: #211b30 !important;
}

/* Download button */
.stDownloadButton > button {
    width: 100%;
    min-height: 49px;
    background: linear-gradient(110deg, #e7dcf6, #dce8fa) !important;
    border: 1px solid #c5b4e0 !important;
    font-size: 15px;
}

.stDownloadButton > button:hover {
    background: linear-gradient(110deg, #d8c8ef, #cbdcf5) !important;
    border: 1px solid #aa95ce !important;
    color: #211b30 !important;
}

/* Caption style selector */
div[data-testid="stSelectbox"] > div > div {
    background: #ffffff !important;
    color: #302943 !important;
    border: 1px solid #d9cbea !important;
    border-radius: 12px !important;
}

div[data-testid="stSelectbox"] * {
    color: #302943 !important;
}

/* Caption result */
.caption-box {
    background: linear-gradient(135deg, #ffffff, #f7f3fc);
    padding: 25px 28px;
    border-radius: 18px;
    border: 1px solid #e7def2;
    margin-top: 12px;
    color: #383149;
    font-size: 19px;
    line-height: 1.8;
    box-shadow: 0 9px 28px rgba(83,65,115,0.07);
}

.caption-label {
    color: #8065a9;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 2px;
    margin-bottom: 10px;
}

/* Metrics */
[data-testid="stMetric"] {
    background: white;
    padding: 15px;
    border-radius: 14px;
    border: 1px solid #ece5f3;
    box-shadow: 0 5px 16px rgba(70,55,100,0.05);
}

[data-testid="stMetricLabel"] {
    color: #777087 !important;
}

/* History */
.history-item {
    background: rgba(255,255,255,0.9);
    border: 1px solid #ece5f2;
    border-radius: 12px;
    padding: 14px 17px;
    margin-bottom: 10px;
    color: #39334c;
    font-size: 14px;
    line-height: 1.6;
}

/* Divider */
hr {
    border-color: #e8e1ef !important;
    margin-top: 28px;
    margin-bottom: 28px;
}

/* Footer */
.footer {
    text-align: center;
    color: #898294;
    font-size: 12px;
    padding: 15px 0;
}

/* Alerts */
.stAlert {
    border-radius: 12px;
}

/* Hide Streamlit branding */
#MainMenu {
    visibility: hidden;
}

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# ---------------- SESSION STATE ----------------

if "history" not in st.session_state:
    st.session_state.history = []

if "current_caption" not in st.session_state:
    st.session_state.current_caption = None

if "last_caption_key" not in st.session_state:
    st.session_state.last_caption_key = None


# ---------------- HERO SECTION ----------------

st.markdown("""
<div class="hero-tag">INTELLIGENCE MEETS IMAGINATION</div>

<div class="hero-title">
    Smart Vision <span>Caption AI</span>
</div>

<div class="hero-subtitle">
    Every picture tells a story.<br>
    Let artificial intelligence find the words.
</div>
""", unsafe_allow_html=True)


# ---------------- IMAGE CAPTION MODEL ----------------

@st.cache_resource
def load_model():

    model_name = "microsoft/git-base"

    processor = AutoProcessor.from_pretrained(model_name)

    model = AutoModelForCausalLM.from_pretrained(model_name)

    model.eval()

    return processor, model


# ---------------- STYLE REWRITING MODEL ----------------

@st.cache_resource
def load_rewriter():

    model_name = "google/flan-t5-small"

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

    model.eval()

    return tokenizer, model


# ---------------- CAPTION GENERATION ----------------

def generate_caption(image, processor, model):

    inputs = processor(
        images=image,
        return_tensors="pt"
    )

    with torch.no_grad():

        generated_ids = model.generate(
            pixel_values=inputs.pixel_values,
            max_length=50,
            num_beams=4,
            no_repeat_ngram_size=3,
            repetition_penalty=1.2,
            early_stopping=True
        )

    caption = processor.batch_decode(
        generated_ids,
        skip_special_tokens=True
    )[0]

    caption = caption.strip()

    if caption:
        caption = caption[0].upper() + caption[1:]

    caption = re.sub(
        r'([.!?]\s+)([a-z])',
        lambda match: match.group(1) + match.group(2).upper(),
        caption
    )

    return caption


# ---------------- CAPTION STYLE REWRITING ----------------

def rewrite_caption(caption, style):

    if style == "Original":
        return caption

    style_instructions = {

        "Classy":
        "Rewrite elegantly with sophisticated and graceful language.",

        "Romantic":
        "Rewrite in a warm, romantic and poetic tone.",

        "Cinematic":
        "Rewrite like a beautiful cinematic scene with expressive storytelling.",

        "Professional":
        "Rewrite in a formal, polished and descriptive tone.",

        "Creative":
        "Rewrite creatively using imaginative but natural language.",

        "Simple":
        "Rewrite in simple, clear and natural language."
    }

    tokenizer, model = load_rewriter()

    prompt = (
        f"{style_instructions[style]} "
        "Preserve the original meaning and factual details. "
        "Do not invent objects, people, actions or settings. "
        "Return only one caption. "
        f"Original caption: {caption}"
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=256
    )

    with torch.no_grad():

        outputs = model.generate(
            **inputs,
            max_new_tokens=70,
            num_beams=4,
            repetition_penalty=1.5
        )

    result = tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    ).strip()

    if result:
        result = result[0].upper() + result[1:]

    return result if result else caption


# ---------------- IMAGE UPLOAD ----------------

st.markdown(
    '<div class="section-heading">✦ Upload your photograph</div>',
    unsafe_allow_html=True
)

uploaded_file = st.file_uploader(
    "Choose an image to begin",
    type=["jpg", "jpeg", "png"],
    label_visibility="collapsed"
)


# ---------------- IMAGE PREVIEW ----------------

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.markdown(
        '<div class="section-heading">Your image preview</div>',
        unsafe_allow_html=True
    )

    st.image(
        image,
        use_container_width=True
    )

    st.caption(
        f"Image dimensions: {image.width} × {image.height} pixels"
    )

    st.write("")


    # ---------------- CAPTION STYLE SELECTOR ----------------

    st.markdown(
        '<div class="section-heading">✦ Choose your caption style</div>',
        unsafe_allow_html=True
    )

    caption_style = st.selectbox(
        "Select a style",
        [
            "Original",
            "Classy",
            "Romantic",
            "Cinematic",
            "Professional",
            "Creative",
            "Simple"
        ],
        label_visibility="collapsed"
    )

    st.write("")

    # ---------------- GENERATE BUTTON ----------------

    if st.button("✦  Generate Caption", use_container_width=True):

        try:

            with st.spinner("Discovering the story behind your image..."):

                processor, model = load_model()

                original_caption = generate_caption(
                    image,
                    processor,
                    model
                )

                caption = rewrite_caption(
                    original_caption,
                    caption_style
                )

            if not caption:

                st.warning(
                    "No caption was generated. Please try another image."
                )

            else:

                st.session_state.current_caption = caption

                st.session_state.last_caption_key = (
                    uploaded_file.name,
                    caption_style
                )

                st.session_state.history.append(
                    f"{caption_style}: {caption}"
                )

        except Exception as e:

            st.error(
                f"Caption generation failed: {str(e)}"
            )


# ---------------- DISPLAY GENERATED CAPTION ----------------

if st.session_state.current_caption:

    caption = st.session_state.current_caption

    st.markdown("---")

    st.markdown(
        '<div class="section-heading">✦ Your image, expressed in words</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        f"""
        <div class="caption-box">
            <div class="caption-label">
                AI GENERATED CAPTION
            </div>
            {caption}
        </div>
        """,
        unsafe_allow_html=True
    )

    st.write("")

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "Words",
            len(caption.split())
        )

    with col2:

        st.metric(
            "Characters",
            len(caption)
        )

    st.write("")

    st.download_button(
        "↓  Download Caption",
        data=caption,
        file_name="smart_vision_caption.txt",
        mime="text/plain",
        use_container_width=True
    )


# ---------------- CAPTION HISTORY ----------------

st.markdown("---")

st.markdown(
    '<div class="section-heading">◷ Caption History</div>',
    unsafe_allow_html=True
)

if st.session_state.history:

    for i, item in enumerate(
        reversed(st.session_state.history),
        start=1
    ):

        st.markdown(
            f"""
            <div class="history-item">
                <b style="color:#8065a9;">{i:02d}</b>
                &nbsp;&nbsp; {item}
            </div>
            """,
            unsafe_allow_html=True
        )

    if st.button("Clear Caption History"):

        st.session_state.history = []

        st.session_state.current_caption = None

        st.rerun()

else:

    st.info("Your generated captions will appear here.")


# ---------------- FOOTER ----------------

st.markdown("""
<hr>

<div class="footer">
    SMART VISION CAPTION AI
    <br>
    Powered by Microsoft GIT · FLAN-T5 · PyTorch · Hugging Face
    <br><br>
    Turning pixels into words.
</div>
""", unsafe_allow_html=True)
