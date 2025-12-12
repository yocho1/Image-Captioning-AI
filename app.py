"""
What's in This Picture? Detective

A Gradio web app that uses the BLIP model (Salesforce/blip-image-captioning-base)
from Hugging Face Transformers to generate captions for images uploaded by users
or provided via URL.

Requirements:
- transformers
- torch
- gradio
- Pillow
- requests

Run:
    python app.py
"""

from __future__ import annotations

import io
import sys
from typing import Optional

import requests
from PIL import Image

import torch
from transformers import BlipForConditionalGeneration, BlipProcessor
import gradio as gr


MODEL_ID = "Salesforce/blip-image-captioning-base"

def get_device() -> torch.device:
    """Select the best available device (CUDA if available, else CPU)."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


device = get_device()

# Lazy-load singletons at module import so the UI is responsive after startup.
# Model weights will download on first run and may take a couple minutes.
print(f"Loading BLIP model '{MODEL_ID}' on {device}…", flush=True)
processor = BlipProcessor.from_pretrained(MODEL_ID)
model = BlipForConditionalGeneration.from_pretrained(MODEL_ID).to(device)
model.eval()
print("Model loaded.", flush=True)


def _ensure_pil_image(img: Image.Image | None) -> Image.Image:
    """Validate and normalize a PIL Image (convert to RGB).

    Raises:
        ValueError: if `img` is None.
    """
    if img is None:
        raise ValueError("Please provide an image to caption.")
    # Normalize mode for BLIP (expects RGB)
    if img.mode != "RGB":
        img = img.convert("RGB")
    return img


def generate_caption_from_image(image: Optional[Image.Image], max_new_tokens: int = 30) -> str:
    """Generate a caption from a PIL Image using BLIP.

    Args:
        image: A PIL Image (may be None if not provided by UI).
        max_new_tokens: Maximum tokens to generate for the caption.

    Returns:
        The generated caption as a string, or a friendly error message.
    """
    try:
        pil_image = _ensure_pil_image(image)

        inputs = processor(images=pil_image, return_tensors="pt").to(device)
        with torch.inference_mode():
            output_ids = model.generate(**inputs, max_new_tokens=max_new_tokens)
        caption = processor.batch_decode(output_ids, skip_special_tokens=True)[0].strip()
        # Basic polishing
        return caption.capitalize().rstrip(".") + "."
    except ValueError as ve:
        return f"Input error: {ve}"
    except torch.cuda.OutOfMemoryError:
        return "Ran out of GPU memory. Try a smaller image or use CPU."
    except Exception as e:  # noqa: BLE001
        return f"Unexpected error while generating caption: {e}"


def load_image_from_url(url: str, timeout_sec: float = 12.0) -> Image.Image:
    """Fetch an image from a URL and return it as a PIL Image.

    Args:
        url: Direct or indirect image URL.
        timeout_sec: HTTP timeout in seconds.

    Raises:
        ValueError: For invalid URL/content issues.
        requests.RequestException: For network/HTTP-level errors.
    """
    if not url or not isinstance(url, str) or url.strip() == "":
        raise ValueError("Please provide a non-empty image URL.")

    try:
        resp = requests.get(url.strip(), timeout=timeout_sec)
        resp.raise_for_status()
    except requests.RequestException as re:
        # Bubble up; the caller will shape the message for the UI
        raise re

    # Attempt to parse as image regardless of content-type; provide good error
    try:
        img = Image.open(io.BytesIO(resp.content))
        img.load()  # Validate and read the image
    except Exception as e:  # noqa: BLE001
        raise ValueError("The provided URL did not return a valid image.") from e

    if img.mode != "RGB":
        img = img.convert("RGB")
    return img


def generate_caption_from_url(url: str, max_new_tokens: int = 30) -> str:
    """Generate a caption from an image URL.

    Returns a friendly error string on failure.
    """
    try:
        img = load_image_from_url(url)
        return generate_caption_from_image(img, max_new_tokens=max_new_tokens)
    except requests.Timeout:
        return "Request timed out fetching the image URL. Please try again."
    except requests.HTTPError as he:
        return f"HTTP error fetching the image: {he}"
    except requests.RequestException as re:
        return f"Network error fetching the image: {re}"
    except ValueError as ve:
        return f"Input error: {ve}"
    except Exception as e:  # noqa: BLE001
        return f"Unexpected error processing the URL: {e}"


# --- Gradio Interface ---
TITLE = "What's in This Picture? Detective 🕵️‍♂️"
DESCRIPTION = (
    "Upload an image or paste an image URL, then click Generate Caption. "
    "This app uses the BLIP model to produce a concise, meaningful description."
)
FOOTER = (
    "Tip: The first run will download model weights (~GBs). "
    "Captions are generated locally on your machine."
)

SAMPLE_URLS = [
    "https://upload.wikimedia.org/wikipedia/commons/3/3a/Cat03.jpg",
    "https://upload.wikimedia.org/wikipedia/commons/9/9a/Pug_600.jpg",
    "https://upload.wikimedia.org/wikipedia/commons/5/54/Golden_Retriever_medium-to-light-coat.jpg",
]


def build_ui() -> gr.Blocks:
    with gr.Blocks(title=TITLE, theme=gr.themes.Soft(primary_hue="indigo", neutral_hue="slate")) as demo:
        gr.Markdown(f"# {TITLE}\n{DESCRIPTION}")

        with gr.Row():
            with gr.Column(scale=2):
                with gr.Tabs():
                    with gr.TabItem("Upload Image"):
                        image_input = gr.Image(
                            label="Image",
                            type="pil",
                            sources=["upload", "clipboard"],
                            height=380,
                        )
                        gen_btn_img = gr.Button("Generate Caption", variant="primary")

                    with gr.TabItem("From URL"):
                        url_input = gr.Textbox(
                            label="Image URL",
                            placeholder="https://example.com/path/to/image.jpg",
                        )
                        with gr.Row():
                            gen_btn_url = gr.Button("Generate Caption", variant="primary")
                            examples = gr.Dataset(
                                components=[url_input],
                                samples=[[u] for u in SAMPLE_URLS],
                                label="Sample URLs",
                            )

            with gr.Column(scale=1):
                caption_box = gr.Textbox(label="Caption", lines=6)
                clear_btn = gr.Button("Clear")
                gr.Markdown(f"<sub>{FOOTER}</sub>")

        # Wiring
        gen_btn_img.click(fn=generate_caption_from_image, inputs=image_input, outputs=caption_box)
        gen_btn_url.click(fn=generate_caption_from_url, inputs=url_input, outputs=caption_box)
        examples.click(lambda x: x, inputs=examples, outputs=url_input)

        clear_btn.click(lambda: (None, ""), inputs=None, outputs=[image_input, caption_box])

    return demo


demo = build_ui()


if __name__ == "__main__":
    # Share=False keeps the app local. Set share=True if you want a sharable URL.
    demo.launch(server_name="127.0.0.1", server_port=7860, share=False)
