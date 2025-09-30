import streamlit as st
import re
from google import genai
from google.genai import types
from PIL import Image
from io import BytesIO
from config import GEMINI_API_KEY

# Initialize the Gemini API client
client = genai.Client(api_key=GEMINI_API_KEY)

def is_prompt_safe(prompt: str) -> bool:
    forbidden_keywords = [
        "violence", "hate speech", "adult content", "self-harm", 
        "illegal activities", "drugs", "terrorism", "extremism", "discrimination"
    ]
    pattern = re.compile("|".join(forbidden_keywords), re.IGNORECASE)
    return not bool(pattern.search(prompt))

def generate_image(prompt: str):
    if not is_prompt_safe(prompt):
        return None, "The prompt contains unsafe content. Please modify your prompt."

    try:
        model = "gemini-2.0-flash-preview-image-generation"

        contents = [
            types.content(
                role="user",
                parts=[
                    types.text_content(text=prompt),
                ],
            ),
        ]
        generate_content_config = types.GenerateContentConfig(
            response_modalities=["IMAGE", "TEXT"],
            response_mime_type="text/plain",
        )

        for chunk in client.generate_content_stream(
            model=model,
            contents=contents,
            config=generate_content_config,
        ):
            if (
                chunk.candidates is None
                or chunk.candidates[0].content is None
                or chunk.candidates[0].content.image is None
            ):
                continue

            if (chunk.candidates[0].content.parts[0].inline_data and
                chunk.candidates[0].content.parts[0].inline_data.data):

                inline_data = chunk.candidates[0].content.parts[0].inline_data
                data_buffer = inline_data.data

                image = Image.open(BytesIO(data_buffer))
                return image, None
            
        return None, "Failed to generate image."

    except Exception as e:
        return None, f"An error occurred: {str(e)}"

def main():
    st.set_page_config(page_title="Safe AI Image Generator", layout="centered")
    st.title("Safe AI Image Generator")
    st.write(
        "Enter a description to generate an image. "
        "Examples: 'A serene landscape with mountains and a river', "
        "'A futuristic cityscape at sunset', 'A cute puppy playing in a park'"
    )

    st.info("This app uses Gemini 2.0 Flash preview for image generation with streaming response.")

    with st.form(key='image_gen_form'):
        prompt = st.text_area(
            "Image Description:",
            height=120,
            placeholder="Describe the image you want to generate... Be specific!",
        )
        submit = st.form_submit_button("Generate Image")
    
    if submit:
        if not prompt.strip():
            st.warning("Please enter an image description.")
        else:
            with st.spinner("Generating image... This may take a few moments."):
                image, error = generate_image(prompt.strip())

            if error:
                st.error(error)
            elif image:
                st.image(image, caption="Generated Image", use_container_width=True)
                st.session_state.generated_image = image
            else:
                st.error("Failed to generate image. Please try again with a different prompt.")
    
    if 'generated_image' in st.session_state and st.session_state.generated_image:
        buf = BytesIO()
        st.session_state.generated_image.save(buf, format='PNG')
        byte_im = buf.getvalue()

        st.download_button(
            label="⬇️ Download Generated Image",
            data=byte_im,
            file_name="ai_generated_image.png",
            mime="image/png",
            help="Click to download the generated image"
        )

if __name__ == "__main__":
    main()
