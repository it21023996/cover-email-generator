import streamlit as st
import base64
from langchain_community.document_loaders import WebBaseLoader

from chains import Chain
from portfolio import Portfolio
from utils import clean_text


def get_base64_image(image_path):
    with open(image_path, "rb") as f:
        data = f.read()
    return base64.b64encode(data).decode()

# Set background
image_path = "app/resource/email.jpg"
base64_img = get_base64_image(image_path)

st.markdown(
    f"""
    <style>
    .stApp {{
        background-image: url("data:image/jpg;base64,{base64_img}");
        background-size: cover;
        background-repeat: no-repeat;
        background-attachment: fixed;
    }}
    </style>
    """,
    unsafe_allow_html=True
)



def create_streamlit_app(llm, portfolio, clean_text_func):
    st.title("📧 Cover Email Generator")
    url_input = st.text_input("Enter a URL:")
    submit_button = st.button("Submit")

    if submit_button:
        try:
            # Load and clean webpage content
            loader = WebBaseLoader([url_input])
            pages = loader.load()
            if not pages:
                st.error("No content loaded from the URL.")
                return

            data = clean_text_func(pages[0].page_content)

            # Load portfolio into Chroma
            portfolio.load_portfolio()

            # Extract jobs
            jobs = llm.extract_jobs(data)
            if not jobs:
                st.warning("No jobs extracted from the page.")
                return

            for job in jobs:
                # Ensure skills is a list
                skills = job.get('skills', [])
                links = portfolio.query_links(skills)

                # Generate email
                email = llm.write_email(job, links)
                st.code(email, language='markdown')

        except Exception as e:
            st.error(f"An Error Occurred: {e}")


if __name__ == "__main__":
    chain = Chain()
    portfolio = Portfolio()

    st.set_page_config(layout="wide", page_title="Cover Email Generator", page_icon="📧")
    create_streamlit_app(chain, portfolio, clean_text)
