import streamlit as st
import fitz
from transformers import pipeline


st.set_page_config(page_title="PDF summarizer",layout="wide")
st.title("📄 PDF summarizer")

uploaded_pdf = st.file_uploader("upload your PDF",type="pdf")

def extract_text_from_pdf(uploaded_pdf):
    text=""
    with fitz.open(stream=uploaded_pdf.read(),filetype="pdf") as doc:
        for page in doc:
            text+=page.get_text()
    return text
summarizer = pipeline("summarization", model="facebook/bart-large-cnn")


if uploaded_pdf is not None:
    with st.spinner("Extracting text..."):
       full_text= extract_text_from_pdf(uploaded_pdf)
       if len(full_text)<100:
           st.warning("Text is too short to summarize")
       else:
           with st.spinner("summarizing..."):
              chunks=[full_text[i:i+1000] for i in range (0,len(full_text),1000)]
              summary=""

              for chunk in chunks:
                  result=summarizer(chunk, max_length=150, min_length=30, do_sample=False)
                  summary+= result[0]['summary_text'] + "\n\n"

    st.subheader("📄 summary:")
    st.text_area("Summary Output",summary, height=300)

    