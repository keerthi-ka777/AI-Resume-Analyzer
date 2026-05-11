# AI-Resume-Analyzer
import streamlit as st
from PyPDF2 import PdfReader
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="AI Resume Analyzer")

st.title("📄 AI Resume Analyzer")

uploaded_file = st.file_uploader("Upload Resume PDF", type="pdf")

job_description = st.text_area("Paste Job Description")

skills_list = [
    "Python",
    "Java",
    "HTML",
    "CSS",
    "JavaScript",
    "Machine Learning",
    "SQL",
    "GitHub",
    "Communication"
]

def extract_text(pdf_file):
    text = ""
    reader = PdfReader(pdf_file)

    for page in reader.pages:
        extracted = page.extract_text()

        if extracted:
            text += extracted

    return text

def extract_skills(text):
    found = []

    for skill in skills_list:
        if skill.lower() in text.lower():
            found.append(skill)

    return found

def calculate_score(resume, jd):

    documents = [resume, jd]

    matrix = CountVectorizer().fit_transform(documents)

    similarity = cosine_similarity(matrix)

    score = similarity[0][1] * 100

    return round(score, 2)

if uploaded_file is not None:

    resume_text = extract_text(uploaded_file)

    st.subheader("Resume Text")

    st.write(resume_text)

    skills = extract_skills(resume_text)

    st.subheader("Skills Found")

    for skill in skills:
        st.success(skill)

    if job_description:

        score = calculate_score(
            resume_text,
            job_description
        )

        st.subheader("ATS Score")

        st.progress(int(score))

        st.metric("Resume Score", f"{score}%")

        if score > 75:
            st.success("Excellent Resume Match")

        elif score > 50:
            st.warning("Good Resume But Can Improve")

        else:
            st.error("Low ATS Match")
