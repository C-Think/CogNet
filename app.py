# SECTION 1: IMPORTS
import os
import json
import re
import hashlib
import requests
import textwrap
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.backends.backend_pdf import PdfPages
from io import BytesIO
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field
from PIL import Image

import streamlit as st
from langchain_openai import ChatOpenAI
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from ddgs import DDGS
from tenacity import retry, stop_after_attempt, wait_exponential

import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import KFold
from econml.dml import LinearDML, CausalForestDML
from econml.score import RScorer
from cognet_graphrag import GraphRAGManager, GraphRAGError


# SECTION 2: API KEY & MODEL CONFIG
API_KEY_FILE = ".api_key"
CACHE_DIR = "./cache/"
os.makedirs(CACHE_DIR, exist_ok=True)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOGO_PATH = os.path.join(BASE_DIR, "CognetAdvisor.png")
if not os.path.exists(LOGO_PATH):
    LOGO_PATH = None

DEFAULT_MODEL = "gpt-6-luna"
GRAPHRAG_PRIMARY_MODEL = "gpt-6-luna"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
MODEL_NAME = os.environ.get("OPENAI_MODEL", DEFAULT_MODEL)
LOCAL_EMBEDDING_MODEL = os.environ.get(
    "LOCAL_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)


def load_api_key():
    try:
        if "OPENAI_API_KEY" in st.secrets:
            return st.secrets["OPENAI_API_KEY"]
    except Exception:
        pass
    key = os.environ.get("OPENAI_API_KEY")
    if key:
        return key
    if os.path.exists(API_KEY_FILE):
        with open(API_KEY_FILE, "r") as f:
            return f.read().strip()
    return None


def save_api_key(key: str):
    with open(API_KEY_FILE, "w") as f:
        f.write(key.strip())


def clear_api_key():
    if os.path.exists(API_KEY_FILE):
        os.remove(API_KEY_FILE)
    if "OPENAI_API_KEY" in os.environ:
        del os.environ["OPENAI_API_KEY"]


def get_model_name():
    """Return the single approved CogNet primary model.

    OPENAI_MODEL is intentionally not allowed to override the deployment model:
    older deployments had a separate GraphRAG default that silently selected
    gpt-4.1-mini. Keeping one immutable identifier prevents model drift.
    """
    configured = _get_secret_or_env("OPENAI_MODEL")
    if configured and str(configured).strip() != DEFAULT_MODEL:
        # Do not print credentials or any secret values; the model identifier is safe.
        try:
            st.session_state.setdefault("rag_log", []).append(
                f"[Model Guard] Ignoring OPENAI_MODEL override '{str(configured).strip()}'; "
                f"CogNet primary is locked to {DEFAULT_MODEL}."
            )
        except Exception:
            pass
    return DEFAULT_MODEL


def _get_secret_or_env(name: str, default=None):
    try:
        if name in st.secrets:
            value = st.secrets[name]
            if value:
                return str(value)
    except Exception:
        pass
    return os.environ.get(name, default)


def build_llm():
    """
    Configure GPT-6 Luna as the primary chat model and Groq as an automatic
    runtime fallback. No custom temperature is sent to GPT-6 Luna.

    The returned LangChain RunnableWithFallbacks retries the same invocation
    through Groq only when the primary invocation raises an exception.
    """
    primary = get_model_name() or DEFAULT_MODEL
    openai_key = load_api_key()
    if not openai_key:
        raise RuntimeError(
            "OPENAI_API_KEY is missing. Configure it in Streamlit Secrets "
            "or enter it in the sidebar. GPT-6 Luna is the required primary model."
        )

    primary_client = ChatOpenAI(model=primary, api_key=openai_key)
    groq_key = _get_secret_or_env("GROQ_API_KEY")
    groq_model = _get_secret_or_env("GROQ_MODEL", DEFAULT_GROQ_MODEL)

    if groq_key:
        fallback_client = ChatGroq(model=groq_model, api_key=groq_key)
        llm = primary_client.with_fallbacks(
            [fallback_client], exceptions_to_handle=(Exception,)
        )
        active_label = f"{primary} (primary) → {groq_model} via Groq (fallback)"
    else:
        llm = primary_client
        active_label = f"{primary} (primary; Groq fallback not configured)"
        try:
            st.warning(
                "GROQ_API_KEY is not configured. GPT-6 Luna remains active, "
                "but automatic Groq fallback is disabled until you add the key "
                "to Streamlit Secrets."
            )
        except Exception:
            pass

    return llm, active_label


def _prompt_guard_key():
    return _get_secret_or_env("GROQ_API_KEY")


def _prompt_guard_score_is_malicious(score: float, threshold: float = 0.5) -> bool:
    """Return whether Prompt Guard's malicious-probability score crosses threshold."""
    try:
        score = float(score)
        threshold = float(threshold)
    except (TypeError, ValueError):
        raise ValueError("Prompt Guard score and threshold must be numeric.")
    if not 0.0 <= score <= 1.0:
        raise ValueError("Prompt Guard score must be between 0 and 1.")
    if not 0.0 < threshold < 1.0:
        threshold = 0.5
    return score >= threshold


def _split_for_prompt_guard(text: str, max_chars: int = 700):
    """Conservatively split untrusted text below Prompt Guard's 512-token limit."""
    text = str(text or "").strip()
    if not text:
        return []
    chunks, remaining = [], text
    while remaining:
        if len(remaining) <= max_chars:
            chunks.append(remaining)
            break
        cut = remaining.rfind(" ", 0, max_chars)
        if cut < max_chars // 2:
            cut = max_chars
        chunks.append(remaining[:cut].strip())
        remaining = remaining[cut:].strip()
    return chunks


@st.cache_data(ttl=3600, show_spinner=False)
def prompt_guard_classify(text: str):
    """Classify untrusted text through Groq's Prompt Guard 2 endpoint.

    Returns (status, detail), where status is BENIGN, MALICIOUS, or UNAVAILABLE.
    Prompt Guard is a binary classifier, not a reasoning model.
    """
    api_key = _prompt_guard_key()
    if not api_key:
        return "UNAVAILABLE", "GROQ_API_KEY is not configured."
    pieces = _split_for_prompt_guard(text)
    if not pieces:
        return "BENIGN", "No text to scan."

    endpoint = "https://api.groq.com/openai/v1/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    for index, piece in enumerate(pieces, start=1):
        payload = {
            "model": _get_secret_or_env("PROMPT_GUARD_MODEL", "meta-llama/llama-prompt-guard-2-86m"),
            "messages": [{"role": "user", "content": piece}],
            "max_tokens": 16,
        }
        try:
            response = requests.post(endpoint, headers=headers, json=payload, timeout=25)
            response.raise_for_status()
            result = response.json()["choices"][0]["message"]["content"].strip().upper()
        except Exception as exc:
            return "UNAVAILABLE", f"Prompt Guard request failed: {type(exc).__name__}: {str(exc)[:220]}"

        # Groq's hosted Prompt Guard endpoint can return a numeric jailbreak
        # probability rather than the literal labels used by local Transformers.
        # Interpret values in [0, 1] as the malicious/jailbreak probability.
        if "MALICIOUS" in result:
            return "MALICIOUS", f"Prompt Guard classified segment {index}/{len(pieces)} as MALICIOUS."
        if "BENIGN" in result:
            continue
        try:
            score = float(result)
        except (TypeError, ValueError):
            return "UNAVAILABLE", f"Prompt Guard returned an unsupported response: {result[:100]}"
        if not 0.0 <= score <= 1.0:
            return "UNAVAILABLE", f"Prompt Guard returned a score outside [0, 1]: {score}"
        threshold_raw = _get_secret_or_env("PROMPT_GUARD_MALICIOUS_THRESHOLD", "0.5")
        try:
            threshold = float(threshold_raw)
        except (TypeError, ValueError):
            threshold = 0.5
        if not 0.0 < threshold < 1.0:
            threshold = 0.5
        if _prompt_guard_score_is_malicious(score, threshold):
            return "MALICIOUS", (
                f"Prompt Guard detected a malicious instruction in segment "
                f"{index}/{len(pieces)} (score={score:.6f}, threshold={threshold:.3f})."
            )
    return "BENIGN", f"Prompt Guard screened {len(pieces)} segment(s); all scores were below the malicious threshold."


def prompt_guard_filter_passages(passages, evidence):
    """Screen combined retrieved curriculum text before LLM prompting.

    If malicious instructions are found, none of the retrieved passage bundle is
    sent to the topic-extraction LLM. This avoids making many API calls and keeps
    the security decision conservative.
    """
    passages = list(passages or [])
    if not passages:
        return passages
    combined = "\n\n[CURRICULUM PASSAGE]\n".join(
        item.get("text", "") if isinstance(item, dict) else str(item)
        for item in passages
    )
    status, detail = prompt_guard_classify(combined)
    if status == "MALICIOUS":
        evidence.setdefault("prompt_guard_rejections", []).append(detail)
        return []
    if status == "UNAVAILABLE":
        evidence.setdefault("prompt_guard_warnings", []).append(detail)
        # Fail open on classifier outages to avoid silently discarding valid curriculum.
    else:
        evidence.setdefault("prompt_guard_scans", []).append(detail)
    return passages


def build_embeddings():
    """Create local embeddings for Chroma without consuming OpenAI credits."""
    try:
        return HuggingFaceEmbeddings(
            model_name=LOCAL_EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
    except Exception as exc:
        raise RuntimeError(
            "Could not initialize local Sentence Transformers embeddings "
            f"('{LOCAL_EMBEDDING_MODEL}'): {type(exc).__name__}: {exc}"
        ) from exc


def check_password() -> bool:
    try:
        stored = st.secrets["APP_PASSWORD"] if "APP_PASSWORD" in st.secrets else None
    except Exception:
        stored = None
    if not stored:
        stored = os.environ.get("APP_PASSWORD", None)
    if not stored:
        return True

    def enter():
        if st.session_state.get("password", "") == stored:
            st.session_state["password_correct"] = True
            if "password" in st.session_state:
                del st.session_state["password"]
        else:
            st.session_state["password_correct"] = False

    if "password_correct" not in st.session_state:
        st.text_input("🔒 Enter Access Password", type="password",
                      on_change=enter, key="password")
        return False
    elif not st.session_state["password_correct"]:
        st.text_input("🔒 Enter Access Password", type="password",
                      on_change=enter, key="password")
        st.error("😕 Password incorrect")
        return False
    return True


# SECTION 2.5: SOURCE DETECTION
def get_country_domains(country: str) -> List[str]:
    m = {
        "Pakistan": ['.pk', '.edu.pk'], "USA": ['.us', '.edu'], "UK": ['.uk', '.ac.uk'],
        "Canada": ['.ca'], "Australia": ['.au', '.edu.au'], "India": ['.in', '.ac.in'],
        "Germany": ['.de'], "France": ['.fr'], "China": ['.cn', '.edu.cn'],
        "Japan": ['.jp', '.ac.jp'], "South Korea": ['.kr', '.ac.kr'],
        "Singapore": ['.sg', '.edu.sg'], "Malaysia": ['.my', '.edu.my'],
        "UAE": ['.ae', '.ac.ae'], "Saudi Arabia": ['.sa', '.edu.sa'],
        "Egypt": ['.eg', '.edu.eg'], "South Africa": ['.za', '.ac.za'],
        "Brazil": ['.br', '.edu.br'], "Mexico": ['.mx', '.edu.mx'],
        "Italy": ['.it'], "Spain": ['.es'], "Netherlands": ['.nl'],
        "Sweden": ['.se'], "Norway": ['.no'], "Russia": ['.ru'], "Other": []
    }
    return m.get(country, [])


def clean_source_url(url: str) -> str:
    if not url:
        return ""
    for p in ["Scraped from ", "Scraped from: ", "Scraped from - "]:
        if url.startswith(p):
            return url[len(p):].strip()
    return url.strip()


def detect_course_source(source_url: str, student_country: str,
                          student_university: str = None) -> Tuple[str, str]:
    if not source_url or source_url in ['Unknown',
                                         'Semantic estimation (no content found)',
                                         'Fallback']:
        return "semantic", "Semantic Estimation"
    sl = source_url.lower()
    cds = get_country_domains(student_country)
    uni_match = False
    if student_university:
        for part in student_university.lower().replace(' ', '').split(','):
            if part.strip() and part.strip() in sl:
                uni_match = True
                break
    if uni_match or any(d in sl for d in cds):
        return "regional", f"Regional ({student_country})"
    
    if sl.startswith("http"):
        return "international", "International (Foreign URL)"
        
    return "semantic", "Semantic Estimation"


def get_course_content_comparison(course_name: str, source_type: str, features: Dict) -> Dict:
    c = {
        "regional": {
            "format": "Detailed PDF syllabus",
            "structure": "12-16 weeks of weekly topics",
            "credit_hours": f"{features.get('credit_hours', '3+1')} (theory + lab)"
                if features.get('credit_hours', 'Unknown') != 'Unknown' else "Not specified",
            "lab_component": "1 credit hour lab" if str(features.get('credit_hours', '')).endswith('+1')
                else "No lab specified",
            "assessment": "Midterm, Final, Assignments, Lab Work",
            "textbook": "Specific local textbook references",
            "learning_style": "Structured, sequential, in-depth"
        },
        "international": {
            "format": "Brief HTML description",
            "structure": "4-6 modules (self-paced)",
            "credit_hours": "Not available",
            "lab_component": "Rarely specified",
            "assessment": "Quizzes, Projects",
            "textbook": "General recommendations",
            "learning_style": "Flexible, self-paced, broad overview"
        },
        "semantic": {
            "format": "No syllabus found",
            "structure": "Estimated from course name",
            "credit_hours": "Estimated", "lab_component": "Estimated",
            "assessment": "Estimated", "textbook": "Estimated",
            "learning_style": "Estimated"
        }
    }
    return c.get(source_type, c["semantic"])


def get_learning_resources(course_name: str) -> Dict[str, List[str]]:
    m = {
        "Computer Graphics": {
            "Coursera": ["Computer Graphics - UC San Diego", "Interactive Computer Graphics - Stanford"],
            "Udemy": ["Learn Computer Graphics with OpenGL", "Game Development & Computer Graphics"],
            "MIT OpenCourseWare": ["Computer Graphics (6.837)", "Introduction to Computer Graphics (6.856)"],
            "YouTube": ["The Cherno", "Two Minute Papers"]
        },
        "Artificial Intelligence": {
            "Coursera": ["AI for Everyone - Andrew Ng", "Machine Learning - Stanford"],
            "edX": ["Artificial Intelligence - Columbia", "Machine Learning - MIT"],
            "Udacity": ["Intro to Artificial Intelligence", "Deep Learning Nanodegree"],
            "Kaggle": ["Machine Learning Courses", "Data Science Courses"]
        },
        "Data Science": {
            "Coursera": ["Data Science - Johns Hopkins", "Python for Data Science - IBM"],
            "DataCamp": ["Data Scientist with Python", "Machine Learning Scientist"],
            "Kaggle": ["Intro to Data Science", "Machine Learning Courses"],
            "edX": ["Data Science - Harvard", "Analytics - MIT"]
        },
        "Data Structures & Algorithm": {
            "Coursera": ["Algorithms, Part I - Princeton", "Data Structures and Algorithms - UC San Diego"],
            "edX": ["Data Structures - MIT", "Algorithm Design and Analysis - Penn"],
            "Udemy": ["Master the Coding Interview: Data Structures + Algorithms"],
            "GeeksforGeeks": ["DSA Self Paced"]
        },
        "Theory of Automata": {
            "Coursera": ["Automata Theory - Stanford", "Introduction to Automata - IIT"],
            "edX": ["Automata Theory - MIT", "Formal Languages and Automata - TU Delft"],
            "Neso Academy": ["Theory of Computation Playlist"],
            "YouTube": ["Computer Science Theory - MIT OpenCourseWare"]
        },
        "Introduction to Data Science": {
            "Coursera": ["Data Science Specialization - Johns Hopkins", "Introduction to Data Science - IBM"],
            "edX": ["Data Science Essentials - Microsoft", "Introduction to Data Science - Harvard"],
            "DataCamp": ["Data Scientist with Python", "Data Science Fundamentals"],
            "Kaggle": ["Intro to Data Science"]
        },
        "Software Engineering": {
            "Coursera": ["Software Engineering - University of Alberta", "Software Development Lifecycle"],
            "edX": ["Software Engineering - MIT", "Agile Development - University of Virginia"],
            "Udemy": ["Software Engineering 101", "Agile & Scrum"]
        },
        "Computer Networks": {
            "Coursera": ["Computer Networks - University of Washington", "Network Security - Stanford"],
            "Udemy": ["The Complete Networking Fundamentals Course", "Cisco CCNA"],
            "Cisco Networking Academy": ["CCNA Introduction to Networks", "CCNA Switching"],
            "edX": ["Computer Networking - Georgia Tech", "Network Security - MIT"]
        }
    }
    return m.get(course_name, {
        "Coursera": [f"Search for courses related to {course_name}"],
        "Udemy": [f"Search for courses related to {course_name}"],
        "edX": [f"Search for courses related to {course_name}"]
    })


def get_learning_resources_with_urls(course_name: str) -> Dict[str, List[Tuple[str, str]]]:
    m = {
        "Computer Graphics": {
            "Coursera": [
                ("Computer Graphics - UC San Diego", "https://www.coursera.org/learn/computer-graphics"),
                ("Interactive Computer Graphics - Stanford", "https://www.coursera.org/learn/interactive-computer-graphics")
            ],
            "Udemy": [
                ("Learn Computer Graphics with OpenGL", "https://www.udemy.com/course/learn-computer-graphics-with-opengl/"),
                ("Game Development & Computer Graphics", "https://www.udemy.com/course/game-development-computer-graphics/")
            ],
            "MIT OpenCourseWare": [
                ("Computer Graphics (6.837)", "https://ocw.mit.edu/courses/6-837-computer-graphics-fall-2012/"),
                ("Introduction to Computer Graphics (6.856)", "https://ocw.mit.edu/courses/6-856-introduction-to-computer-graphics-fall-2015/")
            ],
            "YouTube": [
                ("The Cherno", "https://www.youtube.com/user/TheCherno"),
                ("Two Minute Papers", "https://www.youtube.com/user/keeroyz")
            ]
        },
        "Artificial Intelligence": {
            "Coursera": [
                ("AI for Everyone - Andrew Ng", "https://www.coursera.org/learn/ai-for-everyone"),
                ("Machine Learning - Stanford", "https://www.coursera.org/learn/machine-learning")
            ],
            "edX": [
                ("Artificial Intelligence - Columbia", "https://www.edx.org/course/artificial-intelligence-ai"),
                ("Machine Learning - MIT", "https://www.edx.org/course/machine-learning")
            ],
            "Udacity": [
                ("Intro to Artificial Intelligence", "https://www.udacity.com/course/intro-to-artificial-intelligence--cs271"),
                ("Deep Learning Nanodegree", "https://www.udacity.com/course/deep-learning-nanodegree--nd101")
            ],
            "Kaggle": [
                ("Machine Learning Courses", "https://www.kaggle.com/learn"),
                ("Data Science Courses", "https://www.kaggle.com/learn/data-science")
            ]
        },
        "Data Science": {
            "Coursera": [
                ("Data Science - Johns Hopkins", "https://www.coursera.org/specializations/jhu-data-science"),
                ("Python for Data Science - IBM", "https://www.coursera.org/learn/python-for-applied-data-science-ai")
            ],
            "DataCamp": [
                ("Data Scientist with Python", "https://www.datacamp.com/tracks/data-scientist-with-python"),
                ("Machine Learning Scientist", "https://www.datacamp.com/tracks/machine-learning-scientist-with-python")
            ],
            "Kaggle": [
                ("Intro to Data Science", "https://www.kaggle.com/learn/intro-to-data-science"),
                ("Machine Learning Courses", "https://www.kaggle.com/learn")
            ],
            "edX": [
                ("Data Science - Harvard", "https://www.edx.org/professional-certificate/harvardx-data-science"),
                ("Analytics - MIT", "https://www.edx.org/course/data-science-and-analytics")
            ]
        },
        "Data Structures & Algorithm": {
            "Coursera": [
                ("Algorithms, Part I - Princeton", "https://www.coursera.org/learn/algorithms-part1"),
                ("Data Structures and Algorithms - UC San Diego", "https://www.coursera.org/specializations/data-structures-algorithms")
            ],
            "edX": [
                ("Data Structures - MIT", "https://www.edx.org/course/data-structures"),
                ("Algorithm Design and Analysis - Penn", "https://www.edx.org/course/algorithm-design-and-analysis")
            ],
            "Udemy": [
                ("Master the Coding Interview", "https://www.udemy.com/course/master-the-coding-interview-data-structures-algorithms/")
            ],
            "GeeksforGeeks": [
                ("DSA Self Paced", "https://www.geeksforgeeks.org/courses/dsa-self-paced")
            ]
        },
        "Theory of Automata": {
            "Coursera": [
                ("Automata Theory - Stanford", "https://www.coursera.org/learn/automata"),
                ("Introduction to Automata - IIT", "https://www.coursera.org/learn/automata-theory")
            ],
            "edX": [
                ("Automata Theory - MIT", "https://www.edx.org/course/automata-theory"),
                ("Formal Languages and Automata - TU Delft", "https://www.edx.org/course/formal-languages-automata")
            ],
            "Neso Academy": [
                ("Theory of Computation Playlist", "https://www.youtube.com/playlist?list=PLBlnK6fEyqRgp46KUv4ZY69yXmpwKOIev")
            ],
            "YouTube": [
                ("MIT OpenCourseWare", "https://www.youtube.com/playlist?list=PLUl4u3cNGP60_UYpFj6C3tN0N_Tn2dAL6")
            ]
        },
        "Introduction to Data Science": {
            "Coursera": [
                ("Data Science Specialization - Johns Hopkins", "https://www.coursera.org/specializations/jhu-data-science"),
                ("Introduction to Data Science - IBM", "https://www.coursera.org/learn/what-is-data-science")
            ],
            "edX": [
                ("Data Science Essentials - Microsoft", "https://www.edx.org/course/data-science-essentials"),
                ("Introduction to Data Science - Harvard", "https://www.edx.org/course/data-science-introduction")
            ],
            "DataCamp": [
                ("Data Scientist with Python", "https://www.datacamp.com/tracks/data-scientist-with-python"),
                ("Data Science Fundamentals", "https://www.datacamp.com/courses/intro-to-data-science")
            ],
            "Kaggle": [
                ("Intro to Data Science", "https://www.kaggle.com/learn/intro-to-data-science")
            ]
        },
        "Computer Networks": {
            "Coursera": [
                ("Computer Networks - UW", "https://www.coursera.org/learn/computer-networking"),
                ("Network Security - Stanford", "https://www.coursera.org/learn/network-security")
            ],
            "Udemy": [
                ("Complete Networking Fundamentals", "https://www.udemy.com/course/complete-networking-fundamentals-course/"),
                ("Cisco CCNA", "https://www.udemy.com/course/ccna-200-301/")
            ],
            "Cisco Networking Academy": [
                ("CCNA Introduction to Networks", "https://www.netacad.com/courses/ccna-introduction-networks"),
                ("CCNA Switching", "https://www.netacad.com/courses/ccna-switching-routing-wireless-essentials")
            ],
            "edX": [
                ("Computer Networking - Georgia Tech", "https://www.edx.org/course/computer-networking"),
                ("Network Security - MIT", "https://www.edx.org/course/network-security")
            ]
        }
    }
    if course_name not in m:
        return {
            "Coursera": [(f"Search for {course_name}", f"https://www.coursera.org/search?query={course_name.replace(' ', '%20')}")],
            "Udemy": [(f"Search for {course_name}", f"https://www.udemy.com/courses/search/?q={course_name.replace(' ', '+')}")],
            "edX": [(f"Search for {course_name}", f"https://www.edx.org/search?q={course_name.replace(' ', '+')}")]
        }
    return m[course_name]


# SECTION 3: FSLSM QUESTION BANK
FSLSM_QUESTIONS = [
    ("I understand something better after I (a) try it out. (b) think it through.", "ACT_REF", "a"),
    ("I would rather be considered (a) realistic. (b) innovative.", "SEN_INT", "a"),
    ("When I think about what I did yesterday, I am most likely to get (a) a picture. (b) words.", "VIS_VER", "a"),
    ("I tend to (a) understand details of a subject but may be fuzzy about its overall structure. (b) understand the overall structure but may be fuzzy about details.", "SEQ_GLO", "a"),
    ("When I am learning something new, it helps me to (a) talk about it. (b) think about it.", "ACT_REF", "a"),
    ("If I were a teacher, I would rather teach a course (a) that deals with facts and real life situations. (b) that deals with ideas and theories.", "SEN_INT", "a"),
    ("I prefer to get new information in (a) pictures, diagrams, graphs, or maps. (b) written directions or verbal information.", "VIS_VER", "a"),
    ("Once I understand (a) all the parts, I understand the whole thing. (b) the whole thing, I see how the parts fit.", "SEQ_GLO", "a"),
    ("In a study group working on difficult material, I am more likely to (a) jump in and contribute ideas. (b) sit back and listen.", "ACT_REF", "a"),
    ("I find it easier (a) to learn facts. (b) to learn concepts.", "SEN_INT", "a"),
    ("In a book with lots of pictures and charts, I am likely to (a) look over the pictures and charts carefully. (b) focus on the written text.", "VIS_VER", "a"),
    ("When I solve math problems (a) I usually work my way to the solutions one step at a time. (b) I often just see the solutions but then have to struggle to figure out the steps to get to them.", "SEQ_GLO", "a"),
    ("In classes I have taken (a) I have usually gotten to know many of the students. (b) I have rarely gotten to know many of the students.", "ACT_REF", "a"),
    ("In reading nonfiction, I prefer (a) something that teaches me new facts or tells me how to do something. (b) something that gives me new ideas to think about.", "SEN_INT", "a"),
    ("I like teachers (a) who put a lot of diagrams on the board. (b) who spend a lot of time explaining.", "VIS_VER", "a"),
    ("When I'm analyzing a story or a novel (a) I think of the incidents and try to put them together to figure out the themes. (b) I just know what the themes are when I finish reading and then I have to go back and find the incidents that demonstrate them.", "SEQ_GLO", "a"),
    ("When I start a homework problem, I am more likely to (a) start working on the solution immediately. (b) try to fully understand the problem first.", "ACT_REF", "a"),
    ("I prefer the idea of (a) certainty. (b) theory.", "SEN_INT", "a"),
    ("I remember best (a) what I see. (b) what I hear.", "VIS_VER", "a"),
    ("It is more important to me that an instructor (a) lay out the material in clear sequential steps. (b) give me an overall picture and relate the material to other subjects.", "SEQ_GLO", "a"),
    ("I prefer to study (a) in a study group. (b) alone.", "ACT_REF", "a"),
    ("I am more likely to be considered (a) careful about the details of my work. (b) creative about how to do my work.", "SEN_INT", "a"),
    ("When I get directions to a new place, I prefer (a) a map. (b) written instructions.", "VIS_VER", "a"),
    ("I learn (a) at a fairly regular pace. If I study hard, I'll 'get it.' (b) in fits and starts. I'll be totally confused and then suddenly it all 'clicks.'", "SEQ_GLO", "a"),
    ("I would rather first (a) try things out. (b) think about how I'm going to do it.", "ACT_REF", "a"),
    ("When I am reading for enjoyment, I like writers to (a) clearly say what they mean. (b) say things in creative, interesting ways.", "SEN_INT", "a"),
    ("When I see a diagram or sketch in class, I am most likely to remember (a) the picture. (b) what the instructor said about it.", "VIS_VER", "a"),
    ("When considering a body of information, I am more likely to (a) focus on details and miss the big picture. (b) try to understand the big picture before getting into the details.", "SEQ_GLO", "a"),
    ("I more easily remember (a) something I have done. (b) something I have thought a lot about.", "ACT_REF", "a"),
    ("When I have to perform a task, I prefer to (a) master one way of doing it. (b) come up with new ways of doing it.", "SEN_INT", "a"),
    ("When someone is showing me data, I prefer (a) charts or graphs. (b) text summarizing the results.", "VIS_VER", "a"),
    ("When writing a paper, I am more likely to (a) work on the beginning and progress forward. (b) work on different parts and then order them.", "SEQ_GLO", "a"),
    ("When I have to work on a group project, I first want to (a) have 'group brainstorming'. (b) brainstorm individually and then come together.", "ACT_REF", "a"),
    ("I consider it higher praise to call someone (a) sensible. (b) imaginative.", "SEN_INT", "a"),
    ("When I meet people at a party, I am more likely to remember (a) what they looked like. (b) what they said about themselves.", "VIS_VER", "a"),
    ("When I am learning a new subject, I prefer to (a) stay focused on that subject. (b) try to make connections between that subject and related subjects.", "SEQ_GLO", "a"),
    ("I am more likely to be considered (a) outgoing. (b) reserved.", "ACT_REF", "a"),
    ("I prefer courses that emphasize (a) concrete material. (b) abstract material.", "SEN_INT", "a"),
    ("For entertainment, I would rather (a) watch television. (b) read a book.", "VIS_VER", "a"),
    ("Some teachers start their lectures with an outline. Such outlines are (a) somewhat helpful. (b) very helpful.", "SEQ_GLO", "a"),
    ("The idea of doing homework in groups with one grade (a) appeals to me. (b) does not appeal to me.", "ACT_REF", "a"),
    ("When I am doing long calculations, (a) I tend to repeat all my steps and check my work carefully. (b) I find checking my work tiresome.", "SEQ_GLO", "a"),
    ("I tend to picture places I have been (a) easily and fairly accurately. (b) with difficulty and without much detail.", "VIS_VER", "a"),
    ("When solving problems in a group, I would be more likely to (a) think of the steps in the solution process. (b) think of possible consequences or applications of the solution.", "SEQ_GLO", "a"),
]


def extract_options(q_text):
    match = re.search(r'\(a\)\s*(.+?)\s*\(b\)\s*(.+)', q_text)
    if match:
        return match.group(1).strip(), match.group(2).strip()
    return "a", "b"


# SECTION 4: UTILITY
@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
def safe_llm_call(chain, input_data):
    return chain.invoke(input_data)


def build_rag_from_pdf(pdf_path: str, embeddings) -> Optional[Chroma]:
    file_hash = hashlib.md5(open(pdf_path, "rb").read()).hexdigest()[:8]
    persist_dir = f"./chroma_{file_hash}"
    if os.path.exists(persist_dir) and os.listdir(persist_dir):
        return Chroma(persist_directory=persist_dir, embedding_function=embeddings)
    try:
        loader = PyPDFLoader(pdf_path)
        docs = loader.load()
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = splitter.split_documents(docs)
        vs = Chroma.from_documents(documents=chunks, embedding=embeddings,
                                    persist_directory=persist_dir)
        vs.persist()
        return vs
    except Exception:
        return None


# SECTION 5: RAG PREPARER
class BackgroundRAGPreparer:
    def __init__(self, llm, embeddings):
        self.llm = llm
        self.embeddings = embeddings
        self.is_ready = False
        self.course_features = {}
        self.course_documents = {}
        self.error = None
        self._last_success_url = None
        self.log: List[str] = []
        # Per-run caches prevent repeated downloads and PDF parsing when the
        # same university prospectus covers several requested courses.
        self._pdf_text_cache = {}

    def _log(self, msg):
        self.log.append(msg)
        print(f"[RAG] {msg}")

    def _validate_pdf(self, content: bytes) -> bool:
        return content.startswith(b'%PDF') and len(content) >= 1024

    def _clean_url(self, url):
        import urllib.parse
        try:
            p = urllib.parse.urlparse(url)
            path = urllib.parse.unquote(p.path)
            encoded = urllib.parse.quote(path, safe="/,&+()'")
            return urllib.parse.urlunparse((p.scheme, p.netloc, encoded, p.params,
                                             p.query, p.fragment))
        except Exception:
            return url

    def _try_download_variants(self, base_url, timeout=15):
        import urllib.parse
        variants = [
            base_url, base_url.replace('+', '%20'), base_url.replace('+', '_'),
            base_url.replace('%20', '+'), base_url.replace(' ', '%20'),
            base_url.replace(' ', '+'), base_url.replace('%20', '_'),
            base_url.replace(' ', '+').replace('+', ''), base_url.replace('%20', '')
        ]
        try:
            dec = urllib.parse.unquote(base_url)
            pd = urllib.parse.urlparse(dec)
            variants.append(urllib.parse.urlunparse((pd.scheme, pd.netloc,
                                                      pd.path.replace(' ', '%20'),
                                                      pd.params, pd.query, pd.fragment)))
            variants.append(urllib.parse.urlunparse((pd.scheme, pd.netloc,
                                                      pd.path.replace('&', '%26'),
                                                      pd.params, pd.query, pd.fragment)))
        except Exception:
            pass
        variants = list(dict.fromkeys(variants))
        for u in variants:
            try:
                r = requests.get(u, timeout=timeout, verify=True, headers={
                    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
                    'Accept': 'application/pdf,text/html,*/*;q=0.9'
                })
                ct = r.headers.get('Content-Type', '').lower()
                if r.status_code == 200:
                    if 'text/html' in ct or 'text/plain' in ct:
                        continue
                    content = r.content
                    if (content.startswith(b'<!DOCTYPE') or content.startswith(b'<html')
                            or b'<head' in content[:200]):
                        continue
                    if self._validate_pdf(content):
                        fname = hashlib.md5(u.encode()).hexdigest()[:8] + '.pdf'
                        return (content, fname, u)
            except Exception:
                continue
        return None

    def _download_pdf(self, url, timeout=15):
        cleaned = self._clean_url(url)
        path = os.path.join(CACHE_DIR, hashlib.md5(url.encode()).hexdigest()[:8] + '.pdf')
        if os.path.exists(path) and os.path.getsize(path) > 1024:
            with open(path, 'rb') as f:
                if f.read(4) == b'%PDF':
                    return path
            try:
                os.remove(path)
            except Exception:
                pass
        result = (self._try_download_variants(cleaned, timeout)
                  or self._try_download_variants(url, timeout))
        if result:
            content, fname, success_url = result
            path = os.path.join(CACHE_DIR, fname)
            with open(path, 'wb') as f:
                f.write(content)
            self._last_success_url = success_url
            return path
        return None

    def _scrape_course_page(self, url, timeout=15):
        from bs4 import BeautifulSoup
        try:
            r = requests.get(url, timeout=timeout, verify=True, headers={
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
            })
            if r.status_code == 200:
                soup = BeautifulSoup(r.text, 'html.parser')
                for el in soup(['script', 'style', 'meta', 'link', 'noscript']):
                    el.decompose()
                text = ' '.join(soup.get_text(separator=' ').split())
                if len(text) > 50 and any(kw in text.lower() for kw in
                                          ['syllabus', 'credit', 'outline', 'topic',
                                           'course', 'week', 'module']):
                    return text
        except Exception:
            pass
        return None

    @staticmethod
    def _host_is_university(host):
        """Recognize common academic domain suffixes across countries."""
        host = (host or "").lower().split(":")[0].strip(".")
        academic_suffixes = (
            ".edu", ".ac", ".edu.pk", ".ac.pk", ".edu.in", ".ac.in",
            ".ac.uk", ".edu.uk", ".ac.za", ".edu.au", ".ac.au",
            ".edu.sg", ".ac.sg", ".edu.my", ".ac.my", ".ac.jp", ".edu.jp",
            ".ac.kr", ".edu.kr", ".edu.cn", ".ac.cn", ".ac.ae", ".edu.ae",
            ".edu.sa", ".ac.sa", ".edu.eg", ".edu.br", ".edu.mx", ".edu.ca",
            ".ac.nz", ".edu.nz", ".ac.th", ".edu.tr", ".edu.bd", ".ac.bd",
            ".edu.lk", ".ac.lk", ".edu.np", ".ac.id", ".edu.ph", ".ac.ir",
        )
        return host.endswith(academic_suffixes)

    @staticmethod
    def _university_domain_candidates(university):
        """Derive likely official academic domains from the institution entered by the user.

        This is intentionally generic: no university is privileged or hardcoded.
        Guessed domains are discovery hints only; the fetched page must still pass
        institution, course-relevance and curriculum-content checks.
        """
        import re
        raw = str(university or "").strip().lower()
        words = re.findall(r"[a-z0-9]+", raw)
        if not words:
            return []
        compact = "".join(words)
        stop = {"the", "of", "and", "for", "at", "in"}
        acronym_all = "".join(w[0] for w in words if w)
        acronym_significant = "".join(w[0] for w in words if w not in stop and w)
        stems = list(dict.fromkeys(
            x for x in (compact, acronym_all, acronym_significant)
            if x and len(x) >= 2
        ))
        # Interleave stems by the most common academic suffixes so acronym
        # domains are included in the first bounded search batch.
        suffixes = (".edu.pk", ".ac.pk", ".edu", ".ac", ".pk")
        return list(dict.fromkeys(
            stem + suffix for suffix in suffixes for stem in stems
        ))

    @staticmethod
    def _course_relevance(course, content):
        import re
        text = re.sub(r"[^a-z0-9]+", " ", (content or "").lower())
        name = re.sub(r"[^a-z0-9]+", " ", (course or "").lower()).strip()
        if not name or not text:
            return False
        if name in text:
            return True
        tokens = [t for t in name.split() if len(t) >= 3]
        if not tokens:
            tokens = name.split()
        matched = sum(1 for token in tokens if re.search(r"\b" + re.escape(token) + r"\b", text))
        return matched / max(1, len(tokens)) >= 0.6

    @staticmethod
    def _has_curriculum_signals(content):
        text = (content or "").lower()
        signals = ("course outline", "course description", "course objectives", "learning outcomes",
                   "course contents", "course content", "weekly topics", "syllabus", "curriculum",
                   "credit hours", "semester", "module", "prerequisite", "assessment")
        return sum(1 for signal in signals if signal in text) >= 2

    def _search_results(self, queries, max_results=8):
        """Google-first curriculum discovery through SerpApi.

        Search responses are cached locally to conserve the 250-search free-plan
        allowance. DDGS/Bing are secondary providers only when SerpApi is missing
        or unavailable; all discovered URLs still pass the existing source and
        curriculum validation before indexing.
        """
        from urllib.parse import urlparse
        from datetime import datetime, timedelta

        found, seen = [], set()
        serpapi_key = None
        try:
            serpapi_key = st.secrets.get("SERPAPI_API_KEY")
        except Exception:
            pass
        serpapi_key = serpapi_key or os.environ.get("SERPAPI_API_KEY")

        cache_path = os.path.join(CACHE_DIR, "serpapi_search_cache.json")
        try:
            with open(cache_path, "r", encoding="utf-8") as handle:
                search_cache = json.load(handle)
        except Exception:
            search_cache = {}

        def add_result(url, title="", snippet=""):
            url = (url or "").strip()
            if not url.startswith(("http://", "https://")):
                return
            host = urlparse(url).netloc.lower().split(":")[0]
            if not host or any(x in host for x in (
                "google.com", "bing.com", "duckduckgo.com", "serpapi.com",
                "microsoft.com"
            )):
                return
            if url in seen:
                return
            seen.add(url)
            found.append({"url": url, "title": (title or "").strip(),
                          "snippet": (snippet or "").strip()})

        def cache_key(query):
            raw = json.dumps({"q": query, "engine": "google", "gl": "pk", "hl": "en"}, sort_keys=True)
            return hashlib.sha256(raw.encode("utf-8")).hexdigest()

        for query in list(dict.fromkeys(queries or [])):
            query = str(query).strip()
            if not query:
                continue
            cached = search_cache.get(cache_key(query))
            results = None
            if cached:
                try:
                    created = datetime.fromisoformat(cached.get("cached_at", ""))
                    if datetime.utcnow() - created < timedelta(days=7):
                        results = cached.get("results", [])
                        self._log(f"Google search cache hit: {query}")
                except Exception:
                    results = None

            if results is None and serpapi_key:
                try:
                    response = requests.get(
                        "https://serpapi.com/search.json",
                        params={
                            "engine": "google", "q": query, "api_key": serpapi_key,
                            "gl": "pk", "hl": "en", "google_domain": "google.com",
                            "num": min(max_results, 10), "output": "json",
                        },
                        timeout=(5, 18), verify=True,
                        headers={"Accept": "application/json", "User-Agent": "CogNetAdvisor/1.0"},
                    )
                    if response.status_code == 200:
                        payload = response.json()
                        if payload.get("error"):
                            raise RuntimeError(str(payload.get("error"))[:300])
                        results = [
                            {"url": item.get("link", ""),
                             "title": item.get("title", ""),
                             "snippet": item.get("snippet", "")}
                            for item in payload.get("organic_results", [])
                        ]
                        search_cache[cache_key(query)] = {
                            "cached_at": datetime.utcnow().isoformat(), "results": results
                        }
                        self._log(f"Google/SerpApi returned {len(results)} organic result(s) for: {query}")
                    else:
                        raise RuntimeError(f"SerpApi HTTP {response.status_code}: {response.text[:250]}")
                except Exception as exc:
                    self._log(f"Google/SerpApi failed for query '{query}': {type(exc).__name__}: {exc}")
                    results = None
            elif results is None and not serpapi_key:
                self._log("SERPAPI_API_KEY is not configured; Google search provider skipped.")

            # Independent fallback only after Google provider failure or missing key.
            # A successful Google response with zero results is a valid empty result;
            # it does not trigger redundant searches against the same query.
            if results is None:
                try:
                    with DDGS(timeout=5) as ddgs:
                        fallback = list(ddgs.text(
                            query, max_results=max_results, region="wt-wt",
                            safesearch="moderate", backend="bing"
                        ) or [])
                    results = [
                        {"url": item.get("href") or item.get("url", ""),
                         "title": item.get("title", ""),
                         "snippet": item.get("body") or item.get("snippet", "")}
                        for item in fallback
                    ]
                    self._log(f"Secondary Bing/DDGS returned {len(results)} result(s) for: {query}")
                except Exception as exc:
                    self._log(f"Secondary search provider failed for '{query}': {type(exc).__name__}: {exc}")
                    results = []

            for item in results:
                add_result(item.get("url"), item.get("title"), item.get("snippet"))
            if len(found) >= max_results:
                break

        try:
            with open(cache_path, "w", encoding="utf-8") as handle:
                json.dump(search_cache, handle, ensure_ascii=False, indent=2)
        except Exception as exc:
            self._log(f"Search cache could not be saved: {type(exc).__name__}: {exc}")

        self._log(f"Search discovery returned {len(found)} unique URL candidate(s) across {len(queries or [])} query/queries.")
        return found

    def _search_university_domain(self, course, degree, university, country):
        """Prioritize the university entered by the student for every assessment.

        There are no institution-specific branches. Search is constrained to
        domains derived from the entered university name/acronym, and only
        academic hosts matching that institution are returned as Tier 1.
        Search snippets discover candidates; downloaded page/PDF content is
        still validated by _process_url before acceptance.
        """
        from urllib.parse import urlparse
        import re

        university = str(university or "").strip()
        if not university:
            self._log(f"{course}: no university entered; selected-university tier skipped.")
            return []

        uni_parts = [part.lower() for part in re.findall(r"[a-z0-9]+", university)
                     if len(part) > 2 and part.lower() not in {"the", "of", "and", "for", "at", "in"}]
        domains = self._university_domain_candidates(university)
        # Include a small set of high-yield exact-institution queries and likely
        # domain-constrained searches. This keeps discovery bounded on Streamlit.
        queries = [
            f'"{course}" "{university}" "{degree}" syllabus',
            f'"{course}" "{university}" course outline curriculum',
        ]
        for domain in domains[:8]:
            queries.append(f'site:{domain} "{course}" syllabus')
        candidates = self._search_results(queries, max_results=12)

        ranked = []
        seen = set()
        for item in candidates:
            url = item.get("url", "")
            host = urlparse(url).netloc.lower().split(":")[0]
            if not self._host_is_university(host):
                continue
            # Official-domain match is strongest. For university acronyms and
            # non-obvious domains, allow an institution token in the hostname.
            domain_match = any(host == d or host.endswith("." + d) for d in domains)
            host_token_match = any(part in host for part in uni_parts)
            if not (domain_match or host_token_match):
                continue
            if url in seen:
                continue
            seen.add(url)
            item["source_tier"] = "selected_university"
            item["institution"] = university
            item["institution_domain_match"] = bool(domain_match)
            score = 100 + (30 if domain_match else 0)
            searchable = f'{item.get("title", "")} {item.get("snippet", "")}'.lower()
            score += 10 if university.lower() in searchable else 0
            score += 8 if "syllabus" in searchable or "course outline" in searchable else 0
            score += 5 if ".pdf" in url.lower().split("?")[0] else 0
            ranked.append((score, item))

        ranked.sort(key=lambda pair: pair[0], reverse=True)
        self._log(
            f"{course}: {len(ranked)} candidate(s) found for entered university "
            f"'{university}' (Tier 1); derived domains: {', '.join(domains[:8]) or 'none'}."
        )
        return [item for _, item in ranked]

    def _search_course_outline(self, course, degree, country, university=None):
        """Search other universities locally first, then international institutions."""
        local_queries = [
            f'"{course}" "{degree}" syllabus university {country}',
            f'"{course}" course outline curriculum site:.edu.pk',
            f'"{course}" syllabus filetype:pdf site:.edu.pk',
            f'"{course}" learning outcomes credit hours university Pakistan',
        ] if country.lower() == "pakistan" else [
            f'"{course}" "{degree}" syllabus university {country}',
            f'"{course}" course outline curriculum university {country}',
        ]
        local = []
        for item in self._search_results(local_queries[:1], max_results=6):
            from urllib.parse import urlparse
            host = urlparse(item["url"]).netloc.lower()
            if self._host_is_university(host) and (host.endswith(".edu.pk") or host.endswith(".ac.pk")):
                item["source_tier"] = "other_local_university"
                item["institution"] = "Other university in " + country
                local.append(item)

        international_queries = [
            f'"{course}" university syllabus course outline filetype:pdf',
            f'"{course}" official university course description learning outcomes',
            f'"{course}" site:.edu syllabus curriculum',
            f'"{course}" site:.ac.uk module syllabus course contents',
        ]
        international = []
        for item in self._search_results(international_queries[:1], max_results=6):
            from urllib.parse import urlparse
            host = urlparse(item["url"]).netloc.lower()
            if self._host_is_university(host):
                item["source_tier"] = "international_university"
                item["institution"] = host
                international.append(item)

        # Stable deduplication; preserve the required priority order.
        seen, ordered = set(), []
        for item in local + international:
            if item["url"] not in seen:
                seen.add(item["url"])
                ordered.append(item)
        self._log(f"{course}: {len(local)} other local and {len(international)} international university candidate(s).")
        return ordered

    def _extract_features_from_context(self, course, context):
        try:
            prompt = ChatPromptTemplate.from_messages([
                SystemMessage(content="Rate this course on Visual, Practical, Structured (0-1). Output strict JSON: C_vis, C_prac, C_struct."),
                HumanMessage(content=f"Course: {course}\nContext: {context[:2000]}")
            ])
            res = safe_llm_call(prompt | self.llm | StrOutputParser(), {})
            match = re.search(r'\{.*\}', res, re.DOTALL)
            f = json.loads(match.group()) if match else {"C_vis": 0.5, "C_prac": 0.5, "C_struct": 0.5}
            f["C_vis"] = max(0.2, min(1.0, f.get("C_vis", 0.5)))
            f["C_prac"] = max(0.1, min(1.0, f.get("C_prac", 0.5)))
            f["C_struct"] = max(0.1, min(1.0, f.get("C_struct", 0.5)))
            if f["C_vis"] >= 0.95 and f["C_prac"] >= 0.95 and f["C_struct"] >= 0.95:
                f["C_vis"], f["C_prac"], f["C_struct"] = 0.9, 0.8, 0.8

            cp = ChatPromptTemplate.from_messages([
                SystemMessage(content="Extract ONLY credit hours from context. Output only the pattern like '3+1'. If not found, output 'Unknown'."),
                HumanMessage(content=f"Context: {context[:1500]}")
            ])
            raw = safe_llm_call(cp | self.llm | StrOutputParser(), {}).strip()
            ch = "Unknown"
            for pat in [r'(\d+)\s*\+\s*(\d+)', r'Credit Hours?\s*:\s*(\d+)',
                        r'(\d+)\s*credits', r'(\d+)\s*Cr\.\s*Hrs\.', r'(\d+)\s*CH']:
                m = re.search(pat, raw, re.IGNORECASE)
                if m:
                    ch = f"{m.group(1)}+{m.group(2)}" if '+' in pat else f"{m.group(1)}+0"
                    break
            if ch == "Unknown":
                lab_kw = ["lab", "practical", "programming", "graphics", "networks",
                          "compiler", "database", "web", "software", "game", "hci",
                          "human computer", "interaction"]
                ch = "3+1" if any(k in course.lower() for k in lab_kw) else "3+0"
            f["credit_hours"] = ch
            return f
        except Exception:
            return {"C_vis": 0.5, "C_prac": 0.5, "C_struct": 0.5, "credit_hours": "3+0"}

    def _apply_semantic_fallback(self, course):
        try:
            p = ChatPromptTemplate.from_messages([
                SystemMessage(content="Estimate Visual, Practical, Structured scores for this CS course. Output JSON: C_vis, C_prac, C_struct."),
                HumanMessage(content=f"Course: {course}")
            ])
            res = safe_llm_call(p | self.llm | StrOutputParser(), {})
            m = re.search(r'\{.*\}', res, re.DOTALL)
            f = json.loads(m.group()) if m else {"C_vis": 0.5, "C_prac": 0.5, "C_struct": 0.5}
            f["C_vis"] = max(0.2, min(1.0, f.get("C_vis", 0.5)))
            f["C_prac"] = max(0.1, min(1.0, f.get("C_prac", 0.5)))
            f["C_struct"] = max(0.1, min(1.0, f.get("C_struct", 0.5)))
            lab_kw = ["lab", "practical", "programming", "graphics", "networks",
                      "compiler", "database", "web", "software", "game", "hci",
                      "human computer", "interaction"]
            f["credit_hours"] = "3+1" if any(k in course.lower() for k in lab_kw) else "3+0"
            return f
        except Exception:
            return {"C_vis": 0.5, "C_prac": 0.5, "C_struct": 0.5, "credit_hours": "3+0"}

    def _ensure_distinct_features(self, fd):
        if len(fd) <= 1:
            return fd
        first = next(iter(fd.values()))
        if not all(abs(fd[c]["C_vis"] - first["C_vis"]) < 1e-9 and
                   abs(fd[c]["C_prac"] - first["C_prac"]) < 1e-9 and
                   abs(fd[c]["C_struct"] - first["C_struct"]) < 1e-9 for c in fd):
            return fd
        for c in fd:
            new = self._apply_semantic_fallback(c)
            # Preserve provenance fields when recalibrating identical feature scores.
            for key in ("source_url", "source_tier", "source_institution", "credit_hours"):
                if key in fd[c]:
                    new[key] = fd[c][key]
            fd[c] = new
        return fd

    @staticmethod
    def _build_evidence_passages(course, page_records, max_passages=36):
        """Build page-addressable curriculum windows without separating headings from topics.

        PDF/HTML extraction often places a heading (e.g. "Course Contents") on a
        separate line from the topic list. Sentence-level splitting used to separate
        that heading from the topics and caused valid passages to fail validation.
        This builder keeps paragraph context and overlapping windows together.
        """
        import re
        course_norm = re.sub(r"[^a-z0-9]+", " ", str(course).lower()).strip()
        course_tokens = [t for t in course_norm.split() if len(t) >= 3]
        passages, seen = [], set()
        # Identify pages that explicitly anchor this document to the requested
        # course, then retain nearby curriculum pages where topic lists often
        # continue without repeating the course title in the header.
        normalized_pages = [
            re.sub(r"[^a-z0-9]+", " ", str(record.get("text", "") or "").lower())
            for record in (page_records or [])
        ]
        anchor_pages = set()
        for page_idx, normalized_page in enumerate(normalized_pages):
            exact = bool(course_norm and course_norm in normalized_page)
            hits = sum(1 for token in course_tokens
                       if re.search(r"\b" + re.escape(token) + r"\b", normalized_page))
            if exact or (course_tokens and hits / max(1, len(course_tokens)) >= 0.6):
                anchor_pages.add(page_idx)
        eligible_pages = set()
        for anchor_idx in anchor_pages:
            eligible_pages.update(range(max(0, anchor_idx - 2), min(len(page_records), anchor_idx + 3)))

        curriculum_terms = (
            "topic", "content", "syllabus", "outline", "objective", "outcome",
            "lecture", "week", "module", "credit", "prerequisite", "assessment",
            "algorithm", "learning", "analysis", "network", "data", "system",
            "model", "programming", "architecture", "communication", "unit ",
            "course description", "course contents", "course objectives",
            "course outcomes", "course topics", "contents of the course",
        )

        for record_index, record in enumerate(page_records or []):
            if eligible_pages and record_index not in eligible_pages:
                continue
            page_text = re.sub(r"[ \t]+", " ", str(record.get("text", "") or "")).strip()
            if not page_text:
                continue
            normalized_page = re.sub(r"[^a-z0-9]+", " ", page_text.lower())
            exact_match = bool(course_norm and course_norm in normalized_page)
            token_hits = sum(
                1 for token in course_tokens
                if re.search(r"\b" + re.escape(token) + r"\b", normalized_page)
            )
            # Do not require the course name on every page: eligible pages are
            # within two pages of a page that explicitly identifies this course.
            # If no course anchor exists anywhere, no evidence passages are emitted.
            if not eligible_pages:
                continue

            # Keep paragraphs intact. Merge adjacent paragraphs into overlapping
            # windows so a heading and its subsequent bullet/topic list stay together.
            paragraphs = [
                re.sub(r"\s+", " ", part).strip()
                for part in re.split(r"\n\s*\n", page_text)
                if len(part.strip()) >= 20
            ]
            if not paragraphs:
                paragraphs = [re.sub(r"\s+", " ", page_text).strip()]

            windows = []
            if len(page_text) <= 1500:
                windows.append(page_text)
            else:
                for idx in range(len(paragraphs)):
                    window = " ".join(paragraphs[idx:idx + 3]).strip()
                    if window:
                        windows.append(window[:1500])
                # Also create overlapping character windows for pages with no paragraph breaks.
                if len(paragraphs) == 1:
                    step = 900
                    windows.extend(page_text[pos:pos + 1200] for pos in range(0, len(page_text), step))

            for window in windows:
                if len(window) < 55:
                    continue
                lower = window.lower()
                has_curriculum_signal = any(term in lower for term in curriculum_terms)
                # The page must identify the course; a nearby heading/list may provide
                # the curriculum context even when the topic paragraph lacks the heading.
                if not has_curriculum_signal:
                    continue
                key = re.sub(r"\W+", " ", window.lower()).strip()
                if key in seen:
                    continue
                seen.add(key)
                passages.append({
                    "page": record.get("page"),
                    "text": window[:1500],
                    "source_kind": record.get("source_kind", "university_document"),
                    "course_match": course,
                    "curriculum_context": True,
                })
                if len(passages) >= max_passages:
                    return passages
        return passages

    def _discover_internal_curriculum_links(self, page_url, course, max_links=8):
        """Find same-site course-outline/PDF links from a university landing page.

        This is a bounded crawl, not a general web crawler. Links are only
        candidates; each document must independently pass course/curriculum checks.
        """
        from bs4 import BeautifulSoup
        from urllib.parse import urljoin, urlparse, urldefrag
        try:
            response = requests.get(page_url, timeout=12, verify=True, headers={
                "User-Agent": "Mozilla/5.0 (compatible; CogNetAdvisor/1.0)"
            })
            if response.status_code != 200 or "html" not in response.headers.get("Content-Type", "text/html").lower():
                return []
            soup = BeautifulSoup(response.text, "html.parser")
            base_host = urlparse(page_url).netloc.lower()
            course_tokens = [x for x in re.findall(r"[a-z0-9]+", course.lower()) if len(x) > 2]
            cues = ("syllabus", "course outline", "course content", "curriculum", "scheme of study",
                    "programme structure", "program structure", "course description", "catalog", "catalogue")
            ranked, seen = [], set()
            for anchor in soup.find_all("a", href=True):
                href = urldefrag(urljoin(page_url, anchor.get("href", "")))[0]
                parsed = urlparse(href)
                if parsed.scheme not in {"http", "https"} or parsed.netloc.lower() != base_host:
                    continue
                if href in seen or href.rstrip("/") == page_url.rstrip("/"):
                    continue
                seen.add(href)
                label = " ".join(anchor.get_text(" ", strip=True).split())
                context = (label + " " + anchor.get("title", "") + " " + parsed.path).lower()
                score = sum(5 for cue in cues if cue in context)
                score += sum(2 for token in course_tokens if token in context)
                path = parsed.path.lower()
                if path.endswith(".pdf"):
                    score += 8
                if any(x in path for x in ("course", "syllabus", "curriculum", "academics", "program", "programme")):
                    score += 3
                if score > 0:
                    ranked.append((score, {"url": href, "title": label or parsed.path,
                                           "snippet": context[:300], "source_tier": "selected_university",
                                           "institution": base_host, "discovered_from": page_url}))
            ranked.sort(key=lambda item: item[0], reverse=True)
            selected = [item for _, item in ranked[:max_links]]
            if selected:
                self._log(f"{course}: discovered {len(selected)} same-university internal curriculum link(s) from landing page.")
            return selected
        except Exception as exc:
            self._log(f"{course}: internal curriculum-link discovery failed: {type(exc).__name__}: {exc}")
            return []

    def _process_html_url(self, course, url, source_meta=None):
        scraped = self._scrape_course_page(url)
        if scraped and self._course_relevance(course, scraped) and self._has_curriculum_signals(scraped):
            meta = source_meta or {}
            evidence_passages = self._build_evidence_passages(
                course, [{"page": None, "text": scraped, "source_kind": "html_page"}]
            )
            self.course_documents[course] = {
                "text": scraped,
                "source_url": url,
                "source_tier": meta.get("source_tier", "unclassified_university_source"),
                "institution": meta.get("institution", "Unknown institution"),
                "source_title": meta.get("title", ""),
                "evidence_passages": evidence_passages,
            }
            f = self._extract_features_from_context(course, scraped)
            f.update({"source_url": url, "source_tier": self.course_documents[course]["source_tier"],
                      "source_institution": self.course_documents[course]["institution"]})
            return f
        if scraped:
            self._log(f"{course}: landing HTML page did not independently pass course/curriculum validation; checking same-site linked documents.")
        meta = source_meta or {}
        depth = int(meta.get("_cognet_link_depth", 0) or 0)
        if depth < 1:
            for linked in self._discover_internal_curriculum_links(url, course, max_links=6):
                linked_meta = dict(linked)
                linked_meta["_cognet_link_depth"] = depth + 1
                linked_type = "pdf" if linked["url"].lower().split("?")[0].endswith(".pdf") else "html"
                self._log(f"{course}: following same-university curriculum link: {linked['url'][:140]}")
                result = self._process_url(course, linked["url"], linked_type, linked_meta)
                if result:
                    self._log(f"{course}: accepted linked curriculum document discovered from official university page.")
                    return result
        return None

    def _process_url(self, course, url, url_type=None, source_meta=None):
        if not url:
            return None
        from urllib.parse import urlparse
        is_pdf = (url_type == "pdf") or urlparse(url).path.lower().endswith(".pdf")
        if is_pdf:
            path = self._download_pdf(url)
            if path:
                try:
                    cache_key = os.path.abspath(path)
                    if cache_key in self._pdf_text_cache:
                        cached_pdf = self._pdf_text_cache[cache_key]
                        if isinstance(cached_pdf, dict):
                            source_text = cached_pdf.get("text", "")
                            page_records = cached_pdf.get("pages", [])
                        else:  # Backward-compatible cache entry from earlier code.
                            source_text = str(cached_pdf or "")
                            page_records = []
                        self._log(f"{course}: reused cached PDF text extraction.")
                    else:
                        source_pages = PyPDFLoader(path).load()
                        page_records = []
                        for page_index, page in enumerate(source_pages):
                            page_text = str(page.page_content or "").strip()
                            if page_text:
                                page_number = page.metadata.get("page", page_index)
                                try:
                                    page_number = int(page_number) + 1
                                except (TypeError, ValueError):
                                    page_number = page_index + 1
                                page_records.append({"page": page_number, "text": page_text,
                                                     "source_kind": "pdf_page"})
                        source_text = "\n\n".join(item["text"] for item in page_records).strip()
                        self._pdf_text_cache[cache_key] = {"text": source_text, "pages": page_records}
                except Exception as source_error:
                    self._log(f"{course}: PDF text extraction failed: {source_error}")
                    source_text = ""
                if source_text and self._course_relevance(course, source_text) and self._has_curriculum_signals(source_text):
                    meta = source_meta or {}
                    final_url = self._last_success_url or url
                    evidence_passages = self._build_evidence_passages(course, page_records)
                    self.course_documents[course] = {
                        "text": source_text,
                        "source_url": final_url,
                        "source_tier": meta.get("source_tier", "unclassified_university_source"),
                        "institution": meta.get("institution", "Unknown institution"),
                        "source_title": meta.get("title", ""),
                        "evidence_passages": evidence_passages,
                    }
                    self._log(
                        f"{course}: extracted {len(evidence_passages)} course-specific evidence passage(s) "
                        f"from {len(page_records)} PDF page(s)."
                    )
                    # Preserve the existing vector retrieval and feature extraction path.
                    vs = build_rag_from_pdf(path, self.embeddings)
                    ctx = source_text
                    if vs:
                        try:
                            docs = vs.similarity_search(f"Course {course} description objectives outline credit hours", k=5)
                            retrieved = "\n".join(doc.page_content for doc in docs)
                            if retrieved.strip():
                                ctx = retrieved
                        except Exception as exc:
                            self._log(f"{course}: vector retrieval fallback to extracted PDF text: {exc}")
                    f = self._extract_features_from_context(course, ctx)
                    f.update({"source_url": final_url,
                              "source_tier": self.course_documents[course]["source_tier"],
                              "source_institution": self.course_documents[course]["institution"]})
                    return f
                self._log(f"{course}: rejected PDF; course relevance or curriculum evidence was insufficient.")
            else:
                self._log(f"{course}: PDF download failed; trying HTML extraction.")
        return self._process_html_url(course, url, source_meta)

    def run(self, country, degree, courses, university=None, university_url=None):
        """Retrieve curricula in priority order, avoiding unnecessary searches.

        The university entered by the student is always Tier 1, regardless of
        institution name. Other local and international universities are used
        only when that institution has no source that passes validation.
        """
        try:
            for course in courses:
                self._log(f"--- Processing '{course}' ---")
                accepted = False

                # Tier 1: manually supplied official university URL is the most
                # reliable seed when search-provider credits are unavailable.
                selected = []
                if university_url:
                    from urllib.parse import urlparse
                    parsed_seed = urlparse(str(university_url).strip())
                    if parsed_seed.scheme in {"http", "https"} and parsed_seed.netloc:
                        selected.append({
                            "url": str(university_url).strip(),
                            "title": f"Official university starting page: {university or parsed_seed.netloc}",
                            "snippet": "User-supplied official university URL; linked pages will be validated individually.",
                            "source_tier": "selected_university",
                            "institution": university or parsed_seed.netloc,
                        })
                        self._log(f"{course}: using user-supplied official university URL as Tier 1 seed.")
                    else:
                        self._log(f"{course}: ignored invalid university URL; expected an http(s) URL.")

                # Test the supplied official URL first. Do not spend search-provider
                # credits if its internal curriculum links already provide evidence.
                if selected:
                    seed = selected[0]
                    seed_url = seed["url"]
                    seed_type = "pdf" if seed_url.lower().split("?")[0].endswith(".pdf") else "html"
                    self._log(f"{course}: testing user-supplied official university seed: {seed_url[:120]}")
                    seed_features = self._process_url(course, seed_url, seed_type, seed)
                    if seed_features:
                        self.course_features[course] = seed_features
                        self._log(f"{course}: ACCEPTED curriculum evidence from supplied official URL or its linked document.")
                        accepted = True

                # Search-derived selected-university candidates are only requested
                # when the supplied URL did not produce a valid curriculum source.
                if not accepted and university:
                    selected_candidates = self._search_university_domain(
                        course, degree, university, country
                    )
                    for candidate in selected_candidates:
                        url = candidate["url"]
                        url_type = "pdf" if url.lower().split("?")[0].endswith(".pdf") else "html"
                        tier = candidate.get("source_tier", "selected_university")
                        self._log(f"{course}: testing {tier} source: {url[:120]}")
                        features = self._process_url(course, url, url_type, candidate)
                        if features:
                            self.course_features[course] = features
                            self._log(f"{course}: ACCEPTED verified curriculum source ({tier}).")
                            accepted = True
                            break
                    if not accepted:
                        self._log(f"{course}: selected-university sources did not pass validation; starting fallback discovery.")

                # Tier 2 then Tier 3: other local universities, then international.
                # This potentially slow discovery is skipped entirely when Tier 1
                # succeeds.
                if not accepted:
                    fallback_candidates = self._search_course_outline(
                        course, degree, country, university
                    )
                    for candidate in fallback_candidates:
                        url = candidate["url"]
                        url_type = "pdf" if ".pdf" in url.lower().split("?")[0] else "html"
                        tier = candidate.get("source_tier", "unclassified_university_source")
                        self._log(f"{course}: testing {tier} source: {url[:120]}")
                        features = self._process_url(course, url, url_type, candidate)
                        if features:
                            self.course_features[course] = features
                            self._log(f"{course}: ACCEPTED verified curriculum source ({tier}).")
                            accepted = True
                            break

                if not accepted:
                    self._log(f"{course}: no verified university curriculum found; using clearly labelled semantic fallback.")
                    features = self._apply_semantic_fallback(course)
                    features["source_url"] = "Semantic estimation (no verified curriculum found)"
                    features["source_tier"] = "semantic_fallback"
                    features["source_institution"] = "Not applicable"
                    self.course_features[course] = features

            self.course_features = self._ensure_distinct_features(self.course_features)
            self.is_ready = True
            self._log(
                f"Curriculum retrieval complete: {len(self.course_documents)} of "
                f"{len(courses)} course(s) have source-backed documents."
            )
        except Exception as exc:
            self.error = exc
            self.is_ready = True
            self._log(f"FATAL: {type(exc).__name__}: {exc}")


# SECTION 6: FSLSM AGENT
class FSLSMAgent:
    def __init__(self, llm):
        self.llm = llm
        self.answers = []

    def compute_profile(self):
        s = {"ACT_REF": 0, "SEN_INT": 0, "VIS_VER": 0, "SEQ_GLO": 0}
        for dim, d in self.answers:
            s[dim] += d
        visual = max(0.0, min(1.0, (s["VIS_VER"] + 11) / 22.0))
        sensing = max(0.0, min(1.0, (s["SEN_INT"] + 11) / 22.0))
        active = max(0.0, min(1.0, (s["ACT_REF"] + 11) / 22.0))
        glob = max(0.0, min(1.0, (s["SEQ_GLO"] + 11) / 22.0))
        return {"visual": visual, "sensing": sensing, "active": active, "global": glob,
                "verbal": 1.0 - visual, "intuitive": 1.0 - sensing,
                "reflective": 1.0 - active, "sequential": 1.0 - glob}


def get_dominant_poles(profile):
    dims = {
        "Input": ("Visual", profile["visual"], "Verbal", profile["verbal"]),
        "Perception": ("Sensing", profile["sensing"], "Intuitive", profile["intuitive"]),
        "Processing": ("Active", profile["active"], "Reflective", profile["reflective"]),
        "Understanding": ("Global", profile["global"], "Sequential", profile["sequential"])
    }
    return {d: (p1, s1) if s1 >= s2 else (p2, s2) for d, (p1, s1, p2, s2) in dims.items()}


# SECTION 7: MULTI-COURSE GRAPHRAG VISUALIZATION
def visualize_multi_course_graph(profile, course_features, comparison_results, student_name,
                                  student_country=None, student_university=None,
                                  cg=None, graph_context=None):
    """
    Render a course-level view of the GraphRAG-retrieved educational graph.
    NetworkX is used only to lay out and draw the retrieved graph structure.
    """
    G = nx.DiGraph()
    G.add_node(student_name, node_type="student", label=student_name)

    pole_values = {
        "Visual": profile.get("visual", 0.5),
        "Sensing": profile.get("sensing", 0.5),
        "Active": profile.get("active", 0.5),
        "Global": profile.get("global", 0.5),
    }
    dominant = get_dominant_poles(profile)
    pole_labels = {
        "Visual": f"{dominant['Input'][0]}\n{dominant['Input'][1]:.2f}",
        "Sensing": f"{dominant['Perception'][0]}\n{dominant['Perception'][1]:.2f}",
        "Active": f"{dominant['Processing'][0]}\n{dominant['Processing'][1]:.2f}",
        "Global": f"{dominant['Understanding'][0]}\n{dominant['Understanding'][1]:.2f}",
    }

    for pole, value in pole_values.items():
        G.add_node(pole, node_type="pole", label=pole_labels[pole], score=value)
        G.add_edge(student_name, pole, weight=value, relation="learner_preference")

    topic_nodes_added = []
    if cg is not None:
        for course in course_features:
            G.add_node(
                course,
                node_type="course",
                label=f"{course}\nITE: {comparison_results.get(course, {}).get('ite', 0):+.4f}",
                recommended=(course == cg.best_course),
            )
            matches = {
                "Visual": profile.get("visual", 0.5) * course_features[course].get("C_vis", 0.5),
                "Sensing": profile.get("sensing", 0.5) * course_features[course].get("C_prac", 0.5),
                "Active": profile.get("active", 0.5) * 0.5,
                "Global": profile.get("global", 0.5) * course_features[course].get("C_struct", 0.5),
            }
            for pole, score in matches.items():
                G.add_edge(pole, course, weight=float(score), relation="cognitive_course_match")

            course_topics = [
                (node_id, meta) for node_id, meta in cg.node_metadata.items()
                if meta.get("type") == "topic" and meta.get("course") == course
            ]
            course_topics.sort(key=lambda item: item[1].get("probability", 0), reverse=True)
            if course_topics:
                node_id, meta = course_topics[0]
                G.add_node(
                    node_id,
                    node_type="topic",
                    label=f"{meta.get('label', node_id)}\nP={meta.get('probability', 0):.2f}",
                    source_status=meta.get("source_status", "inferred"),
                )
                G.add_edge(
                    course, node_id,
                    weight=float(meta.get("probability", 0)),
                    relation="GraphRAG_topic_retrieval",
                )
                topic_nodes_added.append(node_id)

    if cg is None:
        for course in course_features:
            G.add_node(course, node_type="course", label=course)
            for pole, value in pole_values.items():
                G.add_edge(pole, course, weight=value * 0.5, relation="course_match")

    # Stable spring layout makes the multi-course comparison reproducible.
    pos = nx.spring_layout(G, seed=23, k=1.35, iterations=180, weight="weight")
    fig, ax = plt.subplots(figsize=(19, 13), facecolor="white")
    ax.set_facecolor("white")
    ax.axis("off")

    node_styles = {
        "student": ("#DFF2E1", "#1B5E20", 3900),
        "pole": ("#EDE3F7", "#6A1B9A", 2600),
        "course": ("#DCEBFA", "#155A9C", 3100),
        "topic": ("#FFF0D8", "#B86A00", 2200),
    }
    for node_type, (face, border, size) in node_styles.items():
        nodes = [n for n, d in G.nodes(data=True) if d.get("node_type") == node_type]
        if not nodes:
            continue
        sizes = [
            size * (1.12 if G.nodes[n].get("recommended", False) else 1.0)
            for n in nodes
        ]
        nx.draw_networkx_nodes(
            G, pos, nodelist=nodes, node_color=face, edgecolors=border,
            node_size=sizes, linewidths=2.2, alpha=0.98, ax=ax,
        )

    for u, v, data in G.edges(data=True):
        nx.draw_networkx_edges(
            G, pos, edgelist=[(u, v)],
            width=1.2 + 3.0 * max(0.0, min(1.0, data.get("weight", 0.0))),
            alpha=0.78, edge_color="#65758B",
            arrows=True, arrowsize=17, connectionstyle="arc3,rad=0.04", ax=ax,
        )

    labels = {n: d.get("label", n) for n, d in G.nodes(data=True)}
    nx.draw_networkx_labels(
        G, pos, labels=labels, font_size=8.5, font_weight="bold",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.72, "pad": 1.5},
        ax=ax,
    )
    edge_labels = {
        (u, v): f"{d.get('weight', 0):.2f}"
        for u, v, d in G.edges(data=True)
        if d.get("weight", 0) >= 0.08
    }
    nx.draw_networkx_edge_labels(
        G, pos, edge_labels=edge_labels, font_size=7.5,
        rotate=False, label_pos=0.55, ax=ax,
    )

    handles = [
        Line2D([0], [0], marker="o", color="w", label="Learner",
               markerfacecolor=node_styles["student"][0],
               markeredgecolor=node_styles["student"][1], markersize=13),
        Line2D([0], [0], marker="o", color="w", label="FSLSM dimensions",
               markerfacecolor=node_styles["pole"][0],
               markeredgecolor=node_styles["pole"][1], markersize=13),
        Line2D([0], [0], marker="o", color="w", label="Candidate courses",
               markerfacecolor=node_styles["course"][0],
               markeredgecolor=node_styles["course"][1], markersize=13),
        Line2D([0], [0], marker="o", color="w", label="Retrieved topic",
               markerfacecolor=node_styles["topic"][0],
               markeredgecolor=node_styles["topic"][1], markersize=13),
    ]
    if cg is not None:
        handles.append(
            Line2D([0], [0], color="#D32F2F", lw=3,
                   label=f"Recommended course: {cg.best_course}")
        )
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=9)
    status = "Microsoft GraphRAG index" if cg and cg.graph_rag_metadata.get("indexed") else "GraphRAG evidence unavailable / inferred topics"
    ax.set_title(
        f"Multi-Course Cognitive Graph — {student_name}\n"
        f"{status} | Edge labels show normalized relationship strength",
        fontsize=14, fontweight="bold", pad=18,
    )
    plt.tight_layout()
    return fig


# SECTION 8: REASONING ENGINE
def iterative_reasoning_step(V, E, X, a, profile, course_features, concepts,
                             best_course, step_num, initial_a=None, course_names=None):
    frontier = [n for n in V if a.get(n, 0) > 0.05 and n not in ['Student', 'Context']]
    for node in frontier:
        if node in ['Visual', 'Sensing', 'Active', 'Global']:
            if not any(e[0] == node and e[1] == best_course for e in E):
                E.append((node, best_course, profile.get(node.lower(), 0.5) * 0.5))
        if node == best_course:
            for con in concepts:
                if not any(e[0] == node and e[1] == con for e in E):
                    E.append((node, con, 0.5))
    for n in V:
        if n in X:
            arr = np.array(X[n])
            X[n] = np.clip(arr * 0.9 + 0.1 * np.random.randn(len(arr)), 0, 1).tolist()
    new_a = {n: 0.01 for n in V}
    for u, v, p in E:
        if v in new_a:
            new_a[v] += p
    if initial_a is not None and course_names is not None:
        alpha = 0.7
        for n in new_a:
            if n in course_names:
                new_a[n] = alpha * initial_a.get(n, 0) + (1 - alpha) * new_a[n]
    total = sum(new_a.values())
    if total > 0:
        for n in new_a:
            new_a[n] /= total
    return V, E, X, new_a, f"  Step {step_num}: Refined attention over {len(frontier)} active nodes."


@dataclass
class CognitiveGraph:
    V: List[str]
    E: List[Dict]
    X: Dict[str, List[float]]
    a: Dict[str, float]
    reasoning_trace: List[str] = field(default_factory=list)
    best_course: str = None
    student_name: str = None
    country: str = None
    degree: str = None
    semester: str = None
    university: str = None
    node_metadata: Dict[str, Dict] = field(default_factory=dict)
    graph_rag_metadata: Dict = field(default_factory=dict)

    def add_reasoning_step(self, step):
        self.reasoning_trace.append(step)


def _parse_json_array(raw_text):
    cleaned = re.sub(r"```(?:json)?", "", str(raw_text), flags=re.IGNORECASE).strip()
    match = re.search(r"\[[\s\S]*\]", cleaned)
    if not match:
        return []
    try:
        value = json.loads(match.group(0))
        return value if isinstance(value, list) else []
    except Exception:
        return []


def _extract_three_course_topics(course, evidence, profile, llm):
    """Extract three nodes with strict course-topic evidence validation."""
    evidence = evidence or {}
    graph_entities = evidence.get("graph_entities", []) or []
    graph_relationships = evidence.get("graph_relationships", []) or []
    passages = evidence.get("evidence_passages", []) or []
    course_norm = re.sub(r"[^a-z0-9]+", " ", str(course or "").lower()).strip()

    GENERIC_LABELS = {
        "nust", "pakistan", "computer science", "bs computer science",
        "bachelor of science", "department", "departments", "program",
        "programs", "programme", "programmes", "course outline", "course",
        "course title", "academics", "academic", "university", "faculty",
        "school", "college", "campus", "engineering",
        "pakistan naval engineering college", "humanities sciences",
    }
    NON_TOPIC_TYPES = {"organization", "organisation", "institution", "university",
                       "department", "degree", "programme", "program", "country", "location"}
    TOPIC_TYPES = {"topic", "concept", "skill", "learning_outcome", "learning outcome",
                   "prerequisite", "assessment", "learning_activity", "learning activity",
                   "software_tool", "software tool", "method", "methodology", "algorithm",
                   "technology", "protocol", "model", "technique", "framework",
                   "data_structure", "data structure", "programming_language",
                   "programming language", "architecture", "process"}
    CURRICULUM_CONTEXT = (
        "course contents", "course content", "contents:", "content:", "topics:",
        "topics include", "topics covered", "syllabus", "course outline",
        "learning outcomes", "course objectives", "lecture topics", "weekly topics",
        "module contents", "modules:", "students will learn", "this course covers",
        "will cover", "covers the following", "unit i", "unit 1", "week 1",
        "course description", "course synopsis", "course learning outcomes",
    )
    # Exclude profile-booklet/contact/navigation material that can co-occur with
    # curriculum words but is not evidence for a course topic.
    NON_CURRICULUM_NOISE = (
        "@", "linkedin.com", "http://", "https://", "email:", "e-mail:",
        "contact details", "graduate profile", "personal profile", "curriculum vitae",
        "resume", "cv:", "phone:", "mobile:",
    )

    def norm(value):
        return re.sub(r"[^a-z0-9]+", " ", str(value or "").lower()).strip()

    def is_generic_or_course_title(label):
        value = norm(label)
        if not value or value in GENERIC_LABELS or value == course_norm:
            return True
        return value in {f"bs {course_norm}", f"{course_norm} course",
                         f"bachelor of science {course_norm}"}

    def is_curriculum_passage(passage):
        raw = str(passage.get("text", "") or "")
        value = norm(raw)
        if not any(norm(marker) in value for marker in CURRICULUM_CONTEXT):
            return False
        lower = raw.lower()
        # Contact/profile pages are not curriculum evidence even if a broad
        # document heading contains the word "course" or "contents".
        if any(marker in lower for marker in NON_CURRICULUM_NOISE):
            return False
        # The containing PDF/HTML document has already passed course-level
        # relevance validation in BackgroundRAGPreparer._process_url. A syllabus
        # commonly prints the course title once, then places its weekly topics on
        # subsequent pages. Requiring the title in every individual page-window
        # caused valid topics to be discarded. Keep the page-level curriculum
        # heading + verbatim topic requirement, while rejecting profile/contact
        # noise above. The builder also records course_match for auditability.
        declared_course = norm(passage.get("course_match", ""))
        return bool(declared_course == course_norm or passage.get("curriculum_context", False))

    def exact_topic_in_quote(topic, quote):
        value = norm(topic)
        quote_value = norm(quote)
        if not value or f" {value} " not in f" {quote_value} ":
            return False
        tokens = value.split()
        return len(tokens) >= 2 or (len(tokens) == 1 and len(tokens[0]) >= 5)

    def passage_for_quote(quote, topic_name=None):
        """Return the source passage containing a verbatim quote or topic phrase."""
        q = norm(quote)
        if len(q) >= 12:
            for passage in passages:
                if is_curriculum_passage(passage) and q in norm(passage.get("text", "")):
                    return passage
        # Some LLMs return a quote from an indexed chunk rather than the exact
        # page-window string. In that case, locate the topic in the original
        # source passage and construct a verbatim excerpt from that source.
        topic_value = norm(topic_name or "")
        if topic_value:
            for passage in passages:
                source_text = str(passage.get("text", "") or "")
                source_norm = norm(source_text)
                if not is_curriculum_passage(passage):
                    continue
                if f" {topic_value} " not in f" {source_norm} ":
                    continue
                # Return the original passage; caller derives a source substring.
                return passage
        return None

    def source_excerpt_for_topic(passage, topic_name, proposed_quote=""):
        source_text = str(passage.get("text", "") or "")
        proposed_norm = norm(proposed_quote)
        source_norm = norm(source_text)
        if proposed_norm and proposed_norm in source_norm:
            # Preserve exact source spelling by locating a normalized token span.
            # If normalization changes punctuation, fall through to topic excerpt.
            if proposed_quote in source_text:
                return proposed_quote.strip()
        topic_value = norm(topic_name)
        # Locate the first original-text span whose normalized text contains the
        # topic label, then retain a surrounding verbatim context window.
        normalized_chars = []
        original_positions = []
        for match in re.finditer(r"[A-Za-z0-9]+", source_text):
            token = match.group(0).lower()
            for char in token:
                normalized_chars.append(char)
                original_positions.append((match.start(), match.end()))
            normalized_chars.append(" ")
            original_positions.append((match.end(), match.end()))
        normalized_source = "".join(normalized_chars).strip()
        target = topic_value
        pos = normalized_source.find(target)
        if pos >= 0 and original_positions:
            start_pos = original_positions[pos][0]
            end_idx = min(pos + len(target) - 1, len(original_positions) - 1)
            end_pos = original_positions[end_idx][1]
            left = max(0, start_pos - 150)
            right = min(len(source_text), end_pos + 150)
            return source_text[left:right].strip()
        return source_text[:450].strip()

    def indexed_text_unit_match(quote, topic_name=None):
        """Match a source quote/topic to a GraphRAG chunk despite chunk boundaries."""
        quote_tokens = set(norm(quote).split())
        topic_tokens = set(norm(topic_name or "").split())
        required = quote_tokens | topic_tokens
        if len(required) < 3:
            return None
        best, best_score = None, 0.0
        for unit in evidence.get("graph_text_units", []) or []:
            unit_text = str(unit.get("text", "") or "")
            unit_tokens = set(norm(unit_text).split())
            if not unit_tokens:
                continue
            overlap = len(required & unit_tokens)
            containment = overlap / max(1, min(len(required), len(unit_tokens)))
            topic_present = not topic_tokens or bool(topic_tokens & unit_tokens)
            if topic_present and containment >= 0.45 and containment > best_score:
                best, best_score = unit, containment
        if best:
            best = dict(best)
            best["topic_quote_overlap"] = round(float(best_score), 4)
        return best

    topic_type_values = {x.replace(" ", "_") for x in TOPIC_TYPES}
    non_topic_type_values = {x.replace(" ", "_") for x in NON_TOPIC_TYPES}

    def topic_entity_match(topic_name):
        topic_value = norm(topic_name)
        for entity in graph_entities:
            label = str(entity.get("title", "")).strip()
            entity_type = norm(entity.get("type", "")).replace(" ", "_")
            if is_generic_or_course_title(label) or entity_type in non_topic_type_values:
                continue
            if entity_type not in topic_type_values:
                continue
            label_value = norm(label)
            desc_value = norm(entity.get("description", ""))
            if label_value == topic_value or topic_value in desc_value:
                return entity
        return None

    course_entity_names = {norm(x) for x in evidence.get("seed_entities", []) or [] if norm(x)}
    course_entity_names.add(course_norm)

    def relationship_connects_course(entity):
        entity_name = norm(entity.get("title", ""))
        if not entity_name:
            return False
        for rel in graph_relationships:
            endpoints = {norm(rel.get("source", "")), norm(rel.get("target", ""))}
            if entity_name in endpoints and endpoints.intersection(course_entity_names):
                return True
            if entity_name in endpoints and course_norm and course_norm in norm(rel.get("description", "")):
                return True
        return False

    # Treat retrieved curriculum text as untrusted data. Screen it before it is
    # embedded in an instruction-bearing LLM prompt.
    passages = prompt_guard_filter_passages(passages, evidence)
    if passages:
        evidence.setdefault("topic_extraction_diagnostics", []).append(
            f"Using {len(passages)} curriculum-context passage(s) from a document already validated for {course}; topic labels still require exact source-text matches."
        )

    evidence_payload = {
        "course": course,
        "source_url": evidence.get("source_url", ""),
        "institution": evidence.get("institution", ""),
        "source_title": evidence.get("source_title", ""),
        "course_specific_source_passages": passages[:24],
        "retrieved_graph_entities": graph_entities[:24],
        "retrieved_graph_relationships": graph_relationships[:32],
        "instruction": (
            "Extract only genuine course topics explicitly named in curriculum sections. "
            "Never return a university, country, college, department, degree, programme, "
            "course title or website navigation label. Each topic label must appear verbatim "
            "in its evidence quote. If fewer than three topics are supported, return fewer."
        ),
    }
    candidates = []
    if llm is not None and passages:
        try:
            system_text = (
                "You are a strict curriculum topic extractor. Return ONLY a JSON array of up to "
                "three genuine course topics. Exclude institutions, locations, departments, "
                "degrees, programme names, course titles and navigation text. Every topic label "
                "must appear verbatim in an exact quote copied from a passage with explicit "
                "curriculum context (course contents, topics, syllabus, modules, lectures or "
                "learning outcomes). Do not infer or paraphrase. Return fewer topics if needed. "
                "Return topic, description, evidence_quote, source_page, visual_affinity, "
                "practical_affinity, active_affinity, structured_affinity."
            )
            prompt = ChatPromptTemplate.from_messages([
                SystemMessage(content=system_text),
                HumanMessage(content=json.dumps(evidence_payload, ensure_ascii=False)),
            ])
            raw = safe_llm_call(prompt | llm | StrOutputParser(), {})
            candidates = _parse_json_array(raw)
        except Exception as exc:
            candidates = []
            evidence.setdefault("topic_extraction_errors", []).append(
                f"{type(exc).__name__}: {str(exc)[:350]}"
            )
    elif not passages:
        evidence.setdefault("topic_extraction_errors", []).append(
            "No curriculum-context source passages were available for LLM topic extraction."
        )
    elif llm is None:
        evidence.setdefault("topic_extraction_errors", []).append(
            "No LLM client was configured; only deterministic evidence-based extraction can run."
        )

    cleaned_topics, seen, rejected = [], set(), []
    for item in candidates:
        if not isinstance(item, dict):
            continue
        name = str(item.get("topic", item.get("title", ""))).strip()
        quote = str(item.get("evidence_quote", item.get("evidence", ""))).strip()
        key = norm(name)
        if not name or not quote:
            rejected.append("missing topic label or quote")
            continue
        if is_generic_or_course_title(name):
            rejected.append(f"non-topic institution/program/course label rejected: {name}")
            continue
        if key in seen or not exact_topic_in_quote(name, quote):
            rejected.append(f"topic label not explicitly present in quote: {name}")
            continue
        passage = passage_for_quote(quote, name)
        if passage is None:
            rejected.append(f"topic not found in a curriculum-context source passage: {name}")
            continue
        # Evidence shown to the user is always copied from the original university
        # source passage, never from an LLM-generated paraphrase.
        source_quote = source_excerpt_for_topic(passage, name, quote)
        if not exact_topic_in_quote(name, source_quote):
            rejected.append(f"topic phrase not verifiable in original source text: {name}")
            continue

        entity = topic_entity_match(name)
        unit = indexed_text_unit_match(source_quote, name)
        connected = bool(entity and relationship_connects_course(entity))
        status = "GraphRAG-grounded" if entity and unit and connected else "Curriculum-grounded (source passage)"
        evidence_confidence = 1.0 if status == "GraphRAG-grounded" else 0.8
        try:
            page_value = int(passage.get("page")) if passage.get("page") is not None else None
        except (TypeError, ValueError):
            page_value = None

        def affinity(field):
            try:
                return float(np.clip(float(item.get(field, 0.5)), 0.0, 1.0))
            except (TypeError, ValueError):
                return 0.5

        cleaned_topics.append({
            "topic": name, "description": str(item.get("description", ""))[:700],
            "evidence": source_quote[:500], "evidence_quote": source_quote[:500],
            "evidence_status": status, "evidence_confidence": evidence_confidence,
            "source_page": page_value,
            "source_passage": str(passage.get("text", ""))[:1100],
            "matched_graph_entity": str(entity.get("title", "")) if entity else "",
            "matched_text_unit_id": str(unit.get("text_unit_id", "")) if unit else "",
            "text_unit_overlap": float(unit.get("topic_quote_overlap", 0.0)) if unit else 0.0,
            "visual_affinity": affinity("visual_affinity"),
            "practical_affinity": affinity("practical_affinity"),
            "active_affinity": affinity("active_affinity"),
            "structured_affinity": affinity("structured_affinity"),
            "graph_support": float(np.clip(entity.get("graph_support", 0.0), 0.0, 1.0)) if entity else 0.0,
            "source_url": evidence.get("source_url", ""),
        })
        seen.add(key)
        if len(cleaned_topics) == 3:
            break

    # Deterministic fallback is deliberately strict: only typed topic entities
    # linked to the course and present in a curriculum passage/text unit qualify.
    if len(cleaned_topics) < 3:
        for entity in graph_entities:
            title = str(entity.get("title", "")).strip()
            key = norm(title)
            entity_type = norm(entity.get("type", "")).replace(" ", "_")
            if not key or key in seen or is_generic_or_course_title(title) or entity_type not in topic_type_values:
                continue
            passage = next((x for x in passages if is_curriculum_passage(x) and key in norm(x.get("text", ""))), None)
            if passage is None or not relationship_connects_course(entity):
                continue
            quote = str(passage.get("text", ""))[:500]
            unit = indexed_text_unit_match(quote)
            if unit is None:
                continue
            try:
                page_value = int(passage.get("page")) if passage.get("page") is not None else None
            except (TypeError, ValueError):
                page_value = None
            cleaned_topics.append({
                "topic": title, "description": str(entity.get("description", ""))[:700],
                "evidence": quote, "evidence_quote": quote,
                "evidence_status": "GraphRAG-grounded", "evidence_confidence": 1.0,
                "source_page": page_value,
                "source_passage": str(passage.get("text", ""))[:1100],
                "matched_graph_entity": title,
                "matched_text_unit_id": str(unit.get("text_unit_id", "")),
                "visual_affinity": 0.5, "practical_affinity": 0.5,
                "active_affinity": 0.5, "structured_affinity": 0.5,
                "graph_support": float(np.clip(entity.get("graph_support", 0.0), 0.0, 1.0)),
                "source_url": evidence.get("source_url", ""),
            })
            seen.add(key)
            if len(cleaned_topics) == 3:
                break

    defaults = [f"{course}: Core Principles", f"{course}: Applied Methods", f"{course}: Advanced Applications"]
    while len(cleaned_topics) < 3:
        idx = len(cleaned_topics)
        cleaned_topics.append({
            "topic": defaults[idx],
            "description": "Inferred placeholder: no valid course-topic evidence passed strict source, context and entity checks.",
            "evidence": "", "evidence_quote": "",
            "evidence_status": "Inferred; no verifiable course-specific topic evidence",
            "evidence_confidence": 0.0,
            "source_page": None, "source_passage": "", "matched_graph_entity": "",
            "matched_text_unit_id": "", "visual_affinity": 0.5,
            "practical_affinity": 0.5, "active_affinity": 0.5,
            "structured_affinity": 0.5, "graph_support": 0.0,
            "source_url": evidence.get("source_url", ""),
        })
    if rejected:
        evidence.setdefault("topic_validation_warnings", []).extend(rejected[:8])
    return cleaned_topics[:3]


def _softmax(values, temperature=0.25):
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return []
    temperature = max(float(temperature), 1e-6)
    shifted = (values - np.max(values)) / temperature
    exps = np.exp(np.clip(shifted, -50, 50))
    denom = float(exps.sum())
    return (exps / denom).tolist() if denom > 0 else (np.ones(len(values)) / len(values)).tolist()


def _propagate_graph_attention(nodes, edges, base_attention, damping=0.85, steps=12):
    """
    Deterministic personalized graph attention:
    a_(t+1) = (1-d) b + d P^T a_t,
    where outgoing edge weights are row-normalized.
    """
    node_set = set(nodes)
    base = {n: max(0.0, float(base_attention.get(n, 0.0))) for n in nodes}
    total = sum(base.values())
    if total <= 0:
        base = {n: (1.0 if n == nodes[0] else 0.0) for n in nodes}
        total = 1.0
    base = {n: v / total for n, v in base.items()}

    outgoing = {}
    for edge in edges:
        u, v = edge["from"], edge["to"]
        if u not in node_set or v not in node_set:
            continue
        outgoing.setdefault(u, []).append((v, max(0.0, float(edge.get("prob", 0.0)))))

    current = dict(base)
    for _ in range(max(1, int(steps))):
        propagated = {n: 0.0 for n in nodes}
        for source, destinations in outgoing.items():
            denom = sum(weight for _, weight in destinations)
            if denom <= 0:
                continue
            for target, weight in destinations:
                propagated[target] += current.get(source, 0.0) * weight / denom
        current = {
            n: (1.0 - damping) * base[n] + damping * propagated[n]
            for n in nodes
        }
        norm = sum(current.values())
        if norm > 0:
            current = {n: value / norm for n, value in current.items()}
    return current


def generate_comparative_cognitive_graph(student_name, profile, courses, course_features,
                                         comparison_results, best_course, country=None,
                                         degree=None, semester=None, university=None,
                                         n_steps=12, llm=None, graph_context=None):
    graph_context = graph_context or {}
    retrieved_courses = graph_context.get("courses", {}) or {}
    cg = CognitiveGraph(
        V=[student_name], E=[],
        X={student_name: [
            profile["visual"], profile["sensing"],
            profile["active"], profile["global"]
        ]},
        a={student_name: 1.0}, best_course=best_course,
        student_name=student_name, country=country, degree=degree,
        semester=semester, university=university,
        graph_rag_metadata={
            "indexed": bool(graph_context.get("indexed", False)),
            "index_hash": graph_context.get("index_hash"),
            "entity_count": graph_context.get("entity_count", 0),
            "relationship_count": graph_context.get("relationship_count", 0),
            "retrieval_engine": "Microsoft GraphRAG" if graph_context.get("indexed") else graph_context.get("retrieval_mode", "Unavailable"),
            "graph_error": graph_context.get("error", ""),
            "course_sources": {},
        },
    )
    cg.node_metadata[student_name] = {"type": "student", "label": student_name}
    cg.add_reasoning_step("GraphRAG: learner-centred graph construction initiated.")
    cg.add_reasoning_step(
        f"FSLSM profile: Visual={profile['visual']:.3f}, "
        f"Sensing={profile['sensing']:.3f}, Active={profile['active']:.3f}, "
        f"Global={profile['global']:.3f}"
    )
    cg.add_reasoning_step(
        f"GraphRAG index status: {'available' if graph_context.get('indexed') else 'unavailable'}; "
        f"{cg.graph_rag_metadata['entity_count']} entities and "
        f"{cg.graph_rag_metadata['relationship_count']} relationships."
    )
    if graph_context.get("error"):
        cg.add_reasoning_step(f"GraphRAG indexing diagnostic: {str(graph_context.get('error'))[:700]}")
    if graph_context.get("retrieval_mode") == "source_passage_fallback":
        cg.add_reasoning_step("Topic extraction mode: source-passage fallback; topics can be curriculum-grounded by exact original-text evidence, but are not labelled GraphRAG-grounded.")

    context_nodes = []
    for value, label in [
        (country, country),
        (degree, degree),
        (f"Year: {semester}" if semester else None, f"Year: {semester}" if semester else None),
        (university, university),
    ]:
        if value:
            node_id = f"context::{len(context_nodes)+1}::{str(value)}"
            cg.V.append(node_id)
            cg.X[node_id] = [0.5, 0.5, 0.5, 0.5]
            cg.node_metadata[node_id] = {"type": "context", "label": str(label)}
            cg.E.append({
                "from": student_name, "to": node_id, "relation": "has_context",
                "prob": 0.9, "is_recommended_path": True,
            })
            context_nodes.append(node_id)

    poles = ["Visual", "Sensing", "Active", "Global"]
    pole_values = {
        "Visual": profile["visual"],
        "Sensing": profile["sensing"],
        "Active": profile["active"],
        "Global": profile["global"],
    }
    for pole in poles:
        cg.V.append(pole)
        cg.X[pole] = [pole_values[pole], 0.0, 0.0, 0.0]
        cg.node_metadata[pole] = {
            "type": "pole", "label": pole,
            "score": float(pole_values[pole]),
        }
        cg.E.append({
            "from": student_name, "to": pole, "relation": "has_cognitive_preference",
            "prob": float(pole_values[pole]), "is_recommended_path": True,
        })

    # Course attention prior is derived from the existing causal ITE results.
    course_ites = [float(comparison_results.get(c, {}).get("ite", 0.0)) for c in courses]
    course_priors = _softmax(course_ites, temperature=0.25)
    base_attention = {n: 0.0 for n in cg.V}
    base_attention[student_name] = 0.15
    for pole in poles:
        base_attention[pole] = 0.08 * pole_values[pole]

    all_topic_nodes = []
    for course_index, course in enumerate(courses):
        features = course_features.get(course, {})
        result = comparison_results.get(course, {})
        course_id = f"course::{course_index+1}::{course}"
        cg.V.append(course_id)
        cg.X[course_id] = [
            float(result.get("predicted_grade", 0.5)),
            float(result.get("ite", 0.0)),
            float(features.get("C_vis", 0.5)),
            float(features.get("C_prac", 0.5)),
        ]
        cg.node_metadata[course_id] = {
            "type": "course",
            "label": course,
            "course": course,
            "ite": float(result.get("ite", 0.0)),
            "predicted_grade": float(result.get("predicted_grade", 0.5)),
            "recommended": course == best_course,
            "source_url": features.get("source_url", ""),
        }

        for context_id in context_nodes:
            cg.E.append({
                "from": context_id, "to": course_id, "relation": "contextual_course",
                "prob": 0.65, "is_recommended_path": course == best_course,
                "ite": float(result.get("ite", 0.0)),
            })

        match_scores = {
            "Visual": float(profile["visual"] * features.get("C_vis", 0.5)),
            "Sensing": float(profile["sensing"] * features.get("C_prac", 0.5)),
            "Active": float(profile["active"] * 0.5),
            "Global": float(profile["global"] * features.get("C_struct", 0.5)),
        }
        for pole, score in match_scores.items():
            cg.E.append({
                "from": pole, "to": course_id, "relation": "cognitive_course_alignment",
                "prob": float(np.clip(score, 0.0, 1.0)),
                "is_recommended_path": course == best_course,
                "ite": float(result.get("ite", 0.0)),
            })

        evidence = retrieved_courses.get(course, {})
        topics = _extract_three_course_topics(course, evidence, profile, llm)
        for extraction_error in evidence.get("topic_extraction_errors", [])[:5]:
            cg.add_reasoning_step(f"{course}: topic extraction diagnostic: {extraction_error}")
        for diagnostic in evidence.get("topic_extraction_diagnostics", [])[:3]:
            cg.add_reasoning_step(f"{course}: evidence retrieval diagnostic: {diagnostic}")
        for guard_rejection in evidence.get("prompt_guard_rejections", [])[:5]:
            cg.add_reasoning_step(f"{course}: Prompt Guard security rejection: {guard_rejection}")
        for guard_warning in evidence.get("prompt_guard_warnings", [])[:5]:
            cg.add_reasoning_step(f"{course}: Prompt Guard availability warning: {guard_warning}")
        for validation_warning in evidence.get("topic_validation_warnings", [])[:5]:
            cg.add_reasoning_step(f"{course}: topic evidence validation: {validation_warning}")
        cg.graph_rag_metadata["course_sources"][course] = {
            "source_url": evidence.get("source_url", features.get("source_url", "")),
            "source_backed": bool(evidence.get("course_specific_evidence_count", 0) or evidence.get("evidence_passages")),
            "source_document_available": bool(evidence.get("source_backed", False)),
            "course_specific_evidence_count": int(evidence.get("course_specific_evidence_count", len(evidence.get("evidence_passages", []) or []))),
            "topic_evidence_status": [t["evidence_status"] for t in topics],
            "seed_entities": evidence.get("seed_entities", []),
        }

        topic_scores = []
        topic_records = []
        for topic_index, topic in enumerate(topics, start=1):
            cognitive_alignment = (
                topic["visual_affinity"] * profile["visual"]
                + topic["practical_affinity"] * profile["sensing"]
                + topic["active_affinity"] * profile["active"]
                + topic["structured_affinity"] * profile["global"]
            ) / 4.0
            graph_support = float(np.clip(topic.get("graph_support", 0.0), 0.0, 1.0))
            evidence_confidence = float(np.clip(topic.get("evidence_confidence", 0.0), 0.0, 1.0))
            relevance_score = (0.75 * cognitive_alignment + 0.25 * graph_support) * evidence_confidence
            topic_scores.append(relevance_score)
            topic_records.append((topic_index, topic, cognitive_alignment, graph_support, evidence_confidence))

        topic_probabilities = _softmax(topic_scores, temperature=0.25)
        for (topic_index, topic, cognitive_alignment, graph_support, evidence_confidence), probability in zip(
            topic_records, topic_probabilities
        ):
            topic_id = f"topic::{course_index+1}::{topic_index}"
            all_topic_nodes.append(topic_id)
            cg.V.append(topic_id)
            cg.X[topic_id] = [
                topic["visual_affinity"],
                topic["practical_affinity"],
                topic["active_affinity"],
                topic["structured_affinity"],
            ]
            cg.node_metadata[topic_id] = {
                "type": "topic",
                "label": topic["topic"],
                "course": course,
                "description": topic["description"],
                "evidence": topic["evidence"],
                "evidence_quote": topic.get("evidence_quote", topic["evidence"]),
                "evidence_status": topic["evidence_status"],
                "evidence_confidence": evidence_confidence,
                "source_url": topic["source_url"],
                "source_page": topic.get("source_page"),
                "source_passage": topic.get("source_passage", ""),
                "matched_graph_entity": topic.get("matched_graph_entity", ""),
                "matched_text_unit_id": topic.get("matched_text_unit_id", ""),
                "cognitive_alignment": cognitive_alignment,
                "graph_support": graph_support,
                "relevance_score": relevance_score,
                "probability": float(probability),
            }
            cg.E.append({
                "from": course_id,
                "to": topic_id,
                "relation": "GraphRAG_retrieved_topic" if graph_support > 0 else "course_topic",
                "prob": float(probability),
                "evidence_confidence": evidence_confidence,
                "attention_weight": 0.0,
                "is_recommended_path": course == best_course,
                "source_url": topic["source_url"],
            })
            base_attention[topic_id] = float(course_priors[course_index]) * float(probability)
        base_attention[course_id] = float(course_priors[course_index])
        cg.add_reasoning_step(
            f"{course}: retrieved {len(evidence.get('graph_entities', []))} graph entities, "
            f"{len(evidence.get('graph_relationships', []))} local relationships; "
            f"constructed exactly 3 topic nodes."
        )
        for topic, probability in zip(topics, topic_probabilities):
            page_label = f", source page={topic.get('source_page')}" if topic.get("source_page") else ""
            quote = str(topic.get("evidence_quote", "")).strip()
            quote_label = f", quote=\"{quote[:180]}\"" if quote else ""
            entity_label = f", matched entity={topic.get('matched_graph_entity')}" if topic.get("matched_graph_entity") else ""
            unit_label = f", text unit={topic.get('matched_text_unit_id')}" if topic.get("matched_text_unit_id") else ""
            cg.add_reasoning_step(
                f"  Topic '{topic['topic']}': P(topic|learner,course)={probability:.3f}; "
                f"evidence={topic['evidence_status']}; evidence_confidence="
                f"{float(topic.get('evidence_confidence', 0.0)):.2f}"
                f"{page_label}{entity_label}{unit_label}{quote_label}."
            )
        for warning in (evidence.get("topic_validation_warnings", []) or [])[:5]:
            cg.add_reasoning_step(f"  Topic evidence validation: {warning}.")

    # Personalised graph attention is deterministic and reproducible.
    damping = float(os.environ.get("GRAPH_ATTENTION_DAMPING", "0.85"))
    damping = float(np.clip(damping, 0.0, 0.99))
    cg.a = _propagate_graph_attention(
        cg.V, cg.E, base_attention, damping=damping, steps=n_steps
    )
    for edge in cg.E:
        edge["attention_weight"] = float(cg.a.get(edge["to"], 0.0))

    cg.add_reasoning_step(
        f"Graph attention propagation completed: damping={damping:.2f}, "
        f"iterations={n_steps}; topic probabilities are normalized within each course."
    )
    cg.add_reasoning_step(
        "Final attention ranking: " + ", ".join(
            f"{cg.node_metadata.get(node, {}).get('label', node)} ({weight:.3f})"
            for node, weight in sorted(cg.a.items(), key=lambda item: item[1], reverse=True)[:10]
        )
    )
    cg.add_reasoning_step(
        f"Recommended course retained from the original causal inference module: {best_course}."
    )
    return cg


# SECTION 9: COMPREHENSIVE GRAPHRAG COGNITIVE GRAPH VISUALIZATION
def visualize_comparative_cognitive_graph(cg, profile, comparison_results,
                                          title="Comprehensive Cognitive Graph",
                                          save_files=False, filename_base="cognitive_graph",
                                          pdf_mode=False):
    """Render all learner, FSLSM, course and GraphRAG topic nodes."""
    G = nx.DiGraph()
    for node in cg.V:
        meta = cg.node_metadata.get(node, {})
        G.add_node(
            node,
            node_type=meta.get("type", "other"),
            label=meta.get("label", node),
            attention=float(cg.a.get(node, 0.0)),
            metadata=meta,
        )
    for edge in cg.E:
        G.add_edge(
            edge["from"], edge["to"],
            prob=float(edge.get("prob", 0.0)),
            attention_weight=float(edge.get("attention_weight", 0.0)),
            relation=edge.get("relation", ""),
            is_recommended_path=bool(edge.get("is_recommended_path", False)),
            ite=float(edge.get("ite", 0.0)),
        )

    student_nodes = [n for n, d in G.nodes(data=True) if d["node_type"] == "student"]
    context_nodes = [n for n, d in G.nodes(data=True) if d["node_type"] == "context"]
    pole_nodes = [n for n, d in G.nodes(data=True) if d["node_type"] == "pole"]
    course_nodes = [n for n, d in G.nodes(data=True) if d["node_type"] == "course"]
    topic_nodes = [n for n, d in G.nodes(data=True) if d["node_type"] == "topic"]

    # Hierarchical layout: learner -> context / FSLSM -> courses -> 3 topics per course.
    pos = {}
    if student_nodes:
        pos[student_nodes[0]] = (0.0, 4.0)

    if context_nodes:
        for i, node in enumerate(context_nodes):
            pos[node] = ((i - (len(context_nodes) - 1) / 2) * 2.0, 3.0)

    for i, node in enumerate(pole_nodes):
        pos[node] = ((i - (len(pole_nodes) - 1) / 2) * 2.1, 2.0)

    course_centres = {}
    for i, node in enumerate(course_nodes):
        x = (i - (len(course_nodes) - 1) / 2) * 5.0
        course_centres[node] = x
        pos[node] = (x, 0.6)

    for course_node, centre in course_centres.items():
        attached = [
            n for n in topic_nodes
            if G.has_edge(course_node, n)
        ]
        attached.sort(
            key=lambda n: G.nodes[n]["metadata"].get("probability", 0.0),
            reverse=True,
        )
        offsets = [-1.45, 0.0, 1.45]
        for i, node in enumerate(attached):
            pos[node] = (centre + offsets[i % 3], -1.25 - 0.12 * (i // 3))

    # Ensure any unexpected nodes remain visible.
    unpositioned = [n for n in G.nodes if n not in pos]
    for i, node in enumerate(unpositioned):
        pos[node] = (i * 0.8, -2.3)

    fig, ax = plt.subplots(
        figsize=(22, 15) if not pdf_mode else (19, 13),
        facecolor="white",
    )
    ax.set_facecolor("white")
    ax.axis("off")

    palette = {
        "student": ("#DFF2E1", "#1B5E20", 4100),
        "context": ("#E4EFFB", "#1D5D91", 2400),
        "pole": ("#EFE4F7", "#6A1B9A", 2600),
        "course": ("#DDEBFA", "#155A9C", 3300),
        "recommended_course": ("#FFF0C2", "#C45A00", 3900),
        "topic_grounded": ("#E1F4ED", "#147D59", 2200),
        "topic_inferred": ("#FFF0D8", "#B86A00", 2200),
        "other": ("#ECEFF1", "#455A64", 1500),
    }

    def draw_group(nodes, style_key, scale_by_attention=False):
        if not nodes:
            return
        face, border, base_size = palette[style_key]
        sizes = []
        for node in nodes:
            attention = G.nodes[node].get("attention", 0.0)
            sizes.append(
                max(950, base_size * (0.72 + min(1.0, attention * 8.0)))
                if scale_by_attention else base_size
            )
        nx.draw_networkx_nodes(
            G, pos, nodelist=nodes, node_color=face, edgecolors=border,
            node_size=sizes, linewidths=2.1, alpha=0.98, ax=ax,
        )

    draw_group(student_nodes, "student")
    draw_group(context_nodes, "context")
    draw_group(pole_nodes, "pole")
    recommended_nodes = [
        n for n in course_nodes
        if G.nodes[n]["metadata"].get("recommended", False)
    ]
    other_courses = [n for n in course_nodes if n not in recommended_nodes]
    draw_group(other_courses, "course")
    draw_group(recommended_nodes, "recommended_course")

    grounded_topics = [
        n for n in topic_nodes
        if "inferred" not in str(G.nodes[n]["metadata"].get("evidence_status", "")).lower()
        and "fallback" not in str(G.nodes[n]["metadata"].get("evidence_status", "")).lower()
    ]
    inferred_topics = [n for n in topic_nodes if n not in grounded_topics]
    draw_group(grounded_topics, "topic_grounded", scale_by_attention=True)
    draw_group(inferred_topics, "topic_inferred", scale_by_attention=True)

    for u, v, data in G.edges(data=True):
        recommended = data.get("is_recommended_path", False)
        nx.draw_networkx_edges(
            G, pos, edgelist=[(u, v)],
            width=2.8 if recommended else 1.35,
            alpha=0.82,
            edge_color="#C62828" if recommended else "#607D8B",
            style="solid" if recommended else "dashed",
            arrows=True, arrowsize=18, arrowstyle="-|>",
            connectionstyle="arc3,rad=0.035", ax=ax,
        )

    labels = {}
    for node, data in G.nodes(data=True):
        meta = data.get("metadata", {})
        node_type = data.get("node_type")
        if node_type == "student":
            labels[node] = f"{meta.get('label', node)}\nLearner profile"
        elif node_type == "context":
            labels[node] = str(meta.get("label", node))
        elif node_type == "pole":
            labels[node] = f"{meta.get('label', node)}\n{meta.get('score', 0):.2f}"
        elif node_type == "course":
            course = meta.get("course", meta.get("label", node))
            ite = meta.get("ite", 0.0)
            marker = "★ " if meta.get("recommended") else ""
            labels[node] = f"{marker}{course}\nITE: {ite:+.4f}"
        elif node_type == "topic":
            prob = meta.get("probability", 0.0)
            att = data.get("attention", 0.0)
            status_text = str(meta.get("evidence_status", "")).lower()
            evidence_tag = ("GR" if "graphrag-grounded" in status_text else
                            "SRC" if "curriculum-grounded" in status_text else "INF")
            labels[node] = (
                f"{meta.get('label', node)}\n"
                f"P={prob:.2f} | α={att:.3f} | {evidence_tag}"
            )
        else:
            labels[node] = str(meta.get("label", node))

    nx.draw_networkx_labels(
        G, pos, labels=labels, font_size=7.7 if pdf_mode else 8.5,
        font_weight="bold",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.72, "pad": 1.2},
        ax=ax,
    )

    edge_labels = {}
    for u, v, data in G.edges(data=True):
        if G.nodes[v].get("node_type") == "topic":
            edge_labels[(u, v)] = f"P={data.get('prob', 0):.2f}"
    if edge_labels:
        nx.draw_networkx_edge_labels(
            G, pos, edge_labels=edge_labels,
            font_size=7 if pdf_mode else 8,
            rotate=False, label_pos=0.53,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.7, "pad": 0.5},
            ax=ax,
        )

    legend = [
        plt.Rectangle((0, 0), 1, 1, facecolor=palette["student"][0],
                      edgecolor=palette["student"][1], label="Learner"),
        plt.Rectangle((0, 0), 1, 1, facecolor=palette["pole"][0],
                      edgecolor=palette["pole"][1], label="FSLSM cognitive dimension"),
        plt.Rectangle((0, 0), 1, 1, facecolor=palette["course"][0],
                      edgecolor=palette["course"][1], label="Candidate course"),
        plt.Rectangle((0, 0), 1, 1, facecolor=palette["recommended_course"][0],
                      edgecolor=palette["recommended_course"][1], label="Causal-AI recommended course"),
        plt.Rectangle((0, 0), 1, 1, facecolor=palette["topic_grounded"][0],
                      edgecolor=palette["topic_grounded"][1], label="GraphRAG/source-grounded topic"),
        plt.Rectangle((0, 0), 1, 1, facecolor=palette["topic_inferred"][0],
                      edgecolor=palette["topic_inferred"][1], label="Inferred / fallback topic"),
        Line2D([0], [0], color="#C62828", lw=2.5, label="Recommended path"),
        Line2D([0], [0], color="#607D8B", lw=1.5, linestyle="dashed", label="Other graph paths"),
    ]
    ax.legend(handles=legend, loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8.5)

    metadata = cg.graph_rag_metadata or {}
    status = (
        f"Microsoft GraphRAG indexed: {metadata.get('entity_count', 0)} entities / "
        f"{metadata.get('relationship_count', 0)} relationships"
        if metadata.get("indexed") else
        "GraphRAG index unavailable — inferred topics are explicitly marked"
    )
    ax.set_title(
        f"{title}\n{status}\n"
        "P = topic relevance probability within its course | α = propagated graph attention",
        fontsize=13 if pdf_mode else 15, fontweight="bold", pad=22,
    )
    plt.tight_layout()
    if save_files:
        plt.savefig(f"{filename_base}.png", dpi=300, bbox_inches="tight", facecolor="white")
    return fig


# SECTION 10: CAUSAL ANALYSIS
REQUIRED_NUMERIC_COLS = ['visual', 'sensing', 'active', 'global',
                          'prior_gpa', 'C_vis', 'C_prac', 'C_struct', 'final_grade']


def clean_dataset(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
    original_len = len(df)
    diag = {}
    if 'Timestamp' in df.columns:
        before = len(df)
        df = df[df['Timestamp'].astype(str).str.strip() != 'Timestamp']
        diag['header_rows_dropped'] = before - len(df)
    if 'Student_ID' in df.columns:
        before = len(df)
        df = df[df['Student_ID'].astype(str).str.strip() != 'Student_ID']
        diag['student_id_header_dropped'] = before - len(df)
    before = len(df)
    df = df.drop_duplicates()
    diag['duplicates_dropped'] = before - len(df)
    for col in REQUIRED_NUMERIC_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    before = len(df)
    df = df.dropna(subset=[c for c in REQUIRED_NUMERIC_COLS if c in df.columns])
    diag['nan_rows_dropped'] = before - len(df)
    for col in ['visual', 'sensing', 'active', 'global',
                'C_vis', 'C_prac', 'C_struct', 'final_grade']:
        if col in df.columns:
            df[col] = df[col].clip(0.0, 1.0)
    if 'prior_gpa' in df.columns:
        df['prior_gpa'] = df['prior_gpa'].clip(0.0, 4.0)
    diag['original_len'] = original_len
    diag['cleaned_len'] = len(df)
    diag['total_dropped'] = original_len - len(df)
    return df.reset_index(drop=True), diag


def get_comparative_analysis(profile, course_features, llm, student_country="Pakistan",
                              student_university=None):
    dataset_path = os.path.join(BASE_DIR, "CogNet_Advisory_Data.csv")
    if not os.path.exists(dataset_path):
        st.error(f"Dataset `CogNet_Advisory_Data.csv` not found at {dataset_path}.")
        st.stop()

    try:
        df = pd.read_csv(dataset_path, on_bad_lines='skip', low_memory=False)
        df.rename(columns={
            'Visual': 'visual', 'Sensing': 'sensing', 'Active': 'active',
            'Global': 'global', 'GPA': 'prior_gpa',
            'Course_Taken': 'course_taken', 'Final_Grade': 'final_grade'
        }, inplace=True)
    except Exception as e:
        st.error(f"Error reading the dataset: {e}")
        st.stop()
    for col in REQUIRED_NUMERIC_COLS:
        if col not in df.columns:
            st.error(f"Column '{col}' not found in dataset.")
            st.stop()
    df, diag = clean_dataset(df)

    with st.expander("🔍 Dataset Diagnostic Information", expanded=False):
        st.write(f"**Rows**: {diag['original_len']} → **{diag['cleaned_len']}** "
                 f"({diag['total_dropped']} dropped)")
        for k, label in [('header_rows_dropped', 'Corrupt embedded header rows'),
                         ('student_id_header_dropped', 'Corrupt Student_ID header rows'),
                         ('duplicates_dropped', 'Duplicate rows'),
                         ('nan_rows_dropped', 'Rows with NaN modeling values')]:
            if diag.get(k):
                st.write(f"- {label}: **{diag[k]}**")
        st.write(f"- `C_vis` range: {df['C_vis'].min():.3f} – {df['C_vis'].max():.3f} "
                 f"(std = {df['C_vis'].std():.4f})")
        st.write(f"- `final_grade` range: {df['final_grade'].min():.3f} – "
                 f"{df['final_grade'].max():.3f}")
        if df['C_vis'].std() < 0.05:
            st.warning("⚠ `C_vis` has very low variation. DML may produce attenuated estimates.")

    avg_vis = df['C_vis'].mean()
    avg_prac = df['C_prac'].mean()
    avg_struct = df['C_struct'].mean()

    X = df[['visual', 'sensing', 'active', 'global']].values
    T = df['C_vis'].values
    Y = df['final_grade'].values
    W = df[['prior_gpa']].values

    dml = None
    dml_model_name = "None"
    rscore_val = None
    try:
        dml = CausalForestDML(
            model_y=RandomForestRegressor(n_estimators=100, min_samples_leaf=10,
                                          max_depth=5, random_state=42, n_jobs=-1),
            model_t=RandomForestRegressor(n_estimators=100, min_samples_leaf=10,
                                          max_depth=5, random_state=42, n_jobs=-1),
            discrete_treatment=False, cv=3, n_estimators=300,
            min_samples_leaf=20, max_depth=5, random_state=42, inference=True)
        dml.fit(Y, T, X=X, W=W)
        dml_model_name = "CausalForestDML"
    except Exception as e:
        st.warning(f"CausalForestDML failed ({e}). Trying LinearDML.")
        try:
            dml = LinearDML(
                model_y=GradientBoostingRegressor(),
                model_t=GradientBoostingRegressor(),
                discrete_treatment=False, cv=5)
            dml.fit(Y, T, X=X, W=W)
            dml_model_name = "LinearDML"
        except Exception as e2:
            st.error(f"Both DML models failed. ({e2})")
            dml = None
            dml_model_name = "Legacy"

    if dml is not None:
        try:
            scorer = RScorer(
                model_y=RandomForestRegressor(n_estimators=50, max_depth=5,
                                              min_samples_leaf=10, random_state=42, n_jobs=-1),
                model_t=RandomForestRegressor(n_estimators=50, max_depth=5,
                                              min_samples_leaf=10, random_state=42, n_jobs=-1),
                discrete_treatment=False, cv=3)
            scorer.fit(Y, T, X=X, W=W)
            rscore_val = scorer.score(dml)
        except Exception:
            rscore_val = None

    student_X = np.array([[profile['visual'], profile['sensing'],
                           profile['active'], profile['global']]])
    if dml is not None:
        cate = float(dml.effect(student_X)[0])
        try:
            lo, hi = dml.effect_interval(student_X, alpha=0.05)
            cate_lo, cate_hi = float(lo[0]), float(hi[0])
        except Exception:
            cate_lo, cate_hi = cate, cate
    else:
        cate, cate_lo, cate_hi = 0.0, 0.0, 0.0

    if rscore_val is not None:
        if rscore_val < 0:
            st.warning(f"⚠ **R-Score = {rscore_val:.4f}** (negative). "
                       f"The CATE model has poor out-of-sample fit; do not interpret its estimates as reliable causal evidence.")
        elif rscore_val < 0.05:
            st.warning(f"⚠ **R-Score = {rscore_val:.4f}** (very low). "
                       f"The model provides little evidence of reliable treatment-effect heterogeneity. "
                       f"Treat CATE/ITE values as exploratory, not decision-grade causal estimates.")
        else:
            st.info(f"R-Score = {rscore_val:.4f}. Interpret alongside confidence intervals and validation diagnostics.")
    st.caption(f"CATE model: **{dml_model_name}** | CATE = {cate:+.4f} "
               f"(95% CI: [{cate_lo:+.4f}, {cate_hi:+.4f}])")

    results = {}
    best_course, best_ite = None, -np.inf
    for cname, feats in course_features.items():
        # Base Grade Calculation
        legacy_y = (0.5 + 0.3 * profile['visual'] * feats.get('C_vis', 0.5)
                    + 0.2 * profile['sensing'] * feats.get('C_prac', 0.5)
                    + 0.1 * profile['global'] * feats.get('C_struct', 0.5))
        
        legacy_baseline = (0.5 + 0.3 * profile['visual'] * avg_vis
                           + 0.2 * profile['sensing'] * avg_prac
                           + 0.1 * profile['global'] * avg_struct)
        legacy_ite = legacy_y - legacy_baseline
        
        # ITE (Impact) Calculation
        delta_vis = feats.get('C_vis', 0.5) - avg_vis
        causal_ite = cate * delta_vis
        if abs(causal_ite) < 1e-6:
            causal_ite = 0.0
        
        # Final Grade
        predicted_grade = max(0, min(1, legacy_y + causal_ite))
        
        src_url = feats.get('source_url', 'Unknown')
        src_type, src_label = detect_course_source(src_url, student_country, student_university)
        
        results[cname] = {
            'ite': causal_ite, 'cate': cate, 'cate_ci': (cate_lo, cate_hi),
            'legacy_ite': legacy_ite, 'predicted_grade': predicted_grade,
            'base_grade': legacy_y, 'C_vis': feats.get('C_vis', 0.5),
            'C_prac': feats.get('C_prac', 0.5), 'C_struct': feats.get('C_struct', 0.5),
            'credit_hours': feats.get('credit_hours', 'Unknown'),
            'source_type': src_type, 'source_label': src_label,
            'source_url': src_url, 'rscore': rscore_val,
            'dataset_avg_visual': float(avg_vis),
        }
        if causal_ite > best_ite:
            best_ite, best_course = causal_ite, cname

    ite_vals = [d['ite'] for d in results.values()]
    all_eq = all(abs(i - ite_vals[0]) < 0.0005 for i in ite_vals)
    all_near_zero = all(abs(i) < 0.005 for i in ite_vals)

    def describe_course(f):
        v, p, s = f.get('C_vis', 0.5), f.get('C_prac', 0.5), f.get('C_struct', 0.5)
        cr = f.get('credit_hours', 'Unknown')
        if p > 0.7:
            nat = "practical-heavy (hands-on, lab-based)"
        elif v > 0.7:
            nat = "visual-heavy (theory with diagrams, visual aids)"
        elif s > 0.7:
            nat = "structured (well-organised, step-by-step)"
        else:
            nat = "balanced in content delivery"
        lab = "with a lab component" if str(cr).endswith("+1") else "without a lab component"
        return nat, lab, cr

    best_nat, best_lab, best_cred = describe_course(course_features[best_course])
    profile_text = (f"Visual: {profile['visual']:.2f}, Sensing (Practical): {profile['sensing']:.2f}, "
                    f"Active: {profile['active']:.2f}, Global: {profile['global']:.2f}")
    best_src_label = results[best_course].get('source_label', '')
    best_src_type = results[best_course].get('source_type', 'semantic')
    best_feats = course_features[best_course]
    comp = get_course_content_comparison(best_course, best_src_type, best_feats)
    resources = get_learning_resources(best_course)
    res_text = "\n".join(f"- {p}: {', '.join(c)}" for p, c in resources.items())

    # Calculate percentages and explicitly build the logic string
    best_ite_pct = best_ite * 100
    min_ite_pct = min(ite_vals) * 100
    max_ite_pct = max(ite_vals) * 100
    cate_lo_pct = cate_lo * 100
    cate_hi_pct = cate_hi * 100
    
    base_grade_val = results[best_course]['base_grade']
    pred_grade_val = results[best_course]['predicted_grade']

    logical_breakdown = (
        f"1. Base Grade = 0.5 + (0.3 * Your Visual ({profile['visual']:.2f}) * Course Visual ({best_feats.get('C_vis', 0.5):.2f})) "
        f"+ (0.2 * Your Sensing ({profile['sensing']:.2f}) * Course Practical ({best_feats.get('C_prac', 0.5):.2f})) "
        f"+ (0.1 * Your Global ({profile['global']:.2f}) * Course Structured ({best_feats.get('C_struct', 0.5):.2f})) = {base_grade_val:.3f}.\n"
        f"2. Predicted Impact (ITE) = CATE ({cate:+.4f}) * (Course Visual ({best_feats.get('C_vis', 0.5):.2f}) - Dataset Avg Visual ({avg_vis:.2f})) = {best_ite:+.4f} ({best_ite_pct:+.2f}%).\n"
        f"3. Final Predicted Grade = Base Grade ({base_grade_val:.3f}) + Impact ({best_ite:+.4f}) = {pred_grade_val:.3f}."
    )

    note = ""
    if rscore_val is not None and rscore_val < 0.05:
        note = (f"CAUSAL MODEL RELIABILITY WARNING: R-Score = {rscore_val:.4f}, which is very low. "
                f"The estimated CATE/ITE values are exploratory and should not be interpreted as reliable "
                f"individual causal effects. The course recommendation should be understood primarily as "
                f"a learning-profile/content-alignment recommendation, not a demonstrated grade-improvement effect. "
                f"95% CI for CATE = [{cate_lo:+.4f}, {cate_hi:+.4f}]. "
                f"All course grade-impact estimates must be interpreted cautiously.")
    elif all_near_zero:
        note = (f"All predicted grade impacts are very close to zero (range "
                f"[{min_ite_pct:+.2f}%, {max_ite_pct:+.2f}%], 95% CI for CATE = "
                f"[{cate_lo_pct:+.2f}%, {cate_hi_pct:+.2f}%]). After controlling for prior GPA and "
                f"FSLSM dimensions, visual content of the available courses has minimal "
                f"impact on final grades. The recommendation is therefore driven primarily "
                f"by alignment between your FSLSM profile and each course's pedagogical features.")
    elif all_eq:
        note = (f"All courses have very similar predicted grade impacts (≈ {ite_vals[0]:+.4f} or {ite_vals[0]*100:+.2f}%). "
                f"Causal benefit is comparable; recommendation is based on best learning-style "
                f"match and content alignment.")
    elif best_ite < 0:
        note = (f"The predicted grade impact is slightly negative ({best_ite:+.4f}, translating to "
                f"{best_ite_pct:+.2f}%). This means the predicted grade impact is a minor "
                f"decrease, primarily because the course's visual content is below the dataset average, "
                f"even though the underlying trend (CATE) is positive ({cate:+.4f}). The 95% CI "
                f"[{cate_lo_pct:+.2f}%, {cate_hi_pct:+.2f}%] includes zero, meaning the effect is "
                f"statistically indistinguishable from no effect. This course is still the least "
                f"negative option and aligns best with your learning style.")
    elif abs(best_ite) < 0.005:
        note = (f"Predicted grade impact is approximately zero ({best_ite:+.4f} or {best_ite_pct:+.2f}%), "
                f"indicating neutral expected impact. Recommendation is driven by optimal "
                f"learning-style alignment.")
    else:
        note = (f"Predicted grade impact is positive ({best_ite:+.4f} or {best_ite_pct:+.2f}%), "
                f"suggesting a modest expected grade improvement.")

    try:
        cp = ChatPromptTemplate.from_messages([
            SystemMessage(content=(
                f"You are a learning analytics advisor. Causal analysis ({dml_model_name}, "
                f"adjusting for prior GPA) determined best course '{best_course}' "
                f"with Causal ITE = {best_ite:+.4f} (which is {best_ite_pct:+.2f}% in final grade).\n\n"
                f"Model diagnostics: R-Score = "
                f"{f'{rscore_val:.4f}' if rscore_val is not None else 'N/A'}, "
                f"CATE = {cate:+.4f} (95% CI: [{cate_lo:+.4f}, {cate_hi:+.4f}]).\n\n"
                f"Student Profile: {profile_text}\n"
                f"Best course: Credits = {best_cred}, {best_nat}, {best_lab}. "
                f"Source: {best_src_label}\n\n"
                f"Content comparison: {json.dumps(comp)}\n"
                f"Resources: {res_text}\n\n"
                f"IMPORTANT NOTE:\n{note}\n\n"
                f"LOGICAL BREAKDOWN:\n{logical_breakdown}\n\n"
                f"Write a clear, layman-friendly explanation (5-7 sentences). Assume the student "
                f"does not know statistical jargon. Instead of saying 'ITE' or 'CATE', use "
                f"'predicted grade impact'. You MUST explicitly include the LOGICAL BREAKDOWN provided above "
                f"in your response so the student sees exactly how their grade was calculated. "
                f"Explain that a value like {best_ite_pct:+.2f}% means a very tiny (practically zero) "
                f"change in their expected grade. Emphasize that the recommendation is based mainly on "
                f"how well the course fits their learning style (Visual, Sensing, etc.), not just the grade impact. "
                f"Be encouraging and transparent. Do not use formatting like asterisks or markdown."
            )),
            HumanMessage(content=f"Student: {profile_text}\n"
                                f"Results: {json.dumps({k: {kk: vv for kk, vv in v.items() if kk != 'cate_ci'} for k, v in results.items()}, indent=2)}\n"
                                f"Best: {best_course} (ITE={best_ite:+.4f} or {best_ite_pct:+.2f}%, Grade={results[best_course]['predicted_grade']:.3f})\n"
                                f"Note: {note}\nLogical Breakdown: {logical_breakdown}")
        ])
        final_exp = safe_llm_call(cp | llm | StrOutputParser(), {})
    except Exception:
        final_exp = (f"Based on causal analysis ({dml_model_name}), **{best_course}** is recommended "
                     f"(Predicted Grade Impact = {best_ite:+.4f} or {best_ite_pct:+.2f}%). {note} Course is {best_nat} "
                     f"and {best_lab}, fitting your profile ({profile_text}). {logical_breakdown} "
                     f"Supplementary: {', '.join(resources.keys())}.")

    return best_course, results, final_exp, df


# SECTION 11: CROSS-VALIDATION
def run_cross_validation_with_baselines(df, n_splits=5):
    feature_cols = ['visual', 'sensing', 'active', 'global', 'prior_gpa',
                    'C_vis', 'C_prac', 'C_struct']
    X = df[feature_cols].values
    y = df['final_grade'].values
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    results = {
        'Linear Regression': {'rmse': [], 'mae': [], 'r2': []},
        'Ridge Regression': {'rmse': [], 'mae': [], 'r2': []},
        'Random Forest': {'rmse': [], 'mae': [], 'r2': []},
        'Double ML': {'rmse': [], 'mae': [], 'r2': []},
    }
    dml_errors = []
    for fold, (tr, te) in enumerate(kf.split(X)):
        Xtr, Xte = X[tr], X[te]
        ytr, yte = y[tr], y[te]
        for name, model in [('Linear Regression', LinearRegression()),
                            ('Ridge Regression', Ridge(alpha=1.0, random_state=42))]:
            model.fit(Xtr, ytr)
            pred = model.predict(Xte)
            results[name]['rmse'].append(np.sqrt(mean_squared_error(yte, pred)))
            results[name]['mae'].append(mean_absolute_error(yte, pred))
            results[name]['r2'].append(r2_score(yte, pred))
        rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
        rf.fit(Xtr, ytr)
        prf = rf.predict(Xte)
        results['Random Forest']['rmse'].append(np.sqrt(mean_squared_error(yte, prf)))
        results['Random Forest']['mae'].append(mean_absolute_error(yte, prf))
        results['Random Forest']['r2'].append(r2_score(yte, prf))
        try:
            Xdml_tr = df.iloc[tr][['visual', 'sensing', 'active', 'global']].values
            Ttr = df.iloc[tr]['C_vis'].values
            Ytr = df.iloc[tr]['final_grade'].values
            Wtr = df.iloc[tr][['prior_gpa']].values
            if np.std(Ttr) < 1e-6:
                raise ValueError(f"Fold {fold}: C_vis constant")
            dml = LinearDML(
                model_y=GradientBoostingRegressor(n_estimators=50, random_state=42),
                model_t=GradientBoostingRegressor(n_estimators=50, random_state=42),
                discrete_treatment=False, cv=2)
            dml.fit(Ytr, Ttr, X=Xdml_tr, W=Wtr)
            Xdml_te = df.iloc[te][['visual', 'sensing', 'active', 'global']].values
            cate_te = dml.effect(Xdml_te)
            avg_vis = df['C_vis'].mean()
            base = Ridge(alpha=1.0, random_state=42).fit(Xtr, ytr)
            pred_base = base.predict(Xte)
            pred_dml = []
            for pos, (_, row) in enumerate(df.iloc[te].iterrows()):
                adj = cate_te[pos] * (row['C_vis'] - avg_vis)
                pred_dml.append(np.clip(pred_base[pos] + adj, 0, 1))
            pred_dml = np.array(pred_dml)
            results['Double ML']['rmse'].append(np.sqrt(mean_squared_error(yte, pred_dml)))
            results['Double ML']['mae'].append(mean_absolute_error(yte, pred_dml))
            results['Double ML']['r2'].append(r2_score(yte, pred_dml))
        except Exception as e:
            dml_errors.append(f"Fold {fold}: {type(e).__name__} – {str(e)}")
            continue
    summary = {}
    for m, met in results.items():
        if met['rmse']:
            summary[m] = {
                'RMSE (↓)': f"{np.mean(met['rmse']):.4f} ± {np.std(met['rmse']):.4f}",
                'MAE (↓)': f"{np.mean(met['mae']):.4f} ± {np.std(met['mae']):.4f}",
                'R2 (↑)': f"{np.mean(met['r2']):.4f} ± {np.std(met['r2']):.4f}",
            }
        else:
            summary[m] = {'RMSE (↓)': 'N/A', 'MAE (↓)': 'N/A', 'R2 (↑)': 'N/A'}
    if dml_errors:
        st.warning("Double ML failed on some folds:")
        for err in dml_errors:
            st.write(f"- {err}")
    return pd.DataFrame(summary).T


# SECTION 12: PDF REPORT
def generate_pdf_report(profile, comparison_results, explanation, cg, simple_fig,
                        student_name, country, degree, semester, university,
                        courses, course_features, logo_path=None):
    buffer = BytesIO()
    TOTAL_PAGES = 7

    def new_page():
        fig, ax = plt.subplots(figsize=(8.5, 11))
        ax.axis("off")
        return fig, ax

    def footer(fig, n):
        plt.figtext(0.5, 0.01, f"Page {n} of {TOTAL_PAGES}", ha='center', fontsize=9)

    def draw_table(ax, y, title, headers, data, col_widths,
                   title_fs=12, data_fs=8, bbox_w=0.9, row_h=0.038):
        ax.text(0.5, y, title, fontsize=title_fs, fontweight='bold',
                ha='center', va='top', transform=ax.transAxes)
        ty = y - 0.04
        
        # FIX: Auto-wrap text to prevent overlapping
        wrapped_data = []
        max_lines = 1
        for row in data:
            wrapped_row = []
            for i, cell in enumerate(row):
                # Estimate character width based on column width
                wrap_width = max(10, int(col_widths[i] * 60))
                wc = textwrap.fill(str(cell), width=wrap_width, 
                                   break_long_words=True, break_on_hyphens=True)
                lines = wc.count('\n') + 1
                if lines > max_lines:
                    max_lines = lines
                wrapped_row.append(wc)
            wrapped_data.append(wrapped_row)
            
        n_rows = len(wrapped_data) + 1
        # Dynamically adjust row height if multi-line
        actual_row_h = max(0.03, row_h * (max_lines / 1.5)) 
        table_h = max(0.10, actual_row_h * n_rows)
        
        colours = [['#d3d3d3'] * len(headers)] + \
                  [['white'] * len(headers) for _ in range(len(wrapped_data))]
        t = ax.table(cellText=[headers] + wrapped_data, loc='center',
                     bbox=[0.5 - bbox_w/2, ty - table_h, bbox_w, table_h],
                     cellColours=colours, colWidths=col_widths)
        t.auto_set_font_size(False)
        t.set_fontsize(data_fs)
        t.scale(1, 1.2)
        for c in range(len(headers)):
            t[(0, c)].set_text_props(fontweight='bold', ha='center')
        return ty - table_h - 0.05

    def truncate_middle(s, length=40):
        if len(s) <= length:
            return s
        return s[:length//2] + "..." + s[-length//2:]

    def justify_text(text, width=85):
        lines = textwrap.wrap(text, width=width)
        justified_lines = []
        for i, line in enumerate(lines):
            if i == len(lines) - 1:
                justified_lines.append(line)
                continue
            words = line.split()
            if len(words) <= 1:
                justified_lines.append(line)
                continue
            total_chars = sum(len(w) for w in words)
            total_spaces_needed = width - total_chars
            space_per_gap = total_spaces_needed // (len(words) - 1)
            extra_spaces = total_spaces_needed % (len(words) - 1)
            
            justified = words[0]
            for j in range(1, len(words)):
                spaces = space_per_gap + (1 if j <= extra_spaces else 0)
                justified += " " * spaces + words[j]
            justified_lines.append(justified)
        return "\n".join(justified_lines)

    with PdfPages(buffer) as pdf:
        # ---------------- PAGE 1: Header + Profile + Recommendation + Logic ----------------
        fig, ax = new_page()
        lp = False
        if logo_path and os.path.exists(logo_path):
            try:
                img = Image.open(logo_path).convert('RGB')
                img.thumbnail((120, 120))
                ax.imshow(img, extent=[0.05, 0.05 + 120/850, 0.92, 0.92 + 120/1100],
                          aspect='auto', zorder=10, transform=ax.transAxes)
                lp = True
            except Exception:
                pass
        ys = 0.88 if lp else 0.95
        ax.text(0.05, ys, "CogNet Advisor Report", fontsize=18, fontweight='bold',
                ha='left', va='top', transform=ax.transAxes)
        ax.text(0.05, ys - 0.04,
                "Cognitive Graph-Based Personalized Course Recommendation using FSLSM",
                fontsize=11, ha='left', va='top', transform=ax.transAxes)
        ax.text(0.05, ys - 0.08, "="*70, fontsize=10, ha='left', va='top',
                transform=ax.transAxes)
        iy = ys - 0.15
        for i, line in enumerate([f"Student: {student_name}", f"Country: {country}",
                                  f"Degree: {degree}", f"Year: {semester}",
                                  f"University: {university if university else 'N/A'}"]):
            ax.text(0.05, iy - i*0.04, line, fontsize=11, ha='left', va='top',
                    transform=ax.transAxes)
        yp = iy - 5*0.04 - 0.06

        prof_data = [[k.title(), f"{profile[k]:.3f}"]
                     for k in ['visual', 'verbal', 'sensing', 'intuitive',
                               'active', 'reflective', 'global', 'sequential']]
        yp = draw_table(ax, yp, "LEARNING STYLE PROFILE",
                        ["Style", "Score"], prof_data, [0.5, 0.5])

        d = comparison_results[cg.best_course]
        iv = d.get('ite', 0.0)
        if abs(iv) < 1e-6: iv = 0.0
        iv_pct = iv * 100
        rec = [["Course", cg.best_course],
               ["Predicted Grade Impact", f"{iv:+.4f} ({iv_pct:+.2f}%)"],
               ["Final Predicted Grade", f"{d.get('predicted_grade', 0):.3f}"],
               ["Credit Hours", d.get('credit_hours', 'Unknown')],
               ["Source", d.get('source_label', '')]]
        if d.get('rscore') is not None:
            rec.append(["R-Score (CATE model)", f"{d['rscore']:+.4f}"])
        yp = draw_table(ax, yp, "RECOMMENDED COURSE", ["Attribute", "Value"],
                   rec, [0.5, 0.5])

        logic_data = [
            ["Base Grade (0.5 + profile*features)", f"{d.get('base_grade', 0.5):.3f}"],
            ["Course Visual Score (C_vis)", f"{d.get('C_vis', 0.5):.2f}"],
            ["Dataset Avg Visual Score", f"{d.get('dataset_avg_visual', 0.5):.3f}"],
            ["CATE (Avg effect)", f"{d.get('cate', 0):+.4f}"],
            ["Predicted Grade Impact (ITE)", f"{iv:+.4f} ({iv_pct:+.2f}%)"],
            ["Final Predicted Grade", f"{d.get('predicted_grade', 0):.3f}"]
        ]
        # Renamed to LOGICAL BREAKDOWN
        draw_table(ax, yp, "LOGICAL BREAKDOWN", ["Variable", "Value"],
                   logic_data, [0.6, 0.4], data_fs=8)

        footer(fig, 1)
        pdf.savefig(fig, dpi=150, bbox_inches='tight')
        plt.close(fig)

        # ---------------- PAGE 2: Match + ITE ----------------
        fig, ax = new_page()
        ax.text(0.05, 0.95, "LEARNING STYLE MATCH & ITE COMPARISON",
                fontsize=14, fontweight='bold', ha='left', va='top', transform=ax.transAxes)
        bf = course_features[cg.best_course]
        match_data = [
            ["Visual", f"{profile['visual']:.2f}",
             f"{bf.get('C_vis', 0.5):.2f}",
             f"{profile['visual']*bf.get('C_vis', 0.5):.2f}"],
            ["Sensing (Practical)", f"{profile['sensing']:.2f}",
             f"{bf.get('C_prac', 0.5):.2f}",
             f"{profile['sensing']*bf.get('C_prac', 0.5):.2f}"],
            ["Global (Structured)", f"{profile['global']:.2f}",
             f"{bf.get('C_struct', 0.5):.2f}",
             f"{profile['global']*bf.get('C_struct', 0.5):.2f}"],
            ["Active (proxy)", f"{profile['active']:.2f}", "0.50",
             f"{profile['active']*0.5:.2f}"],
        ]
        yp = 0.88
        yp = draw_table(ax, yp, "LEARNING STYLE MATCH (Primary Poles)",
                        ["Pole", "Your Score", "Course Feature", "Match"],
                        match_data, [0.28, 0.22, 0.25, 0.25])

        ite_data = []
        for c, dd in comparison_results.items():
            m = "*" if c == cg.best_course else " "
            v = dd.get('ite', 0.0)
            if abs(v) < 1e-6: v = 0.0
            v_pct = v * 100
            ite_data.append([f"{m} {c}", f"{dd.get('C_vis', 0.5):.2f}", 
                             f"{dd.get('base_grade', 0.5):.3f}",
                             f"{v:+.4f}", f"{v_pct:+.2f}%",
                             f"{dd.get('predicted_grade', 0):.3f}"])
        
        draw_table(ax, yp, "COMPARATIVE ITE RESULTS",
                   ["Course", "C_vis", "Base Grade", "Impact (ITE)", "Impact (%)", "Final Grade"],
                   ite_data, [0.25, 0.15, 0.15, 0.15, 0.15, 0.15], data_fs=7)
        footer(fig, 2)
        pdf.savefig(fig, dpi=150, bbox_inches='tight')
        plt.close(fig)

        # ---------------- PAGE 3: Sources + Resources ----------------
        fig, ax = new_page()
        ax.text(0.05, 0.95, "SOURCE TRACEABILITY & LEARNING RESOURCES",
                fontsize=14, fontweight='bold', ha='left', va='top', transform=ax.transAxes)
        sd = []
        for c, dd in comparison_results.items():
            raw = dd.get('source_url', '')
            url = clean_source_url(raw)
            if url and url.lower().startswith('http'):
                url_disp = truncate_middle(url, length=34)
                pdf_status = "Retrieved"
            else:
                url_disp = "(semantic fallback — no URL)"
                pdf_status = "Not available"
            course_meta = cg.graph_rag_metadata.get("course_sources", {}).get(c, {})
            topic_nodes = [meta for meta in cg.node_metadata.values()
                           if meta.get("type") == "topic" and meta.get("course") == c]
            grounded_count = sum(
                1 for meta in topic_nodes
                if "inferred" not in str(meta.get("evidence_status", "")).lower()
                and "fallback" not in str(meta.get("evidence_status", "")).lower()
            )
            evidence_pages = sorted({
                str(meta.get("source_page")) for meta in topic_nodes if meta.get("source_page")
            })
            evidence_label = f"{grounded_count}/3 grounded"
            if evidence_pages:
                evidence_label += " | p." + ",".join(evidence_pages)
            elif grounded_count == 0:
                evidence_label = "0/3 | no page evidence"
            sd.append([c, url_disp, dd.get('source_label', ''), pdf_status, evidence_label])
        yp = 0.88
        yp = draw_table(ax, yp, "SCRAPED SOURCES & TOPIC EVIDENCE",
                        ["Course", "Source URL", "Source Type", "Status", "Topic evidence"],
                        sd, [0.19, 0.29, 0.17, 0.13, 0.22], data_fs=6.8)
        
        ax.text(0.5, yp, "SUGGESTED LEARNING RESOURCES",
                fontsize=12, fontweight='bold', ha='center', va='top', transform=ax.transAxes)
        yp -= 0.05
        
        resources_urls = get_learning_resources_with_urls(cg.best_course)
        for plat, courses_list in resources_urls.items():
            ax.text(0.06, yp, f"▸ {plat}", fontsize=9, fontweight='bold',
                    ha='left', va='top', transform=ax.transAxes, color='#1565C0')
            yp -= 0.025
            for cn, _ in courses_list:
                ax.text(0.10, yp, f"• {cn}", fontsize=8, ha='left', va='top',
                        transform=ax.transAxes)
                yp -= 0.022
            yp -= 0.010
        footer(fig, 3)
        pdf.savefig(fig, dpi=150, bbox_inches='tight')
        plt.close(fig)

        # ---------------- PAGE 4: Multi-Course Overlay ----------------
        simple_fig.tight_layout()
        plt.figtext(0.5, 0.01, f"Page 4 of {TOTAL_PAGES}", ha='center', fontsize=9)
        pdf.savefig(simple_fig, dpi=150, bbox_inches='tight')
        plt.close(simple_fig)

        # ---------------- PAGE 5: Comprehensive Graph ----------------
        try:
            cf = visualize_comparative_cognitive_graph(
                cg, profile, comparison_results,
                title=f"Comprehensive Cognitive Graph: {student_name}",
                save_files=False, pdf_mode=True)
            cf.tight_layout()
            plt.figtext(0.5, 0.01, f"Page 5 of {TOTAL_PAGES}", ha='center', fontsize=9)
            pdf.savefig(cf, dpi=150, bbox_inches='tight')
            plt.close(cf)
        except Exception as e:
            fig, ax = new_page()
            ax.text(0.5, 0.5, f"Graph rendering failed: {e}\n"
                              f"See reasoning trace on Page 6.",
                    ha='center', va='center', fontsize=11, transform=ax.transAxes)
            footer(fig, 5)
            pdf.savefig(fig, dpi=150, bbox_inches='tight')
            plt.close(fig)

        # ---------------- PAGE 6: Reasoning Trace ----------------
        fig, ax = new_page()
        ax.text(0.05, 0.95, "REASONING TRACE",
                fontsize=14, fontweight='bold', ha='left', va='top', transform=ax.transAxes)
        trace_lines = []
        for line in cg.reasoning_trace:
            for wrapped in textwrap.wrap(line, width=105):
                trace_lines.append(wrapped)
        trace_text = "\n".join(trace_lines[:45])
        ax.text(0.05, 0.90, trace_text, fontsize=7.5, ha='left', va='top',
                transform=ax.transAxes, fontfamily='monospace')
        footer(fig, 6)
        pdf.savefig(fig, dpi=150, bbox_inches='tight')
        plt.close(fig)

        # ---------------- PAGE 7: Master Explanation ----------------
        fig, ax = new_page()
        ax.text(0.05, 0.95, "MASTER CAUSAL EXPLANATION",
                fontsize=14, fontweight='bold', ha='left', va='top', transform=ax.transAxes)
        
        justified_expl = justify_text(explanation, width=85)
        
        ax.text(0.05, 0.88, justified_expl, fontsize=10, ha='left', va='top',
                multialignment='left', transform=ax.transAxes, linespacing=1.5,
                fontfamily='sans-serif')
                
        footer(fig, 7)
        pdf.savefig(fig, dpi=150, bbox_inches='tight')
        plt.close(fig)

    buffer.seek(0)
    return buffer


# SECTION 13: MAIN APP
def main():
    st.set_page_config(page_title="CogNet Advisor", layout="wide")

    if not check_password():
        st.stop()

    logo_exists = LOGO_PATH and os.path.exists(LOGO_PATH)
    c1, c2 = st.columns([1, 5])
    with c1:
        if logo_exists:
            st.image(LOGO_PATH, width=120)
    with c2:
        st.title("CogNet Advisor")
        st.markdown("*Cognitive Graph-Based Personalized Course Recommendation System using FSLSM*")

    with st.sidebar:
        st.header("API Key")
        saved = load_api_key()
        if saved:
            st.success("API key loaded.")
            if st.button("Clear saved API key"):
                clear_api_key()
                st.rerun()
            api_key = saved
        else:
            api_key = st.text_input("OpenAI API Key (GPT-6 Luna primary)", type="password")
            remember = st.checkbox("Remember my API key")
            if api_key and remember:
                save_api_key(api_key)
                st.success("Key saved.")
        if not api_key:
            st.warning("Please enter your OpenAI API key.")
            st.stop()
        os.environ["OPENAI_API_KEY"] = api_key

        st.header("Student Profile")
        name = st.text_input("Name", "Student")
        country = st.selectbox("Country", ["Pakistan", "USA", "UK", "Canada", "Australia",
                                          "Germany", "France", "India", "China", "Japan",
                                          "South Korea", "Singapore", "Malaysia", "UAE",
                                          "Saudi Arabia", "Egypt", "South Africa", "Brazil",
                                          "Mexico", "Italy", "Spain", "Netherlands",
                                          "Sweden", "Norway", "Russia", "Other"])
        degree = st.selectbox("Degree", ["BS Computer Science", "BS Artificial Intelligence",
                                        "BS Software Engineering", "BS Data Science",
                                        "BS Cybersecurity", "MS Computer Science",
                                        "MS Data Science", "MS Artificial Intelligence",
                                        "PhD Computer Science", "BBA", "MBA", "Other"])
        semester = st.selectbox("Academic Year", list(range(2020, 2031)), index=6)
        university = st.text_input("University (optional)")
        university_url = st.text_input(
            "Official university website URL (optional)",
            placeholder="https://www.example.edu"
        )
        st.caption("If search credits are unavailable, provide the university's official website. CogNet will follow relevant same-site course-outline and PDF links, then validate the documents.")

        st.header("Courses")
        course1 = st.text_input("Course 1", "Artificial Intelligence")
        course2 = st.text_input("Course 2", "Computer Networks")
        course3 = st.text_input("Course 3", "Data Science")
        courses = [c for c in [course1, course2, course3] if c.strip()]
        if not courses:
            st.warning("Please enter at least one course.")
            st.stop()

        if _prompt_guard_key():
            user_supplied_context = "\n".join(
                [university or "", university_url or "", *courses]
            )
            guard_status, guard_detail = prompt_guard_classify(user_supplied_context)
            if guard_status == "MALICIOUS":
                st.error("Prompt Guard blocked this submission because it appears to contain a prompt-injection or jailbreak instruction. Please remove the instruction and submit academic information only.")
                st.stop()
            elif guard_status == "UNAVAILABLE":
                st.warning(f"Prompt Guard could not screen the profile fields: {guard_detail}")

        if st.button("Start Assessment", type="primary"):
            st.session_state["start_assessment"] = True

    llm, active_model = build_llm()
    st.sidebar.caption(f"🧠 LLM routing: `{active_model}`")
    st.sidebar.caption(f"🔎 Local embeddings: `{LOCAL_EMBEDDING_MODEL}`")
    guard_model = _get_secret_or_env("PROMPT_GUARD_MODEL", "meta-llama/llama-prompt-guard-2-86m")
    if _prompt_guard_key():
        st.sidebar.caption(f"🛡️ Prompt security: `{guard_model}` via Groq")
    else:
        st.sidebar.warning("Prompt Guard is not active: configure GROQ_API_KEY to enable security scanning and Groq fallback.")
    embeddings = build_embeddings()

    for k, v in [("start_assessment", False), ("answers", []),
                 ("agent", FSLSMAgent(llm)), ("profile", None),
                 ("course_features", None), ("comparison_results", None),
                 ("best_course", None), ("explanation", None), ("cg", None),
                 ("analysis_started", False), ("simple_fig", None),
                 ("pdf_buffer", None), ("rag_log", [])]:
        if k not in st.session_state:
            st.session_state[k] = v

    if st.session_state.start_assessment and st.session_state.profile is None:
        st.subheader("FSLSM Questionnaire")
        st.markdown("Please answer all 44 questions below.")
        answers = {}
        with st.form(key="fslsm_form"):
            for idx, (qt, dim, pole) in enumerate(FSLSM_QUESTIONS):
                oa, ob = extract_options(qt)
                clean = re.sub(r'\s*\(a\)\s*.*?\s*\(b\)\s*.*', '', qt).strip()
                choice = st.radio(f"Q{idx+1}: {clean}",
                                  [f"(a) {oa}", f"(b) {ob}"],
                                  key=f"q_{idx}", index=None)
                answers[idx] = choice
            sub = st.form_submit_button("Submit All Answers")
        if sub:
            if any(answers.get(i) is None for i in range(len(FSLSM_QUESTIONS))):
                st.warning("Please answer all questions.")
            else:
                for idx, (_, dim, pole) in enumerate(FSLSM_QUESTIONS):
                    sel = "a" if answers[idx].startswith("(a)") else "b"
                    d = 1 if sel == pole else -1
                    st.session_state.answers.append((dim, d))
                st.session_state.agent.answers = st.session_state.answers
                st.session_state.profile = st.session_state.agent.compute_profile()
                st.success("Assessment complete!")
                if st.button("Analyze"):
                    st.session_state.analysis_started = True
                    st.rerun()
    else:
        if st.session_state.profile is not None and st.session_state.best_course is not None:
            st.header("Results")
            cc1, cc2, cc3 = st.columns(3)
            with cc1:
                st.subheader("Learning Style Profile")
                for k in ['visual', 'sensing', 'active', 'global']:
                    st.write(f"**{k.title()}**: {st.session_state.profile[k]:.3f}")
            with cc2:
                st.subheader(" ")
                for k in ['verbal', 'intuitive', 'reflective', 'sequential']:
                    st.write(f"**{k.title()}**: {st.session_state.profile[k]:.3f}")
            with cc3:
                st.subheader("Recommended Course")
                st.success(f"**{st.session_state.best_course}**")
                d = st.session_state.comparison_results[st.session_state.best_course]
                st.write(f"Causal ITE: {d['ite']:+.4f}")
                st.write(f"Predicted Grade: {d['predicted_grade']:.3f}")
                if d.get('rscore') is not None:
                    st.write(f"R-Score: {d['rscore']:+.4f}")

            st.subheader("Learning Style Match (Primary Poles)")
            bf = st.session_state.course_features[st.session_state.best_course]
            match_df = pd.DataFrame([
                {"Pole": "Visual", "Your Score": f"{st.session_state.profile['visual']:.2f}",
                 "Course Feature (C_vis)": f"{bf.get('C_vis', 0.5):.2f}",
                 "Match": f"{st.session_state.profile['visual']*bf.get('C_vis', 0.5):.2f}"},
                {"Pole": "Sensing (Practical)", "Your Score": f"{st.session_state.profile['sensing']:.2f}",
                 "Course Feature (C_prac)": f"{bf.get('C_prac', 0.5):.2f}",
                 "Match": f"{st.session_state.profile['sensing']*bf.get('C_prac', 0.5):.2f}"},
                {"Pole": "Global (Structured)", "Your Score": f"{st.session_state.profile['global']:.2f}",
                 "Course Feature (C_struct)": f"{bf.get('C_struct', 0.5):.2f}",
                 "Match": f"{st.session_state.profile['global']*bf.get('C_struct', 0.5):.2f}"},
                {"Pole": "Active (proxy)", "Your Score": f"{st.session_state.profile['active']:.2f}",
                 "Course Feature (proxy)": "0.50",
                 "Match": f"{st.session_state.profile['active']*0.5:.2f}"},
            ])
            st.dataframe(match_df, use_container_width=True, hide_index=True)

            st.subheader("Comparative ITE Results")
            for c, dd in st.session_state.comparison_results.items():
                raw = dd.get('source_url', '')
                src = clean_source_url(raw)
                if src.lower().startswith('http'):
                    src_disp = src[:80]
                    pdf_status = "Cached PDF"
                else:
                    src_disp = "(semantic fallback — no URL)"
                    pdf_status = "Not available"
                iv = dd['ite']
                if abs(iv) < 1e-6: iv = 0.0
                st.write(f"**{c}**: Causal ITE = {iv:+.4f} "
                         f"(Legacy: {dd['legacy_ite']:+.3f}), Grade = {dd['predicted_grade']:.3f} — "
                         f"Source: {src_disp} — {dd.get('source_label', '')} — PDF: {pdf_status}")

            st.subheader("Master Causal Explanation")
            st.write(st.session_state.explanation)

            st.subheader("Suggested Learning Resources")
            for plat, cl in get_learning_resources(st.session_state.best_course).items():
                st.write(f"**{plat}:** {', '.join(cl)}")

            st.subheader("Model Validation: 5-Fold Cross-Validation")
            ds = os.path.join(BASE_DIR, "CogNet_Advisory_Data.csv")
            if os.path.exists(ds):
                with st.spinner("Running cross-validation..."):
                    try:
                        dfc = pd.read_csv(ds, on_bad_lines='skip', low_memory=False)
                        dfc.rename(columns={'Visual': 'visual', 'Sensing': 'sensing',
                                           'Active': 'active', 'Global': 'global',
                                           'GPA': 'prior_gpa', 'Course_Taken': 'course_taken',
                                           'Final_Grade': 'final_grade'}, inplace=True)
                        dfc, _ = clean_dataset(dfc)
                        cvr = run_cross_validation_with_baselines(dfc, n_splits=5)
                        st.dataframe(cvr, use_container_width=True)
                    except Exception as e:
                        st.warning(f"CV error: {e}")
            else:
                st.warning("Dataset not found for CV.")

            if st.session_state.simple_fig is not None:
                st.subheader("Multi-Course Cognitive Overlay")
                st.pyplot(st.session_state.simple_fig)

            if st.session_state.cg:
                st.subheader("Comprehensive Cognitive Graph")
                fig = visualize_comparative_cognitive_graph(
                    st.session_state.cg, st.session_state.profile,
                    st.session_state.comparison_results,
                    title=f"Comprehensive Cognitive Graph: {name}")
                st.pyplot(fig)

            with st.expander("Reasoning Trace"):
                for s in st.session_state.cg.reasoning_trace:
                    st.write(f"- {s}")

            with st.expander("🔧 RAG Retrieval Log"):
                for entry in st.session_state.get("rag_log", []):
                    st.text(entry)

            cd, cr = st.columns([2, 1])
            with cd:
                if st.session_state.pdf_buffer is not None:
                    st.download_button("Download Full Report (PDF)",
                                       data=st.session_state.pdf_buffer,
                                       file_name=f"CogNet_Advisor_Report_{name}.pdf",
                                       mime="application/pdf", use_container_width=True)
            with cr:
                if st.button("Start New Assessment", use_container_width=True):
                    for k in ["start_assessment", "profile", "course_features",
                              "comparison_results", "best_course", "explanation",
                              "cg", "analysis_started", "simple_fig", "pdf_buffer"]:
                        st.session_state[k] = None
                    st.session_state["answers"] = []
                    st.session_state["rag_log"] = []
                    st.session_state.agent.answers = []
                    st.rerun()
        elif st.session_state.profile is not None:
            if st.button("Run Full Analysis (this may take a few minutes)"):
                st.session_state.analysis_started = True
                st.rerun()

        if st.session_state.get("analysis_started", False) and st.session_state.best_course is None:
            with st.spinner("Fetching curriculum data and analyzing..."):
                prep = BackgroundRAGPreparer(llm, embeddings)
                prep.run(country, degree, courses, university if university else None, university_url if university_url else None)
                st.session_state.rag_log = prep.log
                cf = prep.course_features if prep.is_ready else {
                    c: {"C_vis": 0.5, "C_prac": 0.5, "C_struct": 0.5,
                        "credit_hours": "Unknown", "source_url": "Fallback"} for c in courses
                }
                st.session_state.course_features = cf

                bc, crs, exp, _ = get_comparative_analysis(
                    st.session_state.profile, cf, llm,
                    student_country=country,
                    student_university=university if university else None)
                st.session_state.best_course = bc
                st.session_state.comparison_results = crs
                st.session_state.explanation = exp

                # Build/reuse the official Microsoft GraphRAG curriculum index.
                # Only source-backed curriculum text is indexed; semantic fallbacks
                # remain explicitly marked as inferred in the graph.
                graph_context = {"indexed": False, "courses": {}}
                try:
                    graph_manager = GraphRAGManager(
                        BASE_DIR,
                        api_key=api_key,
                        # Microsoft GraphRAG is strictly GPT-6 Luna/OpenAI-only.
                        # Groq remains available only in CogNet's separate reasoning layer.
                        model_name=GRAPHRAG_PRIMARY_MODEL,
                        local_embedding_model=_get_secret_or_env(
                            "LOCAL_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
                        ),
                        log_callback=lambda message: st.session_state.rag_log.append(
                            f"[GraphRAG] {message}"
                        ),
                    )
                    graph_manager.build_index(prep.course_documents)
                    graph_context = graph_manager.retrieve_for_courses(
                        courses, prep.course_documents
                    )
                    graph_context["indexed"] = True
                    st.session_state.rag_log.append(
                        "[GraphRAG] Course-specific local retrieval completed."
                    )
                except Exception as graph_error:
                    graph_error_text = f"{type(graph_error).__name__}: {graph_error}"
                    st.session_state.rag_log.append(
                        f"[GraphRAG] UNAVAILABLE: {graph_error_text}"
                    )
                    # Critical fallback: GraphRAG indexing may fail because its
                    # separate indexing/embedding API is unavailable. Do not discard
                    # the independently retrieved and page-addressable curriculum
                    # passages. The topic extractor can still validate exact topic
                    # phrases against the original source text. These topics are
                    # labelled Curriculum-grounded (source passage), never GraphRAG-grounded.
                    fallback_courses = {}
                    for course_name, document in (prep.course_documents or {}).items():
                        if not isinstance(document, dict):
                            continue
                        passages = document.get("evidence_passages", []) or []
                        fallback_courses[str(course_name)] = {
                            "course": str(course_name),
                            "source_url": document.get("source_url", ""),
                            "institution": document.get("institution", university or ""),
                            "source_title": document.get("source_title", ""),
                            "source_backed": len(str(document.get("text", "") or "").strip()) >= 80,
                            "curriculum_excerpt": str(document.get("text", "") or "")[:7000],
                            "evidence_passages": passages,
                            "course_specific_evidence_count": len(passages),
                            "graph_entities": [],
                            "graph_relationships": [],
                            "graph_text_units": [],
                            "seed_entities": [],
                            "topic_extraction_diagnostics": [
                                "GraphRAG index unavailable; using original page-addressable university curriculum passages for strict source-only topic validation.",
                                f"GraphRAG failure: {graph_error_text[:500]}",
                            ],
                        }
                    graph_context = {
                        "indexed": False,
                        "index_hash": None,
                        "entity_count": 0,
                        "relationship_count": 0,
                        "courses": fallback_courses,
                        "error": graph_error_text,
                        "retrieval_mode": "source_passage_fallback",
                    }
                    st.session_state.rag_log.append(
                        "[Evidence fallback] Preserved original source passages for "
                        f"{sum(len(v.get('evidence_passages', [])) for v in fallback_courses.values())} "
                        "course-specific passage(s); topic extraction remains source-validated."
                    )
                    st.warning(
                        "Microsoft GraphRAG indexing is unavailable. CogNet will still "
                        "extract topics from retrieved university curriculum passages and "
                        "verify each topic against its original source. These results will "
                        "be labelled source-grounded, not GraphRAG-grounded."
                    )

                cg = generate_comparative_cognitive_graph(
                    student_name=name, profile=st.session_state.profile,
                    courses=courses, course_features=cf,
                    comparison_results=crs, best_course=bc,
                    country=country, degree=degree, semester=str(semester),
                    university=university if university else None,
                    n_steps=int(os.environ.get("GRAPH_ATTENTION_STEPS", "12")),
                    llm=llm, graph_context=graph_context)
                st.session_state.cg = cg

                sf = visualize_multi_course_graph(
                    st.session_state.profile, cf, crs, name,
                    student_country=country,
                    student_university=university if university else None,
                    cg=cg, graph_context=graph_context)
                st.session_state.simple_fig = sf

                pb = generate_pdf_report(
                    st.session_state.profile, crs, exp, cg, sf,
                    name, country, degree, semester, university, courses, cf,
                    logo_path=LOGO_PATH if LOGO_PATH and os.path.exists(LOGO_PATH) else None)
                st.session_state.pdf_buffer = pb

                st.session_state.analysis_started = False
                st.rerun()


if __name__ == "__main__":
    main()
