import os
import re
import fitz  # PyMuPDF for PDF text extraction
import faiss  # Facebook AI Similarity Search for vector indexing
import numpy as np
import requests
import time
import random
from nomic import embed
from docx import Document
from datetime import datetime
import os
import time
import requests
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from webdriver_manager.chrome import ChromeDriverManager
from flask import Flask, request, jsonify, render_template

from dotenv import load_dotenv
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# ---------------- CONFIG ----------------
DOCUMENT_FOLDER = "./DWD_RFPs"

GROQ_MODEL = "compound-beta"
GROQ_ENDPOINT = "https://api.groq.com/openai/v1/chat/completions"
# === SETTINGS ===
#DOWNLOAD_DIR = r"C:/Users/DELL/WP_RFP/DWD_RFPs"       #   <----- Change this to your path
DOWNLOAD_DIR = os.path.join(os.getcwd(), "DWD_RFPs")

os.makedirs(DOWNLOAD_DIR, exist_ok=True)

# === Setup Chrome ===
chrome_options = Options()
chrome_options.add_argument("--start-maximized")    
# service = Service(ChromeDriverManager().install())
# driver = webdriver.Chrome(service=service, options=chrome_options)


# This shoud run after the downloaded part is done and fetch the documents from the folder path
KEYWORDS = [
    "SAS", "Compression Device","LT switchgears","Metric Scales","Modeling Software for Processing", "Software Support Services", "Software Solutions", "Gen-AI",
    "Generative-AI", "Generative AI", "Machine Learning", "Data Analysis Software", "AI", "Artificial Intelligence",
    "Artificial intelligence", "AI/ML", "Deep Learning", "machine learning", "Power BI", "Big Data",
    "Business Intelligence (BI)", "Data Science", "Data Analytics", "Data Engineering", "Data Visualization",
    "Predictive Analytics", "data analytics", "software services", "data processing", "data management",
    "data processing software", "data management software", "data processing services", "data management services",
    "Convolutional Neural Networks (CNNs)", "Recurrent Neural Networks (RNNs)", "Natural Language Processing (NLP)",
    "Computer Vision", "Neural Networks", "Deep Learning Frameworks", "TensorFlow", "PyTorch", "Keras",
    "Scikit-learn", "Data Mining", "Data Warehousing", "Data Lakes", "ETL Processes", "Data Integration",
    "Data Governance", "Data Quality Management", "Data Security", "Cloud Computing", "Google Cloud Platform",
    "Cloud Services", "Cloud Solutions", "Cloud Data Management", "Software as a Service (SaaS)"
]

# ---------------- TEXT EXTRACTION ----------------
def extract_text_from_pdf(pdf_path):
    text = ""
    with fitz.open(pdf_path) as pdf:
        for page in pdf:
            text += page.get_text()
    return text

def extract_text_from_docx(docx_path):
    doc = Document(docx_path)
    return "\n".join([para.text for para in doc.paragraphs if para.text.strip()])

def extract_text(file_path):
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".pdf":
        return extract_text_from_pdf(file_path)
    elif ext == ".docx":
        return extract_text_from_docx(file_path)
    return ""

# ---------------- CHUNKING ----------------
def chunk_text(text, chunk_size=500, overlap=50):
    words = text.split()
    return [
        " ".join(words[i:i+chunk_size])
        for i in range(0, len(words), chunk_size - overlap)
    ]

# ---------------- EMBEDDINGS + FAISS ----------------
def generate_embeddings(text):
    output = embed.text(
        texts=[text],
        model="nomic-embed-text-v1.5",
        task_type="search_document",
        inference_mode="local",
        dimensionality=768,
    )
    return np.array(output['embeddings'])

def build_faiss_index(embeddings):
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)
    return index

# ---------------- KEYWORD MATCHING ----------------
def extract_keywords(text, keywords):
    return [kw for kw in keywords if kw.lower() in text.lower()]

# ---------------- DATE EXTRACTION ----------------
def extract_bid_dates(text):
    datetime_pattern = r"(\d{2}-\d{2}-\d{4} \d{2}:\d{2}:\d{2})"
    matches = re.findall(datetime_pattern, text)
    if len(matches) >= 2:
        return matches[0], matches[1]
    return None, None

def analyze_rfp_status(end_date_str):
    try:
        end_date = datetime.strptime(end_date_str, "%d-%m-%Y %H:%M:%S")
        now = datetime.now()
        if now > end_date:
            return "Expired", 0
        else:
            days_left = (end_date - now).days
            return "Active", days_left
    except:
        return "Unknown", None

# ---------------- SCOPE OF WORK EXTRACTION ----------------
def extract_sow_from_text(text):
    """
    Try to extract SOW directly from the RFP text (when no hyperlink is given).
    """
    sow_pattern = r"(Scope of Work|SOW)(.*?)(?=Annexure|Terms and Conditions|Eligibility Criteria|$)"
    match = re.search(sow_pattern, text, re.IGNORECASE | re.DOTALL)
    if match:
        return match.group(0).strip()
    return None

def extract_sow_from_links(text, base_path, fname):
    """
    Look for hyperlinks to SOW PDFs inside the document.
    If found, download and extract their text.
    """
    urls = re.findall(r'(https?://[^\s]+\.pdf)', text)
    sow_texts = []

    for i, url in enumerate(urls):
        try:
            print(f"🔗 Found SOW link in {fname}: {url}")
            response = requests.get(url, timeout=15)
            if response.status_code == 200:
                temp_file = os.path.join(base_path, f"{fname}_sow_{i}.pdf")
                with open(temp_file, "wb") as f:
                    f.write(response.content)
                sow_texts.append(extract_text_from_pdf(temp_file))
        except Exception as e:
            print(f"[ERROR] Could not fetch SOW link {url}: {e}")

    return "\n\n".join(sow_texts) if sow_texts else None

# ---------------- LLM QUERY WITH RETRY ----------------
def query_llm(user_query, context, max_retries=5):
    prompt = f"""
You are a helpful assistant. Based on the user query and provided documents, 
give me the following details clearly and accurately in a structured format:

1. Document name 
2. Title
3. Technical skills / Programming languages / Services needed
4. Scope of Work (SOW) - if present in the document or linked PDFs.

DOCUMENT:
{context}

USER QUERY:
{user_query}

Only respond with the above structured details. No extra explanation.
"""
    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json"
    }

    payload = {
        "model": GROQ_MODEL,
        "messages": [  
            {"role": "system", "content": "You answer based strictly on the provided document."},
            {"role": "user", "content": prompt}
        ],
        "max_tokens": 500,
        "temperature": 0.5
    }
    retries = 0
    while retries < max_retries:
        try:
            response = requests.post(GROQ_ENDPOINT, json=payload, headers=headers)
            response.raise_for_status()
            data = response.json()
            return data["choices"][0]["message"]["content"]
        except requests.exceptions.HTTPError as e:  
            if response.status_code == 429:
                wait_time = 2 ** retries + random.uniform(0, 1)
                print(f"⏳ Rate limit hit. Retrying in {wait_time:.1f} seconds...")
                time.sleep(wait_time)
                retries += 1
            else:
                raise
    raise Exception("❌ Max retries exceeded for Groq API")

# ---------------- MAIN PROCESS ----------------
# def process_documents(user_query):
#     print("[INFO] Reading and chunking documents from", DOCUMENT_FOLDER)
#     chunk_texts, chunk_embeddings, chunk_metadata = [], [], []
#     user_keywords = [kw.lower() for kw in KEYWORDS if kw.lower() in user_query.lower()]

#     for fname in os.listdir(DOCUMENT_FOLDER):
#         if not fname.lower().endswith(('.pdf', '.docx')):
#             continue

#         path = os.path.join(DOCUMENT_FOLDER, fname)
#         try:
#             full_text = extract_text(path)
#             if not full_text.strip():
#                 continue

#             matched_keywords = extract_keywords(full_text, KEYWORDS)
#             if not any(kw in full_text.lower() for kw in user_keywords):
#                 continue

#             chunks = chunk_text(full_text, chunk_size=500, overlap=50)
#             for i, chunk in enumerate(chunks):
#                 emb = generate_embeddings(chunk)[0]
#                 chunk_texts.append(chunk)
#                 chunk_embeddings.append(emb)
#                 chunk_metadata.append({
#                     "file": fname,
#                     "chunk_id": i,
#                     "text": chunk
#                 })

#             # ---- Scope of Work extraction ----
#             sow_text = extract_sow_from_links(full_text, DOCUMENT_FOLDER, fname)
#             if not sow_text:
#                 sow_text = extract_sow_from_text(full_text)
#             if sow_text:
#                 print(f"📌 Scope of Work found in {fname}")
#                 emb = generate_embeddings(sow_text)[0]
#                 chunk_texts.append(sow_text)
#                 chunk_embeddings.append(emb)
#                 chunk_metadata.append({
#                     "file": fname,
#                     "chunk_id": "SOW",
#                     "text": sow_text
#                 })

#             # ---- Dates & Status ----
#             start_date, end_date = extract_bid_dates(full_text)
#             status, days_left = analyze_rfp_status(end_date) if end_date else ("Unknown", None)

#             print(f"✅ {fname} matched keywords: {', '.join(matched_keywords)}")
#             if start_date: print(f"   ⏱️ Start Bid Date: {start_date}")
#             if end_date: print(f"   ⏲️ End Bid Date: {end_date}")
#             print(f"   📌 Status: {status}" + (f" | ⏳ Valid for: {days_left} days" if status == "Active" else ""))

#         except Exception as e:
#             print(f"[ERROR] {fname}: {e}")

#     if not chunk_texts:
#         print("[ERROR] No relevant documents found.")
#         return

#     print("[INFO] Building FAISS index for relevant chunks...")
#     embedding_matrix = np.vstack(chunk_embeddings)
#     index = build_faiss_index(embedding_matrix)

#     print("[INFO] Embedding user query...")
#     query_embedding = generate_embeddings(user_query)

#     print("[INFO] Searching index...")
#     top_k = min(20, len(chunk_texts))
#     distances, indices = index.search(query_embedding, top_k)

#     matched_chunks = []
#     already_reported_files = set()

#     for idx in indices[0]:
#         meta = chunk_metadata[idx]
#         if not any(kw in meta["text"].lower() for kw in user_keywords):
#             continue
#         if meta["file"] not in already_reported_files:
#             print(f"📄 Matched document: {meta['file']}")
#             already_reported_files.add(meta["file"])
#         matched_chunks.append(meta["text"])

#     if not matched_chunks:
#         print("❌ No matched chunks found after filtering.")
#         return

#     print(f"\n🧠 Sending {fname} to LLM...")
#     combined_context = "\n\n".join(matched_chunks[:3])
#     try:
#         response = query_llm(user_query, combined_context)
#         print(f"\n🧠 LLM Response {fname} :\n", response)
#     except Exception as e:
#         print(f"❌ LLM Error {fname} : {e}")
results = []
def process_documents(user_query):
    print("[INFO] Reading and chunking documents from", DOCUMENT_FOLDER)
    chunk_texts, chunk_embeddings, chunk_metadata = [], [], []
    user_keywords = [kw.lower() for kw in KEYWORDS if kw.lower() in user_query.lower()]
    results = []  # <-- will hold structured data for frontend table

    for fname in os.listdir(DOCUMENT_FOLDER):
        if not fname.lower().endswith(('.pdf', '.docx')):
            continue

        path = os.path.join(DOCUMENT_FOLDER, fname)
        try:
            full_text = extract_text(path)
            if not full_text.strip():
                continue

            matched_keywords = extract_keywords(full_text, KEYWORDS)

            # Always log match status
            if matched_keywords:
                print(f"✅ {fname} matched keywords: {', '.join(matched_keywords)}")
            else:
                print(f"❌ {fname} had no keyword match")

            # If user gave keywords, enforce filtering
            if user_keywords and not any(kw in full_text.lower() for kw in user_keywords):
                continue

            # ---- Chunking ----
            chunks = chunk_text(full_text, chunk_size=500, overlap=50)
            for i, chunk in enumerate(chunks):
                emb = generate_embeddings(chunk)[0]
                chunk_texts.append(chunk)
                chunk_embeddings.append(emb)
                chunk_metadata.append({
                    "file": fname,
                    "chunk_id": i,
                    "text": chunk
                })

            # ---- Scope of Work extraction ----
            sow_text = extract_sow_from_links(full_text, DOCUMENT_FOLDER, fname)
            if not sow_text:
                sow_text = extract_sow_from_text(full_text)
            if sow_text:
                print(f"📌 Scope of Work found in {fname}")
                emb = generate_embeddings(sow_text)[0]
                chunk_texts.append(sow_text)
                chunk_embeddings.append(emb)
                chunk_metadata.append({
                    "file": fname,
                    "chunk_id": "SOW",
                    "text": sow_text
                })

            # ---- Dates & Status ----
            start_date, end_date = extract_bid_dates(full_text)
            status, days_left = analyze_rfp_status(end_date) if end_date else ("Unknown", None)

            results.append({
                "file": fname,
                "keywords": ", ".join(matched_keywords) if matched_keywords else "None",
                "start_date": start_date if start_date else "-",
                "end_date": end_date if end_date else "-",
                "status": status,
                "days_left": days_left if days_left else "-",
                "sow": sow_text if sow_text else "-",
                "llm_response": "-"   # placeholder, will update later
})

        except Exception as e:
            print(f"[ERROR] {fname}: {e}")

    if not chunk_texts:
        print("[ERROR] No relevant documents found.")
        return []

    print("[INFO] Building FAISS index for relevant chunks...")
    embedding_matrix = np.vstack(chunk_embeddings)
    index = build_faiss_index(embedding_matrix)

    print("[INFO] Embedding user query...")
    query_embedding = generate_embeddings(user_query)

    print("[INFO] Searching index...")
    top_k = min(20, len(chunk_texts))
    distances, indices = index.search(query_embedding, top_k)

    matched_chunks = []
    already_reported_files = set()

    for idx in indices[0]:
        meta = chunk_metadata[idx]

        if user_keywords and not any(kw in meta["text"].lower() for kw in user_keywords):
            continue

        if meta["file"] not in already_reported_files:
            print(f"📄 Matched document: {meta['file']}")
            already_reported_files.add(meta["file"])

        matched_chunks.append(meta["text"])

    if not matched_chunks:
        print("❌ No matched chunks found after filtering.")
        return results

    # Pick the first matched file for LLM
    matched_file = list(already_reported_files)[0] if already_reported_files else "Unknown file"
    print(f"\n🧠 Sending {matched_file} to LLM...")

    combined_context = "\n\n".join(matched_chunks[:3])
    try:
        response = query_llm(user_query, combined_context)
        print(f"\n🧠 LLM Response ({matched_file}):\n", response)

        # attach LLM summary to results
        for r in results:
            if r["file"] == matched_file:
                r["llm_response"] = response
    except Exception as e:
        print(f"❌ LLM Error ({matched_file}): {e}")

    return results

from flask import send_from_directory



#=======================================================================Second code=======================================================================
def download_rfps_from_page(driver, page_no):
    """Download all valid Bid RFPs from the current page"""
    print(f"\n📄 Processing Page {page_no} ...")

    # Wait for bids to load
    WebDriverWait(driver, 20).until(
        EC.presence_of_all_elements_located((By.CSS_SELECTOR, ".col-md-10.bids"))
    )
    bid_cards = driver.find_elements(By.CSS_SELECTOR, ".col-md-10.bids")
    print(f"✅ Found {len(bid_cards)} bid cards on this page")

    for card_idx, card in enumerate(bid_cards, start=1):
        try:
            # Each card may contain multiple links    
            links = card.find_elements(By.CSS_SELECTOR, "a.bid_no_hover")
            print(f"   🔎 Card {card_idx}: Found {len(links)} links")

            for link in links:
                href = link.get_attribute("href")
                text = link.text.strip()

                # ✅ Only downloads Bid RFPs (Bids start with GEM/.../B/)
                if not (href and "showbidDocument" in href and "/B/" in text):
                    print(f"   ⏭️ Skipping non-bid: {text}")
                    continue

                # Cleans filename
                clean_text = text.replace("/", "_").replace(" ", "_")
                filename = f"Page{page_no}_Card{card_idx}_GeM-Bidding-{clean_text}.pdf"
                file_path = os.path.join(DOWNLOAD_DIR, filename)

                # Avoids duplicates
                if os.path.exists(file_path):
                    print(f"   ⏭️ Already exists: {filename}")
                    continue

                print(f"   ⬇️ Downloading: {href} -> {filename}")
                try:
                    r = requests.get(href, timeout=30)
                    with open(file_path, "wb") as f:
                        f.write(r.content)
                except Exception as e:
                    print(f"   ⚠️ Failed {href}: {e}")

        except Exception as e:
            print(f"⚠️ Could not process card {card_idx}: {e}")


# try:
#     print("Navigating to GeM List of Bids...")
#     driver.get("https://bidplus.gem.gov.in/all-bids")

#     page_no = 1
#     while True:
#         # Downloads all valid Bid RFPs from current page
#         download_rfps_from_page(page_no)

#         # Looks for "Next" button
#         try:
#             next_btn = WebDriverWait(driver, 10).until(
#                 EC.element_to_be_clickable((By.LINK_TEXT, "Next"))
#             )
#             if "disabled" in next_btn.get_attribute("class").lower():
#                 print("🚩 Reached last page, stopping.")
#                 break

#             print("➡️ Moving to next page...")
#             driver.execute_script("arguments[0].click();", next_btn)
#             time.sleep(3)  # Wait for new page to load
#             page_no += 1
#         except:
#             print("🚩 No more pages found, stopping.")
#             break

#     print("\n✅ All pages processed and Bid RFPs downloaded!")

# except Exception as e:
#     print(f"❌ Error: {e}")

# finally:
#     input("Press Enter to close browser...")
#     driver.quit()


# ---------------- CLI ENTRY ----------------
# if __name__ == "__main__":
#     query = input("🔎 Enter your query : ").strip()
#     process_documents(query)
from flask import Flask, request, jsonify
from flask_cors import CORS

# app = Flask(__name__)
app = Flask(__name__, template_folder="../frontend", static_folder="../frontend")

CORS(app)  # allows frontend calls

def make_driver(headless=True):
    """Create Selenium driver when needed."""
    chrome_options = Options()
    if headless:
        chrome_options.add_argument("--headless=new")
    chrome_options.add_argument("--no-sandbox")
    chrome_options.add_argument("--disable-dev-shm-usage")
    chrome_options.add_argument("--disable-gpu")
    chrome_options.add_argument("--window-size=1920,1080")
    service = Service(ChromeDriverManager().install())
    return webdriver.Chrome(service=service, options=chrome_options)

# @app.route("/")
# def home():
#     return render_template("index.html")
from flask import send_from_directory

@app.route("/")
def home():
    return send_from_directory("../frontend", "index.html")


@app.route("/getfile/<filename>")
def get_file(filename):
    return send_from_directory(DOWNLOAD_DIR, filename, as_attachment=True)

@app.route("/download", methods=["POST"])
def download_rfps():
    """Trigger download of RFPs from GeM"""
    try:
        payload = request.get_json(silent=True) or {}
        start_page = int(payload.get("start_page", 1))
        max_pages = int(payload.get("max_pages", 1))

        driver = make_driver(headless=True)
        driver.get("https://bidplus.gem.gov.in/all-bids")

        for i in range(start_page, start_page + max_pages):
            download_rfps_from_page(driver, i)
            try:
                next_btn = WebDriverWait(driver, 10).until(
                    EC.element_to_be_clickable((By.LINK_TEXT, "Next"))
                )
                if "disabled" in next_btn.get_attribute("class").lower():
                    break
                driver.execute_script("arguments[0].click();", next_btn)
                time.sleep(3)
            except Exception:
                break

        driver.quit()
        return jsonify({"status": "success", "message": "RFPs downloaded"})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

@app.route("/process", methods=["POST"])
def process_rfps():
    """Run AI analysis on downloaded documents"""
    query = request.form.get("query")
    if not query:
        return jsonify({"status": "error", "message": "Query is required"}), 400

    try:
        result = process_documents(query)
        return jsonify({"status": "success", "result": result})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500
    

import shutil

# Auto-delete PDFs each time app starts
if os.path.exists(DOWNLOAD_DIR):
    print("🧹 Cleaning old downloaded PDFs...")
    shutil.rmtree(DOWNLOAD_DIR)   # delete entire folder
os.makedirs(DOWNLOAD_DIR, exist_ok=True)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
