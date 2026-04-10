from fastapi import FastAPI, UploadFile, File, Request
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse, HTMLResponse, FileResponse
import fitz
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from openpyxl import Workbook
import os

app = FastAPI()

# ---------------- UI ----------------
templates = Jinja2Templates(directory="templates")
app.mount("/static", StaticFiles(directory="static"), name="static")

# ---------------- Paths ----------------
BASE_DIR = "uploads"
PROJECT_DIR = os.path.join(BASE_DIR, "projects")
RUBRIC_DIR = os.path.join(BASE_DIR, "rubric")

os.makedirs(PROJECT_DIR, exist_ok=True)
os.makedirs(RUBRIC_DIR, exist_ok=True)

RUBRIC_FILE = os.path.join(RUBRIC_DIR, "rubric.pdf")

# ---------------- Model ----------------
model = SentenceTransformer("all-MiniLM-L6-v2")

rubric_structure = {
    "Abstract": 20,
    "Methodology": 40,
    "Results": 20,
    "Conclusion": 20
}

# ---------------- Utils ----------------
def extract_text(path):
    doc = fitz.open(path)
    return " ".join(page.get_text() for page in doc)

def similarity(a, b):
    if not a.strip() or not b.strip():
        return 0.0
    va = model.encode(a)
    vb = model.encode(b)
    return float(cosine_similarity([va], [vb])[0][0])

def length_score(text):
    l = len(text.split())
    return min(l / 300, 1.0)   # normalize

def keyword_score(text, keywords):
    if not keywords:
        return 0.0
    count = sum(1 for k in keywords if k.lower() in text.lower())
    return min(count / len(keywords), 1.0)

# ---------------- Evaluation Model ----------------
def model_score(student_text, rubric_text):
    sim = similarity(student_text, rubric_text)
    length = length_score(student_text)
    keywords = keyword_score(student_text, ["method", "result", "analysis", "data", "system", "model"])

    # Weighted model
    score = (
        0.5 * sim +
        0.3 * length +
        0.2 * keywords
    )

    return round(min(score, 1.0), 3), {
        "similarity": round(sim, 3),
        "length": round(length, 3),
        "keywords": round(keywords, 3)
    }

# ---------------- UI Routes ----------------
@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    files = os.listdir(PROJECT_DIR)
    rubric_uploaded = os.path.exists(RUBRIC_FILE)

    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "files": files,
            "rubric_uploaded": rubric_uploaded
        }
    )

# ---------------- Upload ----------------
@app.post("/upload_project")
async def upload_projects(files: list[UploadFile] = File(...)):
    for file in files:
        path = os.path.join(PROJECT_DIR, file.filename)
        with open(path, "wb") as f:
            f.write(await file.read())
    return JSONResponse({"status": "projects_uploaded"})

@app.post("/upload_rubric")
async def upload_rubric(file: UploadFile = File(...)):
    with open(RUBRIC_FILE, "wb") as f:
        f.write(await file.read())
    return JSONResponse({"status": "rubric_uploaded"})

# ---------------- Evaluate ----------------
@app.get("/evaluate", response_class=HTMLResponse)
def evaluate(request: Request):
    if not os.path.exists(RUBRIC_FILE):
        return HTMLResponse("<h3>Error: Rubric not uploaded</h3><a href='/'>Go back</a>")

    rubric_text = extract_text(RUBRIC_FILE)
    results = []

    for filename in os.listdir(PROJECT_DIR):
        project_path = os.path.join(PROJECT_DIR, filename)
        project_text = extract_text(project_path)

        sections = []
        total = 0

        for section, max_marks in rubric_structure.items():
            section_text = project_text if section.lower() in project_text.lower() else ""
            score, features = model_score(section_text, rubric_text)

            marks = int(score * max_marks)
            total += marks

            sections.append({
                "name": section,
                "marks": marks,
                "max": max_marks,
                "score": score,
                "features": features
            })

        results.append({
            "filename": filename,
            "sections": sections,
            "total": total
        })

    return templates.TemplateResponse(
        "results.html",
        {
            "request": request,
            "results": results
        }
    )

# ---------------- Excel Export ----------------
@app.get("/export_excel")
def export_excel():
    if not os.path.exists(RUBRIC_FILE):
        return JSONResponse({"error": "Rubric not uploaded"})

    rubric_text = extract_text(RUBRIC_FILE)
    scores = []

    for filename in os.listdir(PROJECT_DIR):
        project_path = os.path.join(PROJECT_DIR, filename)
        project_text = extract_text(project_path)

        total = 0
        for section, max_marks in rubric_structure.items():
            section_text = project_text if section.lower() in project_text.lower() else ""
            score, _ = model_score(section_text, rubric_text)
            total += int(score * max_marks)

        scores.append({"name": filename, "marks": total})

    # Sort high → low
    scores = sorted(scores, key=lambda x: x["marks"], reverse=True)

    # Create Excel
    wb = Workbook()
    ws = wb.active
    ws.title = "Results"
    ws.append(["Name", "Marks"])

    for s in scores:
        ws.append([s["name"], s["marks"]])

    file_path = "Smart_Evaluation_Results.xlsx"
    wb.save(file_path)

    return FileResponse(
        path=file_path,
        filename="Smart_Evaluation_Results.xlsx",
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )
