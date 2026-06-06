from fastapi import FastAPI, UploadFile, File
import shutil

from ocr import extract_text
from utils import clean_text
from model import grade

app = FastAPI()

@app.post("/check/")
async def check(answer_key: UploadFile = File(...),
                answer_sheet: UploadFile = File(...)):

    with open("key.pdf", "wb") as f:
        shutil.copyfileobj(answer_key.file, f)

    with open("sheet.pdf", "wb") as f:
        shutil.copyfileobj(answer_sheet.file, f)

    # OCR extraction
    correct_text = extract_text("key.pdf")
    student_text = extract_text("sheet.pdf")

    # Clean text
    correct_text = clean_text(correct_text)
    student_text = clean_text(student_text)

    # Grade
    marks = grade(student_text, correct_text)

    return {
        "marks": marks,
        "student_text": student_text,
        "correct_text": correct_text
    }