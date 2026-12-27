
from fastapi import (
    FastAPI, UploadFile, File, HTTPException, Form, Depends
)
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from sqlalchemy.orm import Session
from pathlib import Path
import shutil
import uuid
import json
from PIL import Image, ImageDraw, ImageFont

from ml.pipeline.pcb_inspection import main as run_inspection

from backend.database import (
    Inspection,
    get_db
)


# ==========================================
# 1. FASTAPI APPLICATION
# ==========================================

app = FastAPI(
    title="PCB-Rescue API",
    description="Intelligent PCB Component Localization System",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = Path(__file__).resolve().parent.parent

UPLOAD_DIR = BASE_DIR / "uploads"
RESULT_DIR = BASE_DIR / "results"

UPLOAD_DIR.mkdir(exist_ok=True)
RESULT_DIR.mkdir(exist_ok=True)

app.mount(
    "/results",
    StaticFiles(directory=str(RESULT_DIR)),
    name="results"
)


# ==========================================
# 2. HOME AND HEALTH
# ==========================================

@app.get("/")
def home():

    return {
        "message": "Welcome to PCB-Rescue!",
        "project": "Intelligent PCB Component Localization",
        "status": "Backend is running"
    }


@app.get("/health")
def health_check():

    return {
        "status": "healthy",
        "backend": "FastAPI",
        "database": "SQLite"
    }


# ==========================================
# 3. SAVE IMAGE
# ==========================================

def save_image(file: UploadFile, prefix: str):

    extension = Path(file.filename or "").suffix.lower()

    if extension not in {".jpg", ".jpeg", ".png"}:

        raise HTTPException(
            status_code=400,
            detail="Only JPG, JPEG and PNG images are allowed."
        )

    filename = f"{prefix}_{uuid.uuid4().hex}{extension}"

    file_path = UPLOAD_DIR / filename

    with file_path.open("wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    return filename


def generate_pdf(report, counts, output_path):

    page_width = 595
    page_height = 842
    rows_per_page = 29
    pages = []

    for page_index in range(
        0,
        max(len(report), 1),
        rows_per_page
    ):
        page = Image.new(
            "RGB",
            (page_width, page_height),
            "white"
        )
        draw = ImageDraw.Draw(page)
        font = ImageFont.load_default()

        draw.text((35, 35), "PCB-RESCUE INSPECTION REPORT", fill="black", font=font)
        draw.text((35, 60), f"Inspection summary", fill="#344054", font=font)
        draw.text(
            (35, 82),
            f"Normal: {counts['normal']}   "
            f"Displaced: {counts['displaced']}   "
            f"Missing: {counts['missing']}",
            fill="#344054",
            font=font
        )

        y = 125
        draw.text((35, y), "Component", fill="black", font=font)
        draw.text((220, y), "Status", fill="black", font=font)
        draw.text((420, y), "Displacement", fill="black", font=font)

        page_rows = report[page_index:page_index + rows_per_page]
        for row in page_rows:
            y += 22
            class_name = str(row.get("class_name", "Component"))[:24]
            status = str(row.get("status", "NORMAL")).replace("_", " ")
            displacement = row.get("displacement")
            displacement_text = (
                f"{float(displacement):.5f}"
                if displacement is not None
                else "-"
            )
            draw.text((35, y), class_name, fill="#344054", font=font)
            draw.text((220, y), status[:25], fill="#344054", font=font)
            draw.text((420, y), displacement_text, fill="#344054", font=font)

        draw.text(
            (35, page_height - 35),
            f"Page {len(pages) + 1}",
            fill="#667085",
            font=font
        )
        pages.append(page)

    pages[0].save(
        output_path,
        "PDF",
        resolution=100.0,
        save_all=True,
        append_images=pages[1:]
    )


# ==========================================
# 4. IMAGE UPLOAD API
# ==========================================

@app.post("/upload")
def upload_pcb_images(
    reference_image: UploadFile = File(...),
    test_image: UploadFile = File(...)
):

    reference_name = save_image(reference_image, "reference")

    try:
        test_name = save_image(test_image, "test")

    except Exception:
        (UPLOAD_DIR / reference_name).unlink(missing_ok=True)
        raise

    return {
        "message": "PCB images uploaded successfully!",
        "reference_image": reference_name,
        "test_image": test_name,
        "status": "uploaded"
    }


# ==========================================
# 5. RUN PCB INSPECTION
# ==========================================

@app.post("/inspect")
def inspect_pcb(
    reference_filename: str = Form(...),
    test_filename: str = Form(...),
    db: Session = Depends(get_db)
):

    # Validate filenames
    if (
        Path(reference_filename).name != reference_filename
        or Path(test_filename).name != test_filename
    ):

        raise HTTPException(
            status_code=400,
            detail="Invalid image filename."
        )

    reference_path = UPLOAD_DIR / reference_filename
    test_path = UPLOAD_DIR / test_filename

    if not reference_path.is_file() or not test_path.is_file():

        raise HTTPException(
            status_code=404,
            detail="PCB image not found."
        )

    try:

        # Run AI inspection
        result = run_inspection(
            reference_path=reference_path,
            test_path=test_path
        )

        report = result["report"]

        # Count component statuses
        normal_count = sum(
            1 for item in report
            if item.get("status") == "NORMAL"
        )

        displaced_count = sum(
            1 for item in report
            if item.get("status") == "POTENTIALLY DISPLACED"
        )

        missing_count = sum(
            1 for item in report
            if item.get("status") == "POSSIBLY MISSING"
        )

        # Save inspection in SQLite
        new_inspection = Inspection(
            reference_image=reference_filename,
            test_image=test_filename,
            normal_count=normal_count,
            displaced_count=displaced_count,
            missing_count=missing_count,
            report=json.dumps(report)
        )

        db.add(new_inspection)
        db.commit()
        db.refresh(new_inspection)

        inspection_dir = RESULT_DIR / "inspection" / str(new_inspection.id)
        inspection_dir.mkdir(parents=True, exist_ok=True)

        source_image = Path(result["inspection_image"])
        source_report = Path(result["inspection_report"])
        annotation_image = inspection_dir / "inspection_result.jpg"
        report_file = inspection_dir / "inspection_report.json"
        pdf_file = inspection_dir / "inspection_report.pdf"

        shutil.copy2(source_image, annotation_image)
        shutil.copy2(source_report, report_file)

        generate_pdf(
            report,
            {
                "normal": normal_count,
                "displaced": displaced_count,
                "missing": missing_count
            },
            pdf_file
        )

        annotation_url = f"/results/inspection/{new_inspection.id}/inspection_result.jpg"
        report_url = f"/results/inspection/{new_inspection.id}/inspection_report.json"
        pdf_url = f"/results/inspection/{new_inspection.id}/inspection_report.pdf"

        new_inspection.annotation_image = annotation_url
        new_inspection.report_file = report_url
        new_inspection.pdf_file = pdf_url
        db.commit()

        return {
            "message": "PCB inspection completed successfully!",
            "inspection_id": new_inspection.id,
            "status": "completed",
            "normal_count": normal_count,
            "displaced_count": displaced_count,
            "missing_count": missing_count,
            "inspection_results": report,
            "pipeline_metrics": result.get("pipeline_metrics", {}),
            "inspection_image": annotation_url,
            "inspection_report": report_url,
            "pdf_report": pdf_url
        }

    except HTTPException:
        raise

    except Exception as error:

        db.rollback()

        raise HTTPException(
            status_code=500,
            detail=f"PCB inspection failed: {str(error)}"
        )


# ==========================================
# 6. INSPECTION HISTORY
# ==========================================

@app.get("/history")
def get_inspection_history(
    db: Session = Depends(get_db)
):

    inspections = (
        db.query(Inspection)
        .order_by(Inspection.id.desc())
        .all()
    )

    return [
        {
            "id": item.id,
            "reference_image": item.reference_image,
            "test_image": item.test_image,
            "normal_count": item.normal_count,
            "displaced_count": item.displaced_count,
            "missing_count": item.missing_count,
            "inspection_date": item.inspection_date.isoformat(),
            "report": json.loads(item.report) if item.report else [],
            "inspection_image": item.annotation_image,
            "inspection_report": item.report_file,
            "pdf_report": item.pdf_file
        }
        for item in inspections
    ]


# ==========================================
# 7. GET ONE INSPECTION
# ==========================================

@app.get("/history/{inspection_id}")
def get_inspection(
    inspection_id: int,
    db: Session = Depends(get_db)
):

    item = db.query(Inspection).filter(
        Inspection.id == inspection_id
    ).first()

    if item is None:

        raise HTTPException(
            status_code=404,
            detail="Inspection record not found."
        )

    return {
        "id": item.id,
        "reference_image": item.reference_image,
        "test_image": item.test_image,
        "normal_count": item.normal_count,
        "displaced_count": item.displaced_count,
        "missing_count": item.missing_count,
        "inspection_date": item.inspection_date.isoformat(),
        "report": json.loads(item.report) if item.report else [],
        "inspection_image": item.annotation_image,
        "inspection_report": item.report_file,
        "pdf_report": item.pdf_file
    }


@app.get("/history/{inspection_id}/pdf")
def download_inspection_pdf(
    inspection_id: int,
    db: Session = Depends(get_db)
):

    item = db.query(Inspection).filter(
        Inspection.id == inspection_id
    ).first()

    if item is None or not item.pdf_file:
        raise HTTPException(
            status_code=404,
            detail="Inspection PDF not found."
        )

    pdf_path = BASE_DIR / item.pdf_file.lstrip("/")
    if not pdf_path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Inspection PDF file not found."
        )

    return FileResponse(
        pdf_path,
        media_type="application/pdf",
        filename=f"pcb_inspection_{inspection_id}.pdf"
    )
