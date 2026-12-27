
from sqlalchemy import (
    create_engine, Column, Integer, String, DateTime, Text,
    inspect, text
)
from sqlalchemy.orm import declarative_base, sessionmaker
from datetime import datetime
from pathlib import Path

# Database location
BASE_DIR = Path(__file__).resolve().parent
DATABASE_URL = f"sqlite:///{BASE_DIR / 'pcb_rescue.db'}"

# Create database connection
engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False}
)

SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine
)

Base = declarative_base()


# Inspection history table
class Inspection(Base):

    __tablename__ = "inspections"

    id = Column(Integer, primary_key=True, index=True)

    reference_image = Column(String, nullable=False)

    test_image = Column(String, nullable=False)

    normal_count = Column(Integer, default=0)

    displaced_count = Column(Integer, default=0)

    missing_count = Column(Integer, default=0)

    inspection_date = Column(
        DateTime,
        default=datetime.utcnow
    )

    report = Column(Text)

    annotation_image = Column(String)

    report_file = Column(String)

    pdf_file = Column(String)


# Create database tables
Base.metadata.create_all(bind=engine)


def migrate_inspection_columns():

    columns = {
        column["name"]
        for column in inspect(engine).get_columns("inspections")
    }

    migrations = {
        "annotation_image": "VARCHAR",
        "report_file": "VARCHAR",
        "pdf_file": "VARCHAR"
    }

    with engine.begin() as connection:
        for column_name, column_type in migrations.items():
            if column_name not in columns:
                connection.execute(text(
                    f"ALTER TABLE inspections ADD COLUMN "
                    f"{column_name} {column_type}"
                ))


migrate_inspection_columns()


# Database session
def get_db():

    db = SessionLocal()

    try:
        yield db

    finally:
        db.close()
