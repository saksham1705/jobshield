
import sqlite3
import os
from datetime import datetime


# =====================================
# 1. DATABASE CONFIGURATION
# =====================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATABASE_DIR = os.path.join(BASE_DIR, "database")

DATABASE_PATH = os.path.join(
    DATABASE_DIR,
    "jobshield.db"
)


# =====================================
# 2. DATABASE CONNECTION
# =====================================

def get_connection():

    os.makedirs(DATABASE_DIR, exist_ok=True)

    connection = sqlite3.connect(DATABASE_PATH)

    connection.row_factory = sqlite3.Row

    return connection


# =====================================
# 3. INITIALIZE DATABASE
# =====================================

def initialize_database():

    connection = get_connection()

    try:

        connection.execute("""
            CREATE TABLE IF NOT EXISTS job_analyses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                company_profile TEXT,
                description TEXT NOT NULL,
                requirements TEXT,
                benefits TEXT,
                prediction TEXT NOT NULL,
                decision_score REAL,
                created_at TEXT NOT NULL
            )
        """)

        connection.commit()

        print("JobShield database initialized successfully!")

    finally:

        connection.close()


# =====================================
# 4. SAVE JOB ANALYSIS
# =====================================

def save_analysis(
    title,
    company_profile,
    description,
    requirements,
    benefits,
    prediction,
    decision_score
):

    connection = get_connection()

    try:

        connection.execute("""
            INSERT INTO job_analyses (
                title,
                company_profile,
                description,
                requirements,
                benefits,
                prediction,
                decision_score,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            title,
            company_profile,
            description,
            requirements,
            benefits,
            prediction,
            decision_score,
            datetime.now().isoformat(timespec="seconds")
        ))

        connection.commit()

        print("Job analysis saved successfully!")

    finally:

        connection.close()


# =====================================
# 5. RETRIEVE ALL JOB ANALYSES
# =====================================

def get_all_analyses():

    connection = get_connection()

    try:

        records = connection.execute("""
            SELECT *
            FROM job_analyses
            ORDER BY id DESC
        """).fetchall()

        return records

    finally:

        connection.close()
