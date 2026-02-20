# database.py
import sqlite3
import pandas as pd
from datetime import datetime

DB_PATH = "data/academic_hub.db"

def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    
    # Tasks table
    c.execute('''
    CREATE TABLE IF NOT EXISTS tasks (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        title TEXT NOT NULL,
        category TEXT,
        deadline DATE,
        priority TEXT,
        status TEXT DEFAULT 'Pending',
        submitted BOOLEAN DEFAULT 0,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )''')
    
    # Documents table (for uploaded PDFs)
    c.execute('''
    CREATE TABLE IF NOT EXISTS documents (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        filename TEXT,
        uploaded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )''')
    
    # Academics table (attendance, marks, fees, achievements)
    c.execute('''
    CREATE TABLE IF NOT EXISTS academics (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        subject TEXT,
        attendance INTEGER,
        marks INTEGER,
        total_marks INTEGER DEFAULT 100,
        fee_reminder DATE,
        achievement TEXT,
        date DATE
    )''')
    
    # Scheduler table (for events/exams)
    c.execute('''
    CREATE TABLE IF NOT EXISTS scheduler (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        event_title TEXT NOT NULL,
        event_date DATE,
        event_type TEXT,  -- e.g. Exam, Meeting
        notes TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )''')
    
    # Notifications table
    c.execute('''
    CREATE TABLE IF NOT EXISTS notifications (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        message TEXT NOT NULL,
        type TEXT,
        task_id INTEGER,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        is_read BOOLEAN DEFAULT 0
    )''')
    
    conn.commit()
    conn.close()

def get_connection():
    return sqlite3.connect(DB_PATH)