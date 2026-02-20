# app.py
import streamlit as st
import pandas as pd
from database import init_db, get_connection
import os
from datetime import datetime, timedelta
import pypdf
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import nltk
from nltk.tokenize import sent_tokenize

# ────────────────────────────────────────────────
# Page configuration
# ────────────────────────────────────────────────
st.set_page_config(
    page_title="Student Unified Academic Hub",
    page_icon="🎓",
    layout="wide"
)

# Initialize database once
if "db_initialized" not in st.session_state:
    init_db()
    st.session_state.db_initialized = True

# ────────────────────────────────────────────────
# Sidebar
# ────────────────────────────────────────────────
st.sidebar.title("Academic Hub")
st.sidebar.markdown("---")
page = st.sidebar.radio(
    "Main Menu",
    options=[
        "Dashboard",
        "Tasks & Assignments",
        "Smart Scheduler",
        "AI Doubt Assistant",
        "Academic Records",
        "Notifications"
    ]
)

# ────────────────────────────────────────────────
# Improved PDF Processing & Embeddings for AI
# ────────────────────────────────────────────────
@st.cache_resource
def load_embedding_model():
    return SentenceTransformer('all-MiniLM-L6-v2')

embedding_model = load_embedding_model()

if 'pdf_data' not in st.session_state:
    st.session_state.pdf_data = {}
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'index' not in st.session_state:
    st.session_state.index = None

def process_pdf(file_path, filename):
    try:
        reader = pypdf.PdfReader(file_path)
        chunks = []
        pages = []
        for page_num, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
                for para in paragraphs:
                    sentences = sent_tokenize(para)
                    if sentences:
                        chunk = ' '.join(sentences)
                        if len(chunk) > 60:
                            chunks.append(chunk)
                            pages.append(page_num)
        if chunks:
            embeddings = embedding_model.encode(chunks).astype('float32')
            return {'chunks': chunks, 'embeddings': embeddings, 'pages': pages}
        return None
    except Exception as e:
        st.error(f"Error processing {filename}: {str(e)}")
        return None

# ────────────────────────────────────────────────
# Main content
# ────────────────────────────────────────────────
st.title("Student Unified Academic Hub")

if page == "Dashboard":
    st.markdown("### Welcome to your central academic workspace")
    conn = get_connection()
    df_tasks = pd.read_sql_query("SELECT * FROM tasks", conn)
    df_academics = pd.read_sql_query("SELECT * FROM academics", conn)
    df_scheduler = pd.read_sql_query("SELECT * FROM scheduler", conn)
    conn.close()
    
    pending_tasks = len(df_tasks[df_tasks["status"] == "Pending"])
    high_priority = len(df_tasks[df_tasks["priority"] == "High ⚠️"])
    upcoming_events = len(df_scheduler)
    average_marks = df_academics['marks'].mean() if not df_academics.empty else 0
    
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Pending Tasks", pending_tasks)
    col2.metric("High Priority", high_priority)
    col3.metric("Upcoming Events", upcoming_events)
    col4.metric("Average Marks", f"{average_marks:.1f}%")
    
    if pending_tasks == 0:
        st.success("All tasks are under control!")
    elif high_priority > 0:
        st.warning(f"You have {high_priority} high-priority tasks!")

elif page == "Tasks & Assignments":
    st.header("Tasks & Assignments")
    tab1, tab2 = st.tabs(["Add New Task", "View & Manage Tasks"])
    
    with tab1:
        with st.form(key="add_task_form", clear_on_submit=True):
            title = st.text_input("Task Title *", placeholder="e.g. Submit DBMS Assignment")
            category = st.selectbox("Category", ["Academic", "Club Activity", "Personal", "Other"])
            col_d, col_p = st.columns(2)
            with col_d:
                deadline = st.date_input("Deadline *", min_value=datetime.today().date())
            with col_p:
                priority = st.selectbox("Priority", ["High ⚠️", "Medium", "Low"])
            submit_button = st.form_submit_button("Add Task")
            
            if submit_button:
                if not title.strip() or not deadline:
                    st.error("Title and Deadline are required.")
                else:
                    try:
                        conn = get_connection()
                        c = conn.cursor()
                        c.execute("""
                            INSERT INTO tasks (title, category, deadline, priority, status)
                            VALUES (?, ?, ?, ?, 'Pending')
                        """, (title.strip(), category, str(deadline), priority))
                        conn.commit()
                        conn.close()
                        st.success("Task added!")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Error: {str(e)}")

    with tab2:
        conn = get_connection()
        df = pd.read_sql_query("""
            SELECT id, title, category, deadline, priority, status, submitted
            FROM tasks
            ORDER BY
                CASE priority
                    WHEN 'High ⚠️' THEN 1
                    WHEN 'Medium' THEN 2
                    WHEN 'Low' THEN 3
                END,
                deadline ASC
        """, conn)
        conn.close()
        
        if df.empty:
            st.info("No tasks yet — add your first one above!")
        else:
            for index, row in df.iterrows():
                cols = st.columns([4, 2, 2, 1, 1, 1])
                cols[0].write(row['title'])
                cols[1].write(row['category'])
                cols[2].write(row['deadline'])
                cols[3].write(row['priority'])
                
                submitted_now = cols[4].checkbox(
                    "Submitted",
                    value=bool(row['submitted']),
                    key=f"submit_{row['id']}_{index}"
                )
                if submitted_now != bool(row['submitted']):
                    new_submitted = 1 if submitted_now else 0
                    new_status = "Completed" if submitted_now else "Pending"
                    conn = get_connection()
                    c = conn.cursor()
                    c.execute("""
                        UPDATE tasks
                        SET submitted = ?, status = ?
                        WHERE id = ?
                    """, (new_submitted, new_status, row['id']))
                    conn.commit()
                    conn.close()
                    st.success(f"Updated: {row['title']} → {new_status}")
                    st.rerun()
                
                if cols[5].button("Delete", key=f"del_{row['id']}_{index}"):
                    conn = get_connection()
                    c = conn.cursor()
                    c.execute("DELETE FROM tasks WHERE id = ?", (row['id'],))
                    conn.commit()
                    conn.close()
                    st.success(f"Deleted: {row['title']}")
                    st.rerun()

elif page == "Smart Scheduler":
    st.header("Smart Scheduler")
    st.markdown("Plan your days, weeks, and exams with smart prioritization.")
    
    tab1, tab2 = st.tabs(["Add Event", "View Schedule"])
    
    with tab1:
        with st.form(key="add_event_form", clear_on_submit=True):
            title = st.text_input("Event Title *", placeholder="e.g. Math Exam")
            event_type = st.selectbox("Type", ["Exam", "Meeting", "Study Session", "Other"])
            event_date = st.date_input("Date *", min_value=datetime.today().date())
            notes = st.text_area("Notes")
            submit_button = st.form_submit_button("Add Event")
            
            if submit_button:
                if not title.strip() or not event_date:
                    st.error("Title and Date are required.")
                else:
                    try:
                        conn = get_connection()
                        c = conn.cursor()
                        c.execute("""
                            INSERT INTO scheduler (event_title, event_type, event_date, notes)
                            VALUES (?, ?, ?, ?)
                        """, (title.strip(), event_type, str(event_date), notes))
                        conn.commit()
                        conn.close()
                        st.success("Event added!")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Error: {str(e)}")

    with tab2:
        conn = get_connection()
        df = pd.read_sql_query("SELECT * FROM scheduler ORDER BY event_date ASC", conn)
        conn.close()
        
        if df.empty:
            st.info("No events scheduled yet.")
        else:
            today = datetime.today().date()
            for index, row in df.iterrows():
                event_date = datetime.strptime(row['event_date'], '%Y-%m-%d').date()
                days_left = (event_date - today).days
                if days_left < 0:
                    color = "red"
                elif days_left <= 3:
                    color = "orange"
                else:
                    color = "green"
                st.markdown(f"**{row['event_title']}** ({row['event_type']}) - {row['event_date']} ({days_left} days left) - Notes: {row['notes']}", unsafe_allow_html=True)
                st.markdown(f"<span style='color:{color};'>Status: {'Past' if days_left < 0 else 'Upcoming'}</span>", unsafe_allow_html=True)
                st.markdown("---")

elif page == "AI Doubt Assistant":
    st.header("AI Doubt Assistant")
    st.markdown("Ask questions **strictly based on** your uploaded study materials (PDFs only).")
    
    uploaded_files = st.file_uploader(
        "Upload PDF study materials",
        type=["pdf"],
        accept_multiple_files=True
    )
    
    if uploaded_files:
        for uploaded_file in uploaded_files:
            filename = uploaded_file.name
            if filename in st.session_state.pdf_data:
                st.info(f"{filename} already processed.")
                continue
            save_path = os.path.join("pdfs", filename)
            with open(save_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            pdf_info = process_pdf(save_path, filename)
            if pdf_info:
                st.session_state.pdf_data[filename] = pdf_info
                if st.session_state.pdf_data:
                    all_embeddings = np.vstack([d['embeddings'] for d in st.session_state.pdf_data.values()])
                    dimension = all_embeddings.shape[1]
                    st.session_state.index = faiss.IndexFlatL2(dimension)
                    st.session_state.index.add(all_embeddings)
                conn = get_connection()
                c = conn.cursor()
                c.execute("INSERT INTO documents (filename) VALUES (?)", (filename,))
                conn.commit()
                conn.close()
                st.success(f"Processed: {filename}")
    
    if st.session_state.pdf_data:
        st.subheader("Uploaded Documents")
        st.write(" • " + " • ".join(st.session_state.pdf_data.keys()))
    
    st.subheader("Ask your question")
    
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    question = st.chat_input("Type your doubt here (e.g. 'Explain binary search')")
    if question:
        st.session_state.chat_history.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        
        if st.session_state.index is None or not st.session_state.pdf_data:
            answer = "Please upload at least one PDF first."
        else:
            q_embedding = embedding_model.encode([question]).astype('float32')
            distances, indices = st.session_state.index.search(q_embedding, k=5)
            relevant = []
            offset = 0
            for filename, data in st.session_state.pdf_data.items():
                chunk_count = len(data['chunks'])
                for idx in indices[0]:
                    if offset <= idx < offset + chunk_count:
                        local_idx = idx - offset
                        chunk_text = data['chunks'][local_idx]
                        page = data['pages'][local_idx]
                        relevant.append((chunk_text, filename, page))
                offset += chunk_count
            if relevant:
                parts = []
                for text, fname, pg in relevant[:3]:
                    parts.append(f"**From {fname}** (page ≈{pg}):\n{text[:450]}...")
                context = "\n\n".join(parts)
                answer = f"**Answer based only on your uploaded materials:**\n\n{context}"
                if len(context) > 2000:
                    answer += "\n\n*(Truncated — check source PDFs for full details)*"
            else:
                answer = "No relevant information found in the uploaded documents."
        
        st.session_state.chat_history.append({"role": "assistant", "content": answer})
        with st.chat_message("assistant"):
            st.markdown(answer)

elif page == "Academic Records":
    st.header("Academic Dashboard")
    st.markdown("Track attendance, marks, fees, and achievements.")
    
    tab1, tab2 = st.tabs(["Add Record", "View Records"])
    
    with tab1:
        with st.form(key="add_academic_form", clear_on_submit=True):
            subject = st.text_input("Subject *")
            attendance = st.number_input("Attendance (days)", min_value=0)
            marks = st.number_input("Marks Obtained", min_value=0)
            total_marks = st.number_input("Total Marks", min_value=1, value=100)
            fee_reminder = st.date_input("Fee Reminder Date")
            achievement = st.text_area("Achievement")
            date = st.date_input("Date *", value=datetime.today().date())
            submit_button = st.form_submit_button("Add Record")
            
            if submit_button:
                if not subject.strip() or not date:
                    st.error("Subject and Date are required.")
                else:
                    try:
                        conn = get_connection()
                        c = conn.cursor()
                        c.execute("""
                            INSERT INTO academics (subject, attendance, marks, total_marks, fee_reminder, achievement, date)
                            VALUES (?, ?, ?, ?, ?, ?, ?)
                        """, (subject.strip(), attendance, marks, total_marks, str(fee_reminder), achievement, str(date)))
                        conn.commit()
                        conn.close()
                        st.success("Record added!")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Error: {str(e)}")

    with tab2:
        conn = get_connection()
        df = pd.read_sql_query("SELECT * FROM academics ORDER BY date DESC", conn)
        conn.close()
        
        if df.empty:
            st.info("No records yet.")
        else:
            st.dataframe(df)
            average_attendance = df['attendance'].mean()
            average_marks = (df['marks'] / df['total_marks'] * 100).mean()
            st.metric("Average Attendance", f"{average_attendance:.1f} days")
            st.metric("Average Grade", f"{average_marks:.1f}%")
            
            if not df[df['fee_reminder'].notnull()].empty:
                st.subheader("Fee Reminders")
                for _, row in df.iterrows():
                    if row['fee_reminder']:
                        st.info(f"{row['subject']}: Fee due on {row['fee_reminder']}")

            if not df[df['achievement'].notnull()].empty:
                st.subheader("Achievements")
                for _, row in df.iterrows():
                    if row['achievement']:
                        st.success(f"{row['date']}: {row['achievement']}")

elif page == "Notifications":
    st.header("🛎️ Notifications & Alerts")
    st.markdown("Stay on top of deadlines, priorities, and overdue tasks.")
    
    conn = get_connection()
    df_tasks = pd.read_sql_query("""
        SELECT id, title, category, deadline, priority, status, submitted
        FROM tasks
        WHERE status = 'Pending' OR status = 'Overdue'
        ORDER BY deadline ASC
    """, conn)
    conn.close()
    
    if df_tasks.empty:
        st.success("No pending notifications — you're all caught up! 🎉")
    else:
        today = datetime.today().date()
        overdue = []
        due_today = []
        due_soon = []
        high_priority = []
        
        for _, row in df_tasks.iterrows():
            deadline_date = datetime.strptime(row['deadline'], '%Y-%m-%d').date()
            days_left = (deadline_date - today).days
            
            if days_left < 0:
                overdue.append(row)
            elif days_left == 0:
                due_today.append(row)
            elif days_left <= 3:
                due_soon.append(row)
            
            if row['priority'] == 'High ⚠️' and row['status'] == 'Pending':
                high_priority.append(row)
        
        if overdue:
            st.subheader("Overdue Tasks (Act Now!)")
            for row in overdue:
                st.error(f"**{row['title']}** (Due: {row['deadline']}) - {row['category']}")
        
        if due_today:
            st.subheader("Due Today")
            for row in due_today:
                st.warning(f"**{row['title']}** - {row['category']} (Priority: {row['priority']})")
        
        if due_soon:
            st.subheader("Upcoming (Next 3 Days)")
            for row in due_soon:
                st.info(f"**{row['title']}** (Due: {row['deadline']}) - {row['category']} ({days_left} days left)")
        
        if high_priority:
            st.subheader("High Priority Pending")
            for row in high_priority:
                st.warning(f"**{row['title']}** (Due: {row['deadline']}) - {row['category']}")
        
        st.markdown("---")
        col1, col2, col3 = st.columns(3)
        col1.metric("Overdue", len(overdue), delta_color="inverse")
        col2.metric("Due Today", len(due_today))
        col3.metric("High Priority", len(high_priority))
        
        st.caption("Notifications refresh automatically.")

else:
    st.info(f"Section '{page}' is under development. Coming soon...")