import streamlit as st
import subprocess
import sys
import os
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(page_title="Task Creator UI", layout="wide")

st.title("Auto🧙🏾‍♂️ Task Creator UI")
st.markdown("Welcome to the Task Creator! Enter your task below and watch the agents work in real-time.")

if not os.getenv("OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY") == "your_openai_api_key_here":
    st.warning("⚠️ OPENAI_API_KEY is not set in the .env file. Using a mock/test mode for demonstration purposes.")
    os.environ["OPENAI_API_KEY"] = "sk-test-key-for-demonstration-purposes-only"

task_description = st.text_area("Task Description", "Create a simple maze game", height=100)

if st.button("Start Task Creator"):
    # Write the task to originalTask.txt
    with open("originalTask.txt", "w", encoding="utf-8") as f:
        f.write(task_description)
    
    st.info("Task saved. Starting the agents...")
    
    # Create a placeholder for the log output
    log_placeholder = st.empty()
    
    # Run the taskCreator.py script
    process = subprocess.Popen(
        [sys.executable, "-u", "taskCreator.py"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        universal_newlines=True
    )
    
    log_output = ""
    
    # Read output line by line and update the UI
    for line in iter(process.stdout.readline, ''):
        log_output += line
        # Keep only the last 100 lines to prevent UI lag
        lines = log_output.split('\n')
        if len(lines) > 100:
            log_output = '\n'.join(lines[-100:])
        log_placeholder.code(log_output, language="log")
        
    process.stdout.close()
    return_code = process.wait()
    
    if return_code == 0:
        st.success("Task completed successfully!")
    else:
        st.error(f"Task failed with return code {return_code}")
        
    # Try to display the refactored code
    if os.path.exists("refactored_code.py"):
        st.subheader("Final Refactored Code")
        with open("refactored_code.py", "r", encoding="utf-8") as f:
            st.code(f.read(), language="python")
    elif os.path.exists("compiled_code.py"):
        st.subheader("Compiled Code (Refactoring might have failed)")
        with open("compiled_code.py", "r", encoding="utf-8") as f:
            st.code(f.read(), language="python")
