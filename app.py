"""
Entry point chính để khởi chạy giao diện ứng dụng Streamlit của Agentic PIT.

Cách sử dụng:
    streamlit run app.py
"""

import os
import sys
from pathlib import Path

# Đảm bảo thư mục gốc dự án luôn nằm trong PYTHONPATH
ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.ui.streamlit_app import main

if __name__ == "__main__":
    main()
