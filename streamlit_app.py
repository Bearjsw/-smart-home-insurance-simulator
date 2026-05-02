# -*- coding: utf-8 -*-
"""Streamlit Community Cloud 기본 진입 파일명(streamlit_app.py) 호환용 래퍼."""
from __future__ import annotations

import runpy
from pathlib import Path

runpy.run_path(str(Path(__file__).resolve().parent / "app.py"), run_name="__main__")
