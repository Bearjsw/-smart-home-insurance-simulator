@echo off
cd /d "%~dp0"
echo Streamlit 실행 중... 잠시 후 브라우저에서 http://localhost:8501 을 여세요.
python -m streamlit run app.py
pause
