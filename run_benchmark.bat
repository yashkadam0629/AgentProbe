@echo off
REM AgentProbe: one-click benchmark run on Windows.
REM Needs Python 3.10+ and a free Groq API key (https://console.groq.com/keys).
cd /d "%~dp0"
if not exist .venv (
  echo Creating virtual environment...
  python -m venv .venv
  call .venv\Scripts\activate
  pip install -q -r requirements.txt
) else (
  call .venv\Scripts\activate
)
if "%GROQ_API_KEY%"=="" set /p GROQ_API_KEY=Paste your Groq API key and press Enter: 
echo.
echo Running the benchmark. It is safe to close this window; run this file again to resume.
python scripts\run_benchmark.py --models llama-3.3-70b-versatile llama-3.1-8b-instant --strategies react plan_execute reflect
python scripts\report.py
echo.
echo Finished. Results are in results\episodes.jsonl and reports\
pause
