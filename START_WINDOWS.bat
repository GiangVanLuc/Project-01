@echo off
cd /d "%~dp0"
where py >nul 2>&1
if %ERRORLEVEL%==0 (set "PY=py") else (set "PY=python")
if not exist .venv ( %PY% -m venv .venv )
call .venv\Scripts\activate.bat
python -m pip install -r requirements.txt
if not exist models\diabetes_mlp.pt ( python -m scripts.setup_demo )
REM Bat Neo4j (KB_diabet) neu co Docker; khong co thi GraphRAG tu dung ban JSON cuc bo.
where docker >nul 2>&1 && ( docker compose up -d neo4j >nul 2>&1 && echo Neo4j: http://localhost:7474 )
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
pause
