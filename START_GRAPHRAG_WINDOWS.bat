@echo off
REM Demo KB_diabet GraphRAG (khong can PyTorch). Mo http://127.0.0.1:8010
cd /d "%~dp0"
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
python -m pip install -q neo4j requests beautifulsoup4 pypdf fastapi uvicorn scikit-learn networkx
if not exist data\kb\kb_diabet.json ( python -m scripts.build_kb )
REM Neu Neo4j dang chay va da nap KB thi GraphRAG tu dung Neo4j, neu khong dung ban JSON cuc bo.
REM Bat Neo4j (KB_diabet) neu co Docker; khong co thi GraphRAG tu dung ban JSON cuc bo.
where docker >nul 2>&1 && ( docker compose up -d neo4j >nul 2>&1 && echo Neo4j: http://localhost:7474 )
start "" http://127.0.0.1:8010
python -m uvicorn app.graphrag.api:standalone --host 127.0.0.1 --port 8010
pause
