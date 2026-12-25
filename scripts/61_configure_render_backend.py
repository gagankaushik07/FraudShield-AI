from pathlib import Path
import shutil

path = Path("backend/api/main.py")
backup = Path("logs/main.py.pre_render_deployment.py")
backup.parent.mkdir(parents=True, exist_ok=True)

code = path.read_text()

if backup.exists():
    raise FileExistsError(f"Backup already exists: {backup}")

replacements = [
    (
        "from fastapi import FastAPI, HTTPException, Query\n",
        "from fastapi import FastAPI, HTTPException, Query\n"
        "from fastapi.responses import FileResponse\n"
        "from fastapi.staticfiles import StaticFiles\n",
        1,
    ),
    (
        'ROOT = Path(__file__).resolve().parents[2]',
        'PROJECT_ROOT = Path(__file__).resolve().parents[2]\n'
        'ROOT = Path(os.getenv(\n'
        '    "FRAUDSHIELD_ASSET_ROOT",\n'
        '    str(PROJECT_ROOT / "deployment" / "assets"),\n'
        ')).resolve()\n'
        'FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"',
        1,
    ),
    (
        '        "local_shap": LOCAL_SHAP_PATH,\n',
        '        "local_shap": LOCAL_SHAP_PATH,\n'
        '        "graph_edges": GRAPH_EDGE_PATH,\n'
        '        "graph_xgboost": GRAPH_XGB_PATH,\n'
        '        "graph_calibrated": GRAPH_CALIBRATED_PATH,\n'
        '        "graph_graphsage": GRAPH_SAGE_PATH,\n',
        1,
    ),
    (
        '        "e.isFraud = x.isFraud",\n',
        "",
        1,
    ),
    (
        '        "e.isFraud = c.isFraud",\n',
        "",
        1,
    ),
    (
        '        "e.isFraud = g.isFraud",\n',
        "",
        1,
    ),
    (
        '            e.isFraud,\n',
        "",
        1,
    ),
    (
        '            is_fraud,\n',
        "",
        1,
    ),
    (
        '        actual_fraud = int(is_fraud)\n',
        "",
        1,
    ),
    (
        '    actual_fraud_edges = 0\n',
        "",
        1,
    ),
    (
        '        if actual_fraud == 1:\n'
        '            actual_fraud_edges += 1\n\n',
        "",
        1,
    ),
    (
        '    center_node: int | None = Query(default=None, ge=0),\n',
        "",
        1,
    ),
    (
        '    if center_node is not None:\n'
        '        conditions.append("(e.src_node = ? OR e.dst_node = ?)")\n'
        '        parameters.extend([center_node, center_node])\n\n',
        "",
        1,
    ),
]

# Validate every expected source pattern before changing anything.
for old, new, expected in replacements:
    actual = code.count(old)
    if actual != expected:
        raise RuntimeError(
            f"Expected {expected} occurrence(s), found {actual}: {old[:100]!r}"
        )

new_root = '''@app.get("/", tags=["System"])
def root():
    index_file = FRONTEND_DIST / "index.html"

    if index_file.is_file():
        return FileResponse(index_file)

    return {
        "project": "FraudShield AI",
        "service": "FraudShield AI API",
        "version": app.version,
        "status": "running",
        "documentation": "/docs",
        "health": "/api/health",
    }
'''

old_root = '''@app.get("/", tags=["System"])
def root():
    return {
        "project": "FraudShield AI",
        "service": "FraudShield AI API",
        "version": app.version,
        "status": "running",
        "documentation": "/docs",
        "health": "/api/health",
    }
'''

if code.count(old_root) != 1:
    raise RuntimeError("Could not locate exact root route.")

new_code = code

for old, new, _ in replacements:
    new_code = new_code.replace(old, new, 1)

new_code = new_code.replace(old_root, new_root, 1)

mount = '''

# Serve the Vite production build from the same public web service.
if FRONTEND_DIST.is_dir():
    app.mount(
        "/",
        StaticFiles(directory=str(FRONTEND_DIST), html=True),
        name="frontend",
    )
'''

if 'name="frontend"' in new_code:
    raise RuntimeError("Frontend static mount already exists.")

new_code = new_code.rstrip() + "\n" + mount

shutil.copy2(path, backup)
path.write_text(new_code)

print("Render backend configuration applied.")
print("Original file backup:", backup)
print("Runtime assets:", ROOT if False else "deployment/assets")
print("Graph ground-truth SQL dependencies removed.")
print("Center-node filter removed.")
print("React production static serving configured.")
