from pathlib import Path
import re
import shutil

path = Path("backend/api/main.py")
backup = Path("logs/main.py.pre_final_security.py")
code = path.read_text()

if backup.exists():
    raise FileExistsError(backup)

changes = [
    (
        "import json\n",
        "import json\nfrom collections import OrderedDict, deque\nfrom time import monotonic\n",
        "imports",
    ),
    (
        "from fastapi import FastAPI, HTTPException, Query\n",
        "from fastapi import FastAPI, HTTPException, Query, Request\n",
        "Request import",
    ),
    (
        "from fastapi.responses import FileResponse\n",
        "from fastapi.responses import FileResponse, JSONResponse\n",
        "JSONResponse import",
    ),
    (
        '"validation_fraud_cases": 560,',
        '"validation_fraud_cases": None,',
        "fraud count",
    ),
    (
        '"global_account_nodes": 9073900,',
        '"global_account_nodes": None,',
        "account count",
    ),
    (
        '"Node IDs are internal integer identifiers from the project node mapping."',
        '"Public graph identifiers are pseudonymized; internal account identifiers are withheld."',
        "node description",
    ),
    (
        '"join_key": "edge_id",',
        '"join_key": "precomputed edge_id alignment",',
        "join description",
    ),
    (
        '"xgboost": "Verified against the validation graph edge store",',
        '"xgboost": "Prejoined validation predictions",',
        "XGBoost description",
    ),
    (
        '"graphsage": "Verified against the validation graph edge store",',
        '"graphsage": "Prejoined validation predictions",',
        "GraphSAGE description",
    ),
    (
        '"calibrated_xgboost": "Aligned validation prediction artifact",',
        '"calibrated_xgboost": "Prejoined calibrated validation predictions",',
        "calibration description",
    ),
]

for old, new, name in changes:
    count = code.count(old)
    if count != 1:
        raise RuntimeError(f"{name}: expected 1 match, found {count}")
    code = code.replace(old, new, 1)

code, count = re.subn(
    r'(?m)^\s*"[^"\n]*actual fraud label[^"\n]*",\s*$',
    '            "Individual ground-truth labels are withheld from public responses.",',
    code,
    count=1,
)

if count != 1:
    raise RuntimeError("Ground-truth description not found")

middleware = '''

# Lightweight single-worker request limits for the public research demo.
_RATE_LIMIT_RULES = {
    ("POST", "/api/v1/score"): (8, 60),
    ("GET", "/api/v1/graph/network"): (20, 60),
    ("GET", "/api/v1/transactions"): (60, 60),
}

_RATE_LIMIT_BUCKETS = OrderedDict()
_RATE_LIMIT_MAX_KEYS = 4096


@app.middleware("http")
async def public_api_rate_limit(request: Request, call_next):
    method = request.method.upper()
    path = request.url.path

    rule = _RATE_LIMIT_RULES.get((method, path))

    if rule is None and method == "GET" and path.startswith(
        "/api/v1/transactions/"
    ):
        rule = (60, 60)
        path = "/api/v1/transactions"

    if rule is None:
        return await call_next(request)

    limit, window = rule
    client_ip = request.client.host if request.client else "unknown"
    key = (client_ip, path)
    now = monotonic()

    bucket = _RATE_LIMIT_BUCKETS.setdefault(key, deque())

    while bucket and now - bucket[0] >= window:
        bucket.popleft()

    if len(bucket) >= limit:
        retry = max(1, int(window - (now - bucket[0]) + 0.999))
        return JSONResponse(
            status_code=429,
            content={"detail": "Request limit reached. Please retry later."},
            headers={"Retry-After": str(retry)},
        )

    bucket.append(now)
    _RATE_LIMIT_BUCKETS.move_to_end(key)

    while len(_RATE_LIMIT_BUCKETS) > _RATE_LIMIT_MAX_KEYS:
        _RATE_LIMIT_BUCKETS.popitem(last=False)

    return await call_next(request)

'''

if "_RATE_LIMIT_RULES" in code:
    raise RuntimeError("Rate limiter already exists")

if code.count("CORS_ORIGINS = [") != 1:
    raise RuntimeError("CORS insertion point not found")

code = code.replace(
    "CORS_ORIGINS = [",
    middleware + "\nCORS_ORIGINS = [",
    1,
)

backup.parent.mkdir(parents=True, exist_ok=True)
shutil.copy2(path, backup)
path.write_text(code)

print("PASS: Rate limiter installed")
print("PASS: Graph aggregate counts withheld")
print("PASS: Internal identifiers described correctly")
print("Backup:", backup)
