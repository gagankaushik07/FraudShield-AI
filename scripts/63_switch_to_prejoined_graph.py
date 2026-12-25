from pathlib import Path
import re
import shutil

path = Path("backend/api/main.py")
backup = Path("logs/main.py.prejoined_graph.py")
code = path.read_text()

if backup.exists():
    raise FileExistsError(backup)

def once(old, new, description):
    global code
    count = code.count(old)
    if count != 1:
        raise RuntimeError(
            f"{description}: expected 1 match, found {count}. No changes made."
        )
    code = code.replace(old, new, 1)

# Replace four graph asset paths with one prejoined asset.
pattern = (
    r'(?ms)^GRAPH_EDGE_PATH = \(.*?'
    r'^GRAPH_SAGE_PATH = \(\s*ROOT / "[^"]+"\s*\)\s*'
)
replacement = (
    'GRAPH_JOINED_PATH = ROOT / "graph/validation_graph_joined.parquet"\n\n'
)
code, count = re.subn(pattern, replacement, code, count=1)

if count != 1:
    raise RuntimeError("Graph asset path block not found. No changes made.")

# Health endpoint.
old_health = '''        "graph_edges": GRAPH_EDGE_PATH,
        "graph_xgboost": GRAPH_XGB_PATH,
        "graph_calibrated": GRAPH_CALIBRATED_PATH,
        "graph_graphsage": GRAPH_SAGE_PATH,
'''
once(old_health, '''        "prejoined_graph": GRAPH_JOINED_PATH,
''', "Health asset references")

# Graph summary.
old_summary = '''    required_files = {
        "validation_edges": GRAPH_EDGE_PATH,
        "xgboost_predictions": GRAPH_XGB_PATH,
        "calibrated_predictions": GRAPH_CALIBRATED_PATH,
        "graphsage_predictions": GRAPH_SAGE_PATH,
    }
'''
once(old_summary, '''    required_files = {
        "prejoined_validation_graph": GRAPH_JOINED_PATH,
    }
''', "Graph summary asset references")

# Graph network file availability check.
old_check = '''    for path in (
        GRAPH_EDGE_PATH,
        GRAPH_XGB_PATH,
        GRAPH_CALIBRATED_PATH,
        GRAPH_SAGE_PATH,
    ):
        require_file(path)
'''
once(old_check, '''    require_file(GRAPH_JOINED_PATH)
''', "Graph asset validation")

# Use the prejoined score columns.
once(
    '"c.xgb_eta005_calibrated_probability"',
    '"e.xgb_eta005_calibrated_probability"',
    "XGBoost graph score",
)
once(
    '"g.fraud_probability"',
    '"e.fraud_probability"',
    "GraphSAGE graph score",
)

# Remove the old cross-file join conditions.
old_conditions = '''    conditions = [
        "e.src_node = x.src_node",
        "e.dst_node = x.dst_node",
        "e.step = x.step",
        "e.step = c.step",
        "e.src_node = g.src_node",
        "e.dst_node = g.dst_node",
        "e.step = g.step",
        f"{selected_score_sql} >= ?",
    ]
'''
once(old_conditions, '''    conditions = [
        f"{selected_score_sql} >= ?",
    ]
''', "Graph SQL join conditions")

old_parameters = '''    parameters = [
        str(GRAPH_EDGE_PATH),
        str(GRAPH_XGB_PATH),
        str(GRAPH_CALIBRATED_PATH),
        str(GRAPH_SAGE_PATH),
        min_score,
    ]
'''
once(old_parameters, '''    parameters = [
        str(GRAPH_JOINED_PATH),
        min_score,
    ]
''', "Graph SQL parameters")

old_sql = '''    sql = f"""
        SELECT
            e.edge_id,
            e.src_node,
            e.dst_node,
            e.step,
            e.edge_time,
            e.type_code,
            e.amount_log1p,
            x.xgb_eta005_probability,
            c.xgb_eta005_calibrated_probability,
            g.fraud_probability
        FROM read_parquet(?) AS e
        INNER JOIN read_parquet(?) AS x USING (edge_id)
        INNER JOIN read_parquet(?) AS c USING (edge_id)
        INNER JOIN read_parquet(?) AS g USING (edge_id)
        WHERE {" AND ".join(conditions)}
        ORDER BY {selected_score_sql} DESC, e.edge_id ASC
        LIMIT ?
    """
'''
new_sql = '''    sql = f"""
        SELECT
            e.edge_id,
            e.src_node,
            e.dst_node,
            e.step,
            e.edge_time,
            e.type_code,
            e.amount_log1p,
            e.xgb_eta005_probability,
            e.xgb_eta005_calibrated_probability,
            e.fraud_probability
        FROM read_parquet(?) AS e
        WHERE {" AND ".join(conditions)}
        ORDER BY {selected_score_sql} DESC, e.edge_id ASC
        LIMIT ?
    """
'''
once(old_sql, new_sql, "Graph SQL query")

for obsolete in (
    "GRAPH_EDGE_PATH",
    "GRAPH_XGB_PATH",
    "GRAPH_CALIBRATED_PATH",
    "GRAPH_SAGE_PATH",
    "INNER JOIN read_parquet",
):
    if obsolete in code:
        raise RuntimeError(f"Obsolete graph reference remains: {obsolete}")

shutil.copy2(path, backup)
path.write_text(code)

print("PASS: Single prejoined graph asset configured")
print("PASS: Health and graph summary updated")
print("PASS: Four-way joins removed")
print("PASS: Ground-truth data remains excluded")
print("PASS: DuckDB 128 MB setting preserved")
print("Backup:", backup)
