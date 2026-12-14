"""Create the Power BI semantic model (Direct Lake over the gold tables) and the report in the Fabric workspace.

    python tools/build_powerbi.py model     # create or update the semantic model, refresh it, run test queries
    python tools/build_powerbi.py report    # create or update the report
    python tools/build_powerbi.py dax "EVALUATE ..."
    python tools/build_powerbi.py project   # save both as a Power BI project (.pbip) under powerbi/

Needs the Azure CLI signed in and FABRIC_WORKSPACE_ID / FABRIC_LAKEHOUSE_ID set.
"""
import base64, json, os, subprocess, sys, time, urllib.error, urllib.request, uuid

WS, LH = os.environ["FABRIC_WORKSPACE_ID"], os.environ["FABRIC_LAKEHOUSE_ID"]
API, PBI = "https://api.fabric.microsoft.com/v1", "https://api.powerbi.com/v1.0/myorg"
MODEL_NAME, REPORT_NAME = "Vancouver Property Growth", "Vancouver Property Growth"
_tokens = {}


def token(resource):
    if resource not in _tokens:
        _tokens[resource] = subprocess.check_output(
            f"az account get-access-token --resource {resource} --query accessToken -o tsv", shell=True).decode().strip()
    return _tokens[resource]


def call(method, url, body=None):
    res = "https://analysis.windows.net/powerbi/api" if url.startswith(PBI) else "https://api.fabric.microsoft.com"
    req = urllib.request.Request(url, method=method, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Authorization": "Bearer " + token(res), "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req) as r:
            raw = r.read()
            return r.status, dict(r.headers), (json.loads(raw) if raw else {})
    except urllib.error.HTTPError as e:
        raise SystemExit(f"{method} {url}\nHTTP {e.code}: {e.read().decode(errors='replace')[:3000]}")


def wait(status, headers):
    """Follow a long-running operation to its end."""
    if status != 202:
        return
    loc = headers.get("Location") or headers.get("location")
    while True:
        time.sleep(3)
        _, _, st = call("GET", loc)
        if st.get("status") in ("Succeeded", "Failed"):
            if st["status"] == "Failed":
                raise SystemExit("operation failed: " + json.dumps(st)[:3000])
            return


def find(kind, name):
    _, _, items = call("GET", f"{API}/workspaces/{WS}/items?type={kind}")
    return next((i["id"] for i in items["value"] if i["displayName"] == name), None)


def upsert(kind, collection, name, parts):
    definition = {"parts": [{"path": p, "payload": base64.b64encode(json.dumps(c).encode()).decode(),
                             "payloadType": "InlineBase64"} for p, c in parts.items()]}
    item = find(kind, name)
    if item:
        s, h, _ = call("POST", f"{API}/workspaces/{WS}/{collection}/{item}/updateDefinition", {"definition": definition})
    else:
        s, h, _ = call("POST", f"{API}/workspaces/{WS}/{collection}", {"displayName": name, "definition": definition})
    wait(s, h)
    item = find(kind, name)
    print(("updated " if item else "created ") + kind, name, item)
    return item


# ----------------------------------------------------------------------------------------------- semantic model
TYPES = {"integer": "int64", "long": "int64", "double": "double", "string": "string", "boolean": "boolean"}
TABLES = {   # model table -> (lakehouse table, columns)
    "Year": ("gold_dim_year", [("year", "integer"), ("period", "string")]),
    "Legal Type": ("gold_dim_legal_type", [("legal_type", "string"), ("description", "string")]),
    "Neighbourhood": ("gold_dim_neighbourhood", [("neighbourhood_code", "string"), ("properties_2026", "long")]),
    "Zoning": ("gold_dim_zoning", [("zoning_district", "string"), ("zoning_classification", "string"),
                                   ("zoning_key", "integer")]),
    "Property": ("gold_dim_property", [
        ("folio", "string"), ("legal_type", "string"), ("n_years", "long"), ("g_boom", "double"),
        ("drop_17_20", "double"), ("g_recovery", "double"), ("volatility", "double"), ("peak_year", "double"),
        ("cagr", "double"), ("cluster", "integer"), ("tercile", "integer"), ("is_test", "boolean"),
        ("neighbourhood_code", "string"), ("zoning_class_legacy", "string"), ("year_built", "integer"),
        ("land_share_2006", "double"), ("in_panel", "boolean")]),
    "Fact": ("gold_fact_property_year", [
        ("folio", "string"), ("year", "integer"), ("legal_type", "string"), ("neighbourhood_code", "string"),
        ("zoning_key", "integer"), ("current_land_value", "long"), ("current_improvement_value", "long"),
        ("total_value", "long"), ("land_share", "double"), ("tax_levy", "double"), ("land_index_2006", "double"),
        ("cluster", "integer")]),
}
RELATIONSHIPS = [("year", "Year", "year"), ("legal_type", "Legal Type", "legal_type"),
                 ("neighbourhood_code", "Neighbourhood", "neighbourhood_code"), ("zoning_key", "Zoning", "zoning_key"),
                 ("folio", "Property", "folio")]
PANEL = "'Property'[in_panel] = TRUE()"
MEASURES = {
    "Fact": [
        ("Records", "COUNTROWS('Fact')", "#,0"),
        ("Properties", "DISTINCTCOUNT('Fact'[folio])", "#,0"),
        ("Median Land Value", "MEDIAN('Fact'[current_land_value])", "$#,0"),
        ("Mean Land Share", "AVERAGE('Fact'[land_share])", "0.00"),
        ("Panel Median Land Index", f"CALCULATE(MEDIAN('Fact'[land_index_2006]), {PANEL})", "0.00"),
        ("LAND Median Index 2026", "CALCULATE(MEDIAN('Fact'[land_index_2006]), 'Year'[year] = 2026, "
                                   "'Legal Type'[legal_type] = \"LAND\")", "0.00"),
    ],
    "Property": [
        ("Panel Properties", f"CALCULATE(COUNTROWS('Property'), {PANEL})", "#,0"),
        ("Median CAGR", f"CALCULATE(MEDIAN('Property'[cagr]), {PANEL})", "0.0%"),
        ("Log Change 2017-20", f"CALCULATE(AVERAGE('Property'[drop_17_20]), {PANEL})", "0.00"),
        ("Log Growth per Year 2020-26", f"CALCULATE(AVERAGE('Property'[g_recovery]), {PANEL})", "0.000"),
        ("Median Land Share 2006", f"CALCULATE(MEDIAN('Property'[land_share_2006]), {PANEL})", "0.00"),
    ],
}


def build_model():
    # Direct Lake on OneLake: the model reads the Delta tables directly, without the SQL analytics endpoint.
    onelake = f"https://onelake.dfs.fabric.microsoft.com/{WS}/{LH}"
    tables = []
    for name, (source, cols) in TABLES.items():
        tables.append({
            "name": name,
            "columns": [{"name": c, "dataType": TYPES[t], "sourceColumn": c, "summarizeBy": "none"} for c, t in cols],
            "measures": [{"name": m, "expression": e, "formatString": f} for m, e, f in MEASURES.get(name, [])],
            "partitions": [{"name": name, "mode": "directLake",
                            "source": {"type": "entity", "entityName": source,
                                       "expressionSource": "OneLake"}}],
        })
    bim = {"compatibilityLevel": 1604, "model": {
        "culture": "en-US", "defaultPowerBIDataSourceVersion": "powerBI_V3",
        "sourceQueryCulture": "en-US",
        "tables": tables,
        "relationships": [{"name": f"Fact_{t.replace(' ', '')}", "fromTable": "Fact", "fromColumn": fc,
                           "toTable": t, "toColumn": tc} for fc, t, tc in RELATIONSHIPS],
        "expressions": [{"name": "OneLake", "kind": "m", "expression":
                         f'let\n    Source = AzureStorage.DataLake("{onelake}", [HierarchicalNavigation=true])\nin\n    Source'}],
        "annotations": [{"name": "PBI_ProTooling", "value": "[\"DirectLake\"]"}],
    }}
    mid = upsert("SemanticModel", "semanticModels", MODEL_NAME,
                 {"definition.pbism": {"version": "4.0", "settings": {}}, "model.bim": bim})
    call("POST", f"{PBI}/groups/{WS}/datasets/{mid}/refreshes", {"type": "full"})
    for _ in range(60):
        time.sleep(5)
        _, _, r = call("GET", f"{PBI}/groups/{WS}/datasets/{mid}/refreshes?$top=1")
        st = r["value"][0]["status"] if r.get("value") else "Unknown"
        if st != "Unknown":
            print("refresh:", st, r["value"][0].get("serviceExceptionJson", ""))
            break
    return mid


def dax(query):
    mid = find("SemanticModel", MODEL_NAME)
    _, _, r = call("POST", f"{PBI}/groups/{WS}/datasets/{mid}/executeQueries",
                   {"queries": [{"query": query}], "serializerSettings": {"includeNulls": True}})
    for row in r["results"][0]["tables"][0]["rows"]:
        print(row)


# ------------------------------------------------------------------------------------------------------- report
def col(t, c):
    return {"Column": {"Expression": {"SourceRef": {"Source": t}}, "Property": c}, "Name": f"{t}.{c}"}


def mea(t, m):
    return {"Measure": {"Expression": {"SourceRef": {"Source": t}}, "Property": m}, "Name": f"{t}.{m}"}


def lit(v):
    return {"expr": {"Literal": {"Value": v}}}


def visual(kind, title, x, y, w, h, roles, objects=None):
    """roles: {role: [("col"|"mea", table, field), ...]}"""
    select, projections, sources = [], {}, []
    for role, fields in roles.items():
        for k, t, f in fields:
            sel = col(t, f) if k == "col" else mea(t, f)
            if sel not in select:
                select.append(sel)
            projections.setdefault(role, []).append({"queryRef": sel["Name"]})
            if t not in sources:
                sources.append(t)
    alias = {t: f"t{i}" for i, t in enumerate(sources)}
    for sel in select:
        inner = sel.get("Column") or sel.get("Measure")
        inner["Expression"]["SourceRef"] = {"Source": alias[inner["Expression"]["SourceRef"]["Source"]]}
    name = uuid.uuid4().hex[:20]
    config = {"name": name, "layouts": [{"id": 0, "position": {"x": x, "y": y, "z": 0, "width": w, "height": h}}],
              "singleVisual": {
                  "visualType": kind, "projections": projections,
                  "prototypeQuery": {"Version": 2, "From": [{"Name": a, "Entity": t, "Type": 0} for t, a in alias.items()],
                                     "Select": select},
                  "drillFilterOtherVisuals": True,
                  "objects": objects or {},
                  "vcObjects": {"title": [{"properties": {"show": lit("true"), "text": lit(f"'{title}'")}}]}}}
    return {"x": x, "y": y, "z": 0, "width": w, "height": h, "config": json.dumps(config), "filters": "[]"}


def textbox(text, x, y, w, h, size="20pt", bold=True):
    config = {"name": uuid.uuid4().hex[:20],
              "layouts": [{"id": 0, "position": {"x": x, "y": y, "z": 0, "width": w, "height": h}}],
              "singleVisual": {"visualType": "textbox", "drillFilterOtherVisuals": True, "objects": {"general": [{
                  "properties": {"paragraphs": [{"textRuns": [{"value": text, "textStyle": {
                      "fontSize": size, **({"fontWeight": "bold"} if bold else {})}}]}]}}]}}}
    return {"x": x, "y": y, "z": 0, "width": w, "height": h, "config": json.dumps(config), "filters": "[]"}


def page_filter(table, column, value):
    return {"name": uuid.uuid4().hex[:20],
            "expression": {"Column": {"Expression": {"SourceRef": {"Entity": table}}, "Property": column}},
            "filter": {"Version": 2, "From": [{"Name": "t", "Entity": table, "Type": 0}],
                       "Where": [{"Condition": {"In": {
                           "Expressions": [{"Column": {"Expression": {"SourceRef": {"Source": "t"}}, "Property": column}}],
                           "Values": [[{"Literal": {"Value": f"'{value}'"}}]]}}}]},
            "type": "Categorical", "howCreated": 1}


def page(name, visuals, filters=()):
    return {"name": uuid.uuid4().hex[:20], "displayName": name, "displayOption": 1, "width": 1280, "height": 720,
            "config": "{}", "filters": json.dumps(list(filters)), "visualContainers": visuals}


def cluster_page(segment, note):
    return page(f"{segment} trajectories", [
        textbox(f"{segment}: growth trajectories found by K-means (constant 21-year panel)", 20, 10, 1240, 45),
        textbox(note, 20, 52, 1240, 40, "11pt", False),
        visual("lineChart", "Median land value index by cluster (2006 = 1)", 20, 100, 640, 330,
               {"Category": [("col", "Year", "year")], "Y": [("mea", "Fact", "Panel Median Land Index")],
                "Series": [("col", "Property", "cluster")]}),
        visual("tableEx", "Cluster profile (log changes: mean over properties)", 680, 100, 580, 330,
               {"Values": [("col", "Property", "cluster"), ("mea", "Property", "Panel Properties"),
                           ("mea", "Property", "Median CAGR"), ("mea", "Property", "Log Change 2017-20"),
                           ("mea", "Property", "Log Growth per Year 2020-26"),
                           ]}),
        visual("hundredPercentStackedBarChart", "Zoning class (2020 snapshot) by cluster", 20, 445, 610, 260,
               {"Category": [("col", "Property", "cluster")], "Y": [("mea", "Property", "Panel Properties")],
                "Series": [("col", "Property", "zoning_class_legacy")]}),
        visual("clusteredBarChart", "Median CAGR by neighbourhood (panel properties)", 650, 445, 610, 260,
               {"Category": [("col", "Property", "neighbourhood_code")], "Y": [("mea", "Property", "Median CAGR")]}),
    ], [page_filter("Property", "legal_type", segment)])


def build_report():
    mid = find("SemanticModel", MODEL_NAME)
    overview = page("Overview", [
        textbox("Vancouver Property Tax Report 2006-2026: uneven growth of assessed land values", 20, 10, 1240, 45),
        visual("card", "Property-year records", 20, 65, 400, 110, {"Values": [("mea", "Fact", "Records")]}),
        visual("card", "Distinct properties", 440, 65, 400, 110, {"Values": [("mea", "Fact", "Properties")]}),
        visual("card", "Properties in the constant panel", 860, 65, 400, 110,
               {"Values": [("mea", "Property", "Panel Properties")]}),
        visual("lineChart", "Median land value by year and legal type", 20, 190, 620, 510,
               {"Category": [("col", "Year", "year")], "Y": [("mea", "Fact", "Median Land Value")],
                "Series": [("col", "Legal Type", "legal_type")]}),
        visual("clusteredBarChart", "LAND: median 2026 value index by neighbourhood (2006 = 1)", 660, 190, 600, 510,
               {"Category": [("col", "Neighbourhood", "neighbourhood_code")],
                "Y": [("mea", "Fact", "LAND Median Index 2026")]}),
    ])
    report = {
        "config": json.dumps({"version": "5.50", "themeCollection": {}, "activeSectionIndex": 0,
                              "settings": {"useStylableVisualContainerHeader": True}}),
        "layoutOptimization": 0,
        "sections": [
            overview,
            cluster_page("LAND", "Clusters are numbered by growing median CAGR. C2 and C3 are single-family land hit "
                                 "by the 2017-2020 correction; C1 (multi-family, CD) and C4 (commercial, industrial) "
                                 "kept rising until 2019."),
            cluster_page("STRATA", "Two trajectories that move together until 2019: C1 (mostly Comprehensive "
                                   "Development zones) stalls, C2 keeps growing until 2024."),
        ],
    }
    pbir = {"version": "1.0", "datasetReference": {"byPath": None, "byConnection": {
        "connectionString": None, "pbiServiceModelId": None, "pbiModelVirtualServerName": "sobe_wowvirtualserver",
        "pbiModelDatabaseName": mid, "name": "EntityDataSource", "connectionType": "pbiServiceXmlaStyleLive"}}}
    rid = upsert("Report", "reports", REPORT_NAME, {"definition.pbir": pbir, "report.json": report})
    print(f"https://app.powerbi.com/groups/{WS}/reports/{rid}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "model":
        build_model()
        dax("EVALUATE ROW(\"records\", [Records], \"properties\", [Properties], \"panel\", [Panel Properties], "
            "\"median_cagr\", [Median CAGR])")
    elif cmd == "report":
        build_report()
    elif cmd == "dax":
        dax(sys.argv[2])
    elif cmd != "project":
        raise SystemExit(__doc__)


def save_project(folder="powerbi"):
    """Download both definitions and store them as a Power BI project (.pbip) that Power BI Desktop can open."""
    name = REPORT_NAME
    for kind, collection, suffix in (("Report", "reports", "Report"), ("SemanticModel", "semanticModels", "SemanticModel")):
        item = find(kind, MODEL_NAME if kind == "SemanticModel" else REPORT_NAME)
        s, h, body = call("POST", f"{API}/workspaces/{WS}/{collection}/{item}/getDefinition")
        if s == 202:
            loc = h.get("Location") or h.get("location")
            wait(s, h)
            _, _, body = call("GET", loc + "/result")
        for part in body["definition"]["parts"]:
            path = os.path.join(folder, f"{name}.{suffix}", part["path"])
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "wb") as fh:
                fh.write(base64.b64decode(part["payload"]))
            print(path)
    with open(os.path.join(folder, f"{name}.pbip"), "w") as fh:
        json.dump({"version": "1.0", "artifacts": [{"report": {"path": f"{name}.Report"}}],
                   "settings": {"enableAutoRecovery": True}}, fh, indent=2)


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "project":
    save_project()
