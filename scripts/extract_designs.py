import json
import os

CENSUS_DIR = "out/census"

def load_json(filename):
    path = os.path.join(CENSUS_DIR, filename)
    if not os.path.exists(path):
        return None
    with open(path, "r") as f:
        return json.load(f)

def main():
    design_select = load_json("design_select.json")
    design_metrics = load_json("design_metrics.json")
    
    if not design_select or not design_metrics:
        print("Required logs not found.")
        return

    # Create a lookup for metrics
    metrics = {d["id"]: d for d in design_metrics}

    print("--- 1. Sparsest Valid Designs for Real Fields ---")
    real_fields = ["ucl-24-25", "ucl-25-26", "ucl-26-27", "uel-24-25", "uel-25-26", "uel-26-27"]
    
    field_to_feasible = {f: [] for f in real_fields}
    
    for entry in design_select:
        field_list = entry.get("field", ["", ""])
        field_type = field_list[0]
        field_name = field_list[1] if len(field_list) > 1 else ""
        
        if field_type == "real" and field_name in real_fields and entry.get("status") == "FEASIBLE":
            design_id = entry["id"]
            if design_id in metrics:
                field_to_feasible[field_name].append(metrics[design_id])

    for field in real_fields:
        designs = field_to_feasible[field]
        if not designs:
            print(f"{field}: No feasible designs found in logs.")
            continue
            
        designs.sort(key=lambda d: (d.get("triangles", 999), d.get("max5", 999), d.get("max6", 999)))
        best = designs[0]
        
        circulant = best.get('circulant', 'Non-circulant')
        print(f"{field}: Best ID {best['id']}")
        print(f"  Shape: {circulant}")
        print(f"  Metrics: D5={best.get('max5')}, D6={best.get('max6')}, Triangles={best.get('triangles')}")

    print("\n--- 2. Fields accepting EXACTLY ONE design ---")
    field_counts = {}
    field_to_single_design = {}
    
    for entry in design_select:
        if entry.get("status") == "FEASIBLE":
            field_list = entry.get("field", [])
            # Convert inner lists to tuples so it's hashable if nested
            def make_hashable(item):
                if isinstance(item, list):
                    return tuple(make_hashable(x) for x in item)
                return item
            
            field_key = tuple(make_hashable(x) for x in field_list)
            
            field_counts[field_key] = field_counts.get(field_key, 0) + 1
            field_to_single_design[field_key] = entry["id"]
            
    exactly_one = [k for k, v in field_counts.items() if v == 1]
    
    print(f"Found {len(exactly_one)} fields that accept exactly one design.")
    for i, field_key in enumerate(exactly_one[:5]):
        design_id = field_to_single_design[field_key]
        m = metrics.get(design_id, {})
        circulant = m.get('circulant', 'Non-circulant')
        print(f"Field {field_key}: Single Design ID {design_id}")
        print(f"  Shape: {circulant}")
        print(f"  Metrics: D5={m.get('max5')}, D6={m.get('max6')}, Triangles={m.get('triangles')}")

if __name__ == "__main__":
    main()
