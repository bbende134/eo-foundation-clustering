
from pymilvus import connections, Collection, utility

def inspect_collection(name):
    print(f"--- Inspecting {name} ---")
    if not utility.has_collection(name):
        print(f"Collection {name} does not exist.")
        return

    col = Collection(name)
    print(f"Schema: {col.schema}")
    print(f"Count: {col.num_entities}")
    
    # Try to get one entity to see field names and example data
    res = col.query(expr="", limit=1, output_fields=["*"])
    if res:
        print(f"Sample data keys: {res[0].keys()}")
        # Check for date field
        for key, val in res[0].items():
            if 'date' in key.lower() or 'time' in key.lower():
                print(f"Potential date field: {key} = {val}")

try:
    connections.connect(alias="default", host="localhost", port=19530)
    inspect_collection("terra_S2L2A")
    inspect_collection("terra_S1RTC")
    inspect_collection("high_res_hun")
except Exception as e:
    print(e)
