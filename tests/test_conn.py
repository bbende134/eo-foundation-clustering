from pymilvus import connections, utility, Collection, DataType

def test_connect():
    connections.connect("default", host="localhost", port="19530")
    print("Connection established.")
    
    # list collections to verify connection
    collections = utility.list_collections()
    print("Collections in the database:", collections)
    
    for coll_name in collections:
        print(f"\n--- Inspecting Collection: {coll_name} ---")
        try:
            collection = Collection(coll_name)
            print(f"Schema: {collection.schema}")
            
            print("Fields inspection:")
            for field in collection.schema.fields:
                print(f"  Field: {field.name}")
                print(f"    .type: {getattr(field, 'type', 'N/A')}")
                print(f"    .dtype: {getattr(field, 'dtype', 'N/A')}")
                try:
                    print(f"    .to_dict(): {field.to_dict()}")
                except AttributeError:
                    print("    .to_dict(): N/A")
                
                # Check match logic
                f_type = getattr(field, 'dtype', getattr(field, 'type', None))
                if f_type == DataType.FLOAT_VECTOR or f_type == 101:
                    print("    -> IS FLOAT_VECTOR MATCH!")

        except Exception as e:
            print(f"Error inspecting collection {coll_name}: {e}")

    # clean up and close connection
    connections.disconnect("default")

if __name__ == "__main__":
    test_connect()

