from pymilvus import connections, Collection

connections.connect("default", host="localhost", port="19530")
collection = Collection("high_res_hun")

iterator = collection.query_iterator(batch_size=2000, expr="id >= 0", output_fields=["vector"])
print(f"Type: {type(iterator)}")
print(f"Dir: {dir(iterator)}")
