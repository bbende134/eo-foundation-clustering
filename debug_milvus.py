
from pymilvus import Collection, connections

connections.connect(host='localhost', port='19530')
try:
    c = Collection("terra_S2L2A")
    print("Methods:", [m for m in dir(c) if 'agg' in m or 'query' in m])
except Exception as e:
    print(e)
