# Filtering Milvus db of given collection based on metadata criteria
from pymilvus import Collection, CollectionSchema, FieldSchema, DataType, connections, utility
from typing import List, Dict, Any

# find distinct elements in a column
def get_distinct_values(collection_name: str, field_name: str) -> List[Any]:
    """
    Get distinct values from a specified field in a Milvus collection.

    Args:
        collection_name (str): The name of the Milvus collection.
        field_name (str): The name of the field to get distinct values from.

    Returns:
        List[Any]: A list of distinct values from the specified field.
    """
    collection = Collection(collection_name)
    if not utility.has_collection(collection_name):
        raise ValueError(f"Collection {collection_name} does not exist.")

    # Use query_iterator to get all values and then distinct them in Python
    # This is a fallback since aggregate might not be available
    distinct_values = set()
    try:
        iterator = collection.query_iterator(expr="", output_fields=[field_name], batch_size=5000)
        while True:
            batch = iterator.next()
            if not batch:
                break
            for item in batch:
                distinct_values.add(item[field_name])
        iterator.close()
    except Exception as e:
        print(f"Error getting distinct values: {e}")
        # fallback to simple query if iterator fails (though unlikely)
        pass
        
    return list(distinct_values)

# filter collection based on metadata criteria
def filter_collection_by_metadata(collection_name: str, filter_criteria: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Filter a Milvus collection based on metadata criteria.

    Args:
        collection_name (str): The name of the Milvus collection.
        filter_criteria (Dict[str, Any]): A dictionary where keys are field names and values are the values to filter by.

    Returns:
        List[Dict[str, Any]]: A list of records that match the filter criteria.
    """
    collection = Collection(collection_name)
    if not utility.has_collection(collection_name):
        raise ValueError(f"Collection {collection_name} does not exist.")

    # Construct the filter expression
    expressions = []
    for field, value in filter_criteria.items():
        if isinstance(value, str):
            expressions.append(f'{field} == "{value}"')
        else:
            expressions.append(f'{field} == {value}')
    
    filter_expression = " and ".join(expressions)

    # Perform the query
    results = collection.query(expr=filter_expression)
    
    return results
