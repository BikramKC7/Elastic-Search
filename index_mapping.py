# index_mapping.py
mappings = {
    "mappings": {
        "properties": {
            "id": {"type": "keyword"},
            "user_id": {"type": "keyword"},
            "type": {"type": "keyword"},

            "template_name": {"type": "text", "analyzer": "standard"},
            "payee_name": {"type": "text", "analyzer": "standard"},
            "amount": {"type": "float"},
            "category": {"type": "keyword"},

            "product_name": {"type": "text", "analyzer": "standard"},
            "price": {"type": "float"},
            "available": {"type": "boolean"},
            "vendor": {"type": "keyword"},

            "title": {"type": "text", "analyzer": "standard"},
            "content": {"type": "text", "analyzer": "standard"},
            "language": {"type": "keyword"},

            "currency": {"type": "keyword"},
            "date": {"type": "date"},
            "merchant_name": {"type": "text", "analyzer": "standard"},
            "status": {"type": "keyword"},

            "description": {"type": "text", "analyzer": "standard"},
            
            # New combined dense vector
            "combined_vector": {
                "type": "dense_vector",
                "dims": 384,
                "similarity": "cosine"
            },

            "created_at": {"type": "date"},
            "updated_at": {"type": "date"},

            "properties": {
                "properties": {
                    "service_name": {"type": "keyword"},
                    "ip": {"type": "ip"}
                }
            }
        }
    }
}
