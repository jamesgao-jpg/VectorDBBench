"""Milvus schema for the 1B-clean wide-table corpus."""
from pymilvus import DataType, MilvusClient

INDEXES = {
    "emb_768": ("emb_768_idx", "COSINE"),
    "emb_128": ("emb_128_idx", "COSINE"),
    "struct_tokens[token_emb]": ("token_emb_idx", "MAX_SIM_COSINE"),
}
STRING_LENGTHS = {
    "title": 65_535, "content": 4_096, "vc_uuid": 64, "vc_tag": 256,
    "vc_country": 64, "vc_email_domain": 128, "vc_desc": 1_024,
    "bluesky_json": 65_535,
}
SCALARS = {
    "i8_status": DataType.INT8, "i16_category": DataType.INT16,
    "i32_region": DataType.INT32, "i64_timestamp": DataType.INT64,
    "f32_score": DataType.FLOAT, "f64_price": DataType.DOUBLE,
    "bool_active": DataType.BOOL,
}


def collection_schema():
    schema = MilvusClient.create_schema(auto_id=False, enable_dynamic_field=True)
    schema.add_field("calibration_id", DataType.INT64, is_primary=True)
    for field, dimension in (("emb_768", 768), ("emb_128", 128)):
        schema.add_field(field, DataType.FLOAT_VECTOR, dim=dimension)
    for field, dtype in SCALARS.items():
        schema.add_field(field, dtype)
    for field, limit in STRING_LENGTHS.items():
        schema.add_field(field, DataType.VARCHAR, max_length=limit, nullable=field == "vc_tag")
    schema.add_field("arr_int_ids", DataType.ARRAY, element_type=DataType.INT32, max_capacity=100)
    schema.add_field("arr_str_labels", DataType.ARRAY, element_type=DataType.VARCHAR,
                     max_capacity=32, max_length=256)
    tokens = MilvusClient.create_struct_field_schema()
    tokens.add_field("token_emb", DataType.FLOAT_VECTOR, dim=32)
    tokens.add_field("token_tag", DataType.VARCHAR, max_length=64)
    tokens.add_field("token_score", DataType.FLOAT)
    schema.add_field("struct_tokens", DataType.ARRAY, element_type=DataType.STRUCT,
                     struct_schema=tokens, max_capacity=32)
    return schema
