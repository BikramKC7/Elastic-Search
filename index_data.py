# index_data.py
from search_core import connect_es, create_index, load_json_files, build_actions_from_df, bulk_index, INDEX_NAME

def main():
    es = connect_es()
    create_index(es, force_recreate=True)
    df = load_json_files("*.json")
    if df.empty:
        print("No JSON files found. Put your data files in this folder.")
        return
    actions = build_actions_from_df(df)
    n = bulk_index(es, actions)
    print(f"Indexed {n} docs into '{INDEX_NAME}'.")

if __name__ == "__main__":
    main()
