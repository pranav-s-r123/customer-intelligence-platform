import os

import pandas as pd
from sqlalchemy import create_engine

engine = create_engine(os.environ["DATABASE_URL"])
for table in ["customer_features", "customer_segments", "customer_rfm"]:
    pd.read_csv(f"docker/seed/{table}.csv").to_sql(table, engine, if_exists="replace", index=False)
    print("loaded", table)
