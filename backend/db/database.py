import psycopg2

conn = psycopg2.connect(
    host="localhost",
    database="mood_dashboard",
    user="postgres",
    password="Aarthi12"
)
cur = conn.cursor()

def insert_result(data_type, result):
    """
    Save chat or voice sentiment result to DB
    """
    cur.execute(
        "INSERT INTO mood_logs (type, result) VALUES (%s, %s)",
        (data_type, result)
    )
    conn.commit()
