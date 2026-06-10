import sqlite3
conn = sqlite3.connect("mnpi_guard.db")
cursor = conn.execute("SELECT sql FROM sqlite_master WHERE type='table'")
with open("schema_dump.txt", "w") as f:
    for r in cursor.fetchall():
        if r[0]:
            f.write(r[0] + "\n---\n")
conn.close()
print("Done")
