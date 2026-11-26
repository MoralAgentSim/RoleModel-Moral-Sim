# Database API

The database API provides connection, schema, and checkpoint operations in
`connection.py`, `schema.py`, and `checkpoint.py`.

Set `DATABASE_URL` in your local `.env` before using database-backed commands.
For example, use `postgresql://USER:PASSWORD@HOST/DBNAME`; never put a real
connection string in documentation or scripts.
