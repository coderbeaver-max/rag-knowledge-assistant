from app.services.qdrant_service import (
    create_collection,
    check_qdrant_connection
)


result = create_collection()

print("Creation result:", result)

collections = check_qdrant_connection()

print("Available collections:", collections)