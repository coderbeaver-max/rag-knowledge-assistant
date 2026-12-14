from app.services.local_qdrant_service import (
    create_local_collection,
    check_local_collection
)


result = create_local_collection()

print("Creation result:", result)

collection = check_local_collection()

print("Collection status:", collection.status)
print("Vector dimensions:", collection.config.params.vectors.size)
print("Distance metric:", collection.config.params.vectors.distance)