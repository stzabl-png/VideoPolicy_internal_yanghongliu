import json

def print_structure(data, prefix=''):
    """
    Recursively prints the structure of the data in a tree-like format.
    """
    if isinstance(data, dict):
        for key, value in data.items():
            print(f"{prefix}{key}:")
            print_structure(value, prefix + '  ')
    elif isinstance(data, list):
        print(f"{prefix}List of {len(data)} items:")
        if data:  # Print structure of the first item if list is not empty
            print_structure(data[0], prefix + '  ')
    else:
        print(f"{prefix}{type(data).__name__}")

# Path to the JSON file
file_path = '/data/Project/videopolicy/binocular_data/data/grasping/metadata.json'

# Load the JSON data
with open(file_path, 'r') as f:
    metadata = json.load(f)

# Print the structure
print("Data Structure Tree:")
print_structure(metadata)