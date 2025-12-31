import os
import re

def natural_key(s):
    """
    Key function for natural sorting: treats numeric parts as integers.
    """
    return [int(c) if c.isdigit() else c.lower() for c in re.split(r'(\d+)', s)]

def print_directory_tree(path, indent='', last=True, max_items=3):
    """
    Recursively prints the directory tree structure starting from the given path.
    If any file or folder name in the directory contains numbers, limits the displayed items to at most 'max_items'.
    
    Args:
    - path: The root directory path to start from.
    - indent: The current indentation level (for internal use).
    - last: Indicates if the current item is the last in its directory (for internal use).
    - max_items: Maximum number of items to display if any names have numbers (default: 10).
    """
    # Get the list of files and directories, sorted with natural sort
    items = sorted(os.listdir(path), key=natural_key)
    original_len = len(items)
    
    # Check if any file or folder name contains numbers
    has_numbers = any(bool(re.search(r'\d', item)) for item in items)
    
    # If any names have numbers, limit to max_items
    if has_numbers:
        items = items[:max_items]
        if original_len > max_items:
            print(indent + '│   ' + f'(Showing first {max_items} of {original_len} items)')
    
    for i, item in enumerate(items):
        full_path = os.path.join(path, item)
        is_last = (i == len(items) - 1)
        
        # Print the appropriate connector
        if last:
            connector = '└── ' if is_last else '├── '
        else:
            connector = '│   ' + ('└── ' if is_last else '├── ')
        
        print(indent + connector + item)
        
        if os.path.isdir(full_path):
            # Recurse into subdirectory with updated indent
            new_indent = indent + ('    ' if is_last else '│   ')
            print_directory_tree(full_path, new_indent, is_last, max_items)

# Example usage: Replace '.' with your desired folder path
print_directory_tree('/data/Project/videopolicy/binocular_data/data/grasping/0')


# ├── data
# │   │   └── grasping
# │       │   (Showing first 3 of 11 items)
# │       ├── 0
# │       │   │   ├── ego_left
# │       │   │   │   └── rgb
# │       │   │       │   (Showing first 3 of 204 items)
# │       │   │       ├── 0.jpg
# │       │   │       ├── 1.jpg
# │       │   │       └── 2.jpg
# │       │   │   ├── ego_right
# │       │   │   │   └── rgb
# │       │   │       │   (Showing first 3 of 204 items)
# │       │   │       ├── 0.jpg
# │       │   │       ├── 1.jpg
# │       │   │       └── 2.jpg
# │       │   │   ├── language_instruction.json
# │       │   │   └── timestamps.npy
# │       ├── 1
# │       │   │   ├── ego_left
# │       │   │   │   └── rgb
# │       │   │       │   (Showing first 3 of 221 items)
# │       │   │       ├── 0.jpg
# │       │   │       ├── 1.jpg
# │       │   │       └── 2.jpg
# │       │   │   ├── ego_right
# │       │   │   │   └── rgb
# │       │   │       │   (Showing first 3 of 221 items)
# │       │   │       ├── 0.jpg
# │       │   │       ├── 1.jpg
# │       │   │       └── 2.jpg
# │       │   │   ├── language_instruction.json
# │       │   │   └── timestamps.npy
# │       └── 2
# │           ├── ego_left
# │           │   │   └── rgb
# │           │       │   (Showing first 3 of 176 items)
# │           │       ├── 0.jpg
# │           │       ├── 1.jpg
# │           │       └── 2.jpg
# │           ├── ego_right
# │           │   │   └── rgb
# │           │       │   (Showing first 3 of 176 items)
# │           │       ├── 0.jpg
# │           │       ├── 1.jpg
# │           │       └── 2.jpg
# │           ├── language_instruction.json
# │           └── timestamps.npy