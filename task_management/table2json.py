import json
import pandas as pd

# Read the Excel file
df = pd.read_excel('task_management/robot_tasks.xlsx')

# Convert DataFrame to list of dictionaries
tasks = df.to_dict(orient='records')

# Create the data dictionary
data = {'tasks': tasks}

# Save to JSON file with human-readable encoding and indentation
with open('task_management/robot_tasks.json', 'w', encoding='utf-8') as file:
    json.dump(data, file, ensure_ascii=False, indent=4)

print("Data has been saved to robot_tasks.json")