import json
import pandas as pd

# Read the JSON file
with open('task_management/robot_tasks.json', 'r') as file:
    data = json.load(file)

# Extract the tasks list
tasks = data['tasks']

# Create a DataFrame
df = pd.DataFrame(tasks)

# Save to Excel file
df.to_excel('task_management/robot_tasks.xlsx', index=False)

print("Data has been saved to robot_tasks.xlsx")