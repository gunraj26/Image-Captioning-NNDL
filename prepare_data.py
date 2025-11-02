"""
Prepare the results.csv file in the expected format.
"""
import pandas as pd

# Read the original CSV with pipe delimiter
print("Reading original flickr30k results.csv...")
df = pd.read_csv('../flickr30k_images/results.csv', delimiter='|', header=0)

# Rename columns
df.columns = df.columns.str.strip()
print(f"Original columns: {df.columns.tolist()}")

# Extract image_id (remove .jpg extension)
df['image_id'] = df['image_name'].str.rstrip('.jpg').str.strip()

# Rename comment to sentence
df['sentence'] = df['comment'].str.strip()

# Select and reorder columns
df_output = df[['image_id', 'sentence']]

print(f"\nSample data:")
print(df_output.head(10))
print(f"\nTotal rows: {len(df_output)}")

# Save to data directory
import os
os.makedirs('data', exist_ok=True)
df_output.to_csv('data/results.csv', index=False)
print(f"\n✓ Saved to data/results.csv")
print(f"Columns: {df_output.columns.tolist()}")

