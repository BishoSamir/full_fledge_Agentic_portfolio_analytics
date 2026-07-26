import os
import re
import pandas as pd

# Define the directory containing the CSV files


# Regex pattern to extract the date from the filename
# Matches filenames ending with _day_month_year.csv
# Example: portfolio_2_1_2026.csv -> day=2, month=1, year=2026
pattern = re.compile(r'_(\d{1,2})_(\d{1,2})_(\d{4})\.csv$')

def process_csv_files(directory):
    print(f"Scanning directory: {os.path.abspath(directory)}")
    files = [f for f in os.listdir(directory) if f.endswith('.csv')]
    
    if not files:
        print("No CSV files found.")
        return

    for filename in files:
        match = pattern.search(filename)
        if match:
            day, month, year = match.groups()
            date_str = f"{year}-{month}-{day}" # Using YYYY-MM-DD format
            
            file_path = os.path.join(directory, filename)
            
            try:
                # Read the CSV file
                df = pd.read_csv(file_path)
                
                # Add the 'date' column
                df['date'] = date_str
                
                # Save the modified CSV back to the file (overwriting)
                df.to_csv(file_path, index=False)
                
                print(f"Processed {filename}: Added date {date_str}")
            except Exception as e:
                print(f"Error processing {filename}: {e}")
        else:
            print(f"Skipping {filename}: Does not match date pattern")

if __name__ == "__main__":
    directories = ['MASR41' , 'MASR54' , 'MASR73' , 'MISR50']
    for directory in directories:
        process_csv_files(directory)
