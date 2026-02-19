import pandas as pd
from sklearn.preprocessing import MinMaxScaler

file_path = "titanic.csv"  # Update this path if the file is in a different location
df = pd.read_csv(file_path)

df['Age'] = df['Age'].fillna(df['Age'].median())

df.drop(columns=['Cabin'], inplace=True)

df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])

scaler = MinMaxScaler()
df[['Age', 'Fare']] = scaler.fit_transform(df[['Age', 'Fare']])

df = pd.get_dummies(df, columns=['Sex', 'Embarked'], drop_first=True)


output_path = "cleaned_titanic.csv"  # This will save in the same folder as the script
df.to_csv(output_path, index=False)

print("Data preprocessing complete!")
print(f"Cleaned dataset saved as '{output_path}'")