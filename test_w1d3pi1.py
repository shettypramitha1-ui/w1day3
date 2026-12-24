# Tests for W1D3
import pandas as pd

def test_cleaned_file_exists():
    df = pd.read_csv("customers_cleaned.csv")
    assert df.isnull().sum().sum() == 0
    assert set(df["Churn"].unique()).issubset({0, 1})
    print("All tests passed!")

if __name__ == "__main__":
    test_cleaned_file_exists()