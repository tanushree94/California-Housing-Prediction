#%%
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from scipy.stats import ttest_ind

#%%
class DataLoader:
    def __init__(self):
        self.data = None

    def load_data(self) -> pd.DataFrame:
        dataset = fetch_california_housing(as_frame=True) 
        self.data = dataset.frame
        return self.data

#%%
def main():
    loader = DataLoader()
    df = loader.load_data()

    print(df.head())
    print(df.isnull().sum())
    print(df.info())
    print(df.describe())

    # Histogram
    plt.figure(figsize=(6, 4))
    sns.histplot(df["MedHouseVal"], bins=30, kde=True)  # bin splits the data in 30 buckets(ranges). kde is Kernel Density Estimate (draws a smooth curve)
    plt.title("Distribution of House Prices")
    plt.tight_layout()
    plt.show()

    # Scatterplot
    plt.figure(figsize=(6, 4))
    sns.scatterplot(data=df, x="MedInc", y="MedHouseVal")
    plt.title("Income vs House Value")
    plt.tight_layout()
    plt.show()

    # Correlation and heatmap
    corr = df.corr(numeric_only=True)
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr, annot=False, cmap="coolwarm")  # annot shows actual numeric correlation values in each cell
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.show()

    # Hypothesis testing
    median_income = df["MedInc"].median()
    group_high = df[df["MedInc"] > median_income]["MedHouseVal"]   
    group_low  = df[df["MedInc"] <= median_income]["MedHouseVal"]  

    t_stat, p_val = ttest_ind(group_high, group_low, equal_var=False)
    print("T-test results:", t_stat, ",", p_val)

if __name__ == "__main__":
    main()
# %%
