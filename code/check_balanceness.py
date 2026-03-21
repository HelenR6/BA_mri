import pandas as pd
import scipy.stats as stats

df = pd.read_csv("/home/yren/data/BA_fmri/BHB/BHB_train/labels_quasiraw_balanced_all.csv")
ages = df["age"]

print("Mean:", ages.mean())
print("Std:", ages.std())
print("Skewness:", stats.skew(ages))