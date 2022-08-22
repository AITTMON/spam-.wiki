import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import urllib.request
import seaborn as sns
urllib.request.urlretrieve("https://raw.githubusercontent.com/ukairia777/tensorflow-nlp-tutorial/main/10.%20RNN%20Text%20Classification/dataset/spam.csv", filename="spam.csv")
data = pd.read_csv('spam.csv', encoding='latin1')
data
plt.figure(figsize=(18, 10))
plt.subplot(1, 2, 1)
data.v1.value_counts().plot(kind="pie",
                                           fontsize=15,
                                           labels=["Ham", "Spam"],
                                           xlabel="Spam vs Ham ",
                                           autopct='%1.1f%%');

plt.subplot(1, 2, 2)
sns.countplot(x="v1",data=data, palette="pastel")
plt.show()
