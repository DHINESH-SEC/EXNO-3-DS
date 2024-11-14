## EXNO-3-DS

# AIM:
To read the given data and perform Feature Encoding and Transformation process and save the data to a file.

# ALGORITHM:
STEP 1:Read the given Data.
STEP 2:Clean the Data Set using Data Cleaning Process.
STEP 3:Apply Feature Encoding for the feature in the data set.
STEP 4:Apply Feature Transformation for the feature in the data set.
STEP 5:Save the data to the file.
-
# FEATURE ENCODING:
1. Ordinal Encoding
An ordinal encoding involves mapping each unique label to an integer value. This type of encoding is really only appropriate if there is a known relationship between the categories. This relationship does exist for some of the variables in our dataset, and ideally, this should be harnessed when preparing the data.
2. Label Encoding
Label encoding is a simple and straight forward approach. This converts each value in a categorical column into a numerical value. Each value in a categorical column is called Label.
3. Binary Encoding
Binary encoding converts a category into binary digits. Each binary digit creates one feature column. If there are n unique categories, then binary encoding results in the only log(base 2)ⁿ features.
4. One Hot Encoding
We use this categorical data encoding technique when the features are nominal(do not have any order). In one hot encoding, for each level of a categorical feature, we create a new variable. Each category is mapped with a binary variable containing either 0 or 1. Here, 0 represents the absence, and 1 represents the presence of that category.

# Methods Used for Data Transformation:
  # 1. FUNCTION TRANSFORMATION
• Log Transformation
• Reciprocal Transformation
• Square Root Transformation
• Square Transformation
  # 2. POWER TRANSFORMATION
• Boxcox method
• Yeojohnson method

# CODING AND OUTPUT:
  ![image](https://github.com/user-attachments/assets/b28b0191-5509-4365-8c27-42b40cdbe145)
![image](https://github.com/user-attachments/assets/de2babfa-d254-4a60-8a33-8fc680043112)
![image](https://github.com/user-attachments/assets/f07e289e-c71f-4ff9-9b33-4b75cb46d37b)
# LabelEncoder
le=LabelEncoder()
dfc=df.copy()
dfc['ord_2']=le.fit_transform(df[["ord_2"]])
dfc
![image](https://github.com/user-attachments/assets/7d46cd22-d01c-490e-8d63-60d05eec9217)
#one hot encoder

from sklearn.preprocessing import OneHotEncoder
ohe=OneHotEncoder(sparse=False)
df2=df.copy()
enc=pd.DataFrame(ohe.fit_transform(df2[['nom_0']]))
df2=pd.concat([df2,enc],axis=1)
df2
![image](https://github.com/user-attachments/assets/5d111571-986f-4b0e-9d5c-48c065a33b04)
pd.get_dummies(df2,columns=["nom_0"])
![image](https://github.com/user-attachments/assets/d137693b-e6f6-4aca-b0cf-15dcdfc6bc70)
# BINARY ENCODER
from category_encoders import BinaryEncoder
df=pd.read_csv('/content/data.csv')
df
![image](https://github.com/user-attachments/assets/fbb28303-6daa-4ffc-80bd-a2e04eab33b9)
be=BinaryEncoder()
nd=be.fit_transform(df['Ord_2'])


dfb=pd.concat([df,nd],axis=1)
dfb


![image](https://github.com/user-attachments/assets/2b9c3566-ebd1-4431-acc0-259487ec3dd9)

# Target Encoder
from category_encoders import TargetEncoder
te=TargetEncoder()
cc=df.copy()
new=te.fit_transform(X=cc["City"],y=cc["Target"])
cc=pd.concat([cc,new],axis=1)
cc

![image](https://github.com/user-attachments/assets/0f0b47ff-8e16-4b05-b784-6bab18a96d4d)
# Data Transformation
import pandas as pd
import numpy as np
from scipy import stats


df=pd.read_csv('/content/Data_to_Transform.csv')
df


![image](https://github.com/user-attachments/assets/e107e229-f24d-4af2-8a34-9e792d9b3e2a)


![image](https://github.com/user-attachments/assets/44134c67-34a7-46b5-8d71-e65a39ab6a46)

![image](https://github.com/user-attachments/assets/143fdd66-593c-458b-a633-7ab9604e0e27)


np.reciprocal(df["Moderate Positive Skew"])


![image](https://github.com/user-attachments/assets/444ddbe2-668d-461d-be96-add2794a8b97)

![image](https://github.com/user-attachments/assets/83be038c-a16c-45e4-b3d8-5b46c64fd508)


![image](https://github.com/user-attachments/assets/f34210d5-1ff3-42f1-9247-ab363ab4b830)
df["Highly Positive Skew_boxcox"],parameters=stats.boxcox(df["Highly Positive Skew"])
df

![image](https://github.com/user-attachments/assets/74018a89-9f6d-4d45-87a0-d4f6be0a482e)
df["Moderate Negative Skew_yeojohnson"],parameters=stats.yeojohnson(df["Moderate Negative
Skew"])
df


![image](https://github.com/user-attachments/assets/296eab21-f829-4a5a-92f7-691048aa8d72)

![image](https://github.com/user-attachments/assets/8def7d65-d084-45e2-bacc-2739d4b278ab)


![image](https://github.com/user-attachments/assets/51648dbb-1c9a-48b6-ae88-80ad22614496)
import seaborn as sns
import statsmodels.api as sm
import matplotlib.pyplot as plt
sm.qqplot(df["Moderate Negative Skew"],line='45')
plt.show()


![image](https://github.com/user-attachments/assets/88a2b12e-e3fd-4729-8399-beda05ed3fd2)

sm.qqplot(np.reciprocal(df["Moderate Negative Skew"]),line='45')
plt.show()



# RESULT:
       # INCLUDE YOUR RESULT HERE

       
