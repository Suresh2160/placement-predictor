# --- Cell 1 ---
import pandas as pd
import matplotlib.pyplot as plt
# import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn import svm
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# --- Cell 2 ---
dataset = pd.read_csv('./Placement_Data_Full_Class.csv')

# --- Cell 3 ---
dataset.head()

# --- Cell 4 ---
# as salary and sl_no columns are not required for placement status prediction so we drop it
dataset.drop(['salary','sl_no'], axis=1, inplace=True)

# --- Cell 5 ---
# missing values checking
dataset.isnull().sum()

# --- Cell 6 ---
# checking column values data type
dataset.info()

# --- Markdown ---
# # Label Encoding Data


# --- Cell 8 ---
# label encoding needs to be done to ensure all values in the dataset is numeric
# hsc_s, degree_t columns needs to be splitted into columns (get_dummies needs to be applied)
features_to_split = ['hsc_s','degree_t']
for feature in features_to_split:
    dummy = pd.get_dummies(dataset[feature])
    dataset = pd.concat([dataset, dummy], axis=1)
    dataset.drop(feature, axis=1, inplace=True)


# --- Cell 9 ---
dataset

# --- Cell 10 ---
dataset.rename(columns={"Others": "Other_Degree"},inplace=True)

# --- Cell 11 ---
dataset

# --- Cell 12 ---
encoder = LabelEncoder() # to encode string to the values like 0,1,2 etc.

# --- Cell 13 ---
columns_to_encode = ['gender','ssc_b', 'hsc_b','workex','specialisation','status']
for column in columns_to_encode:
    dataset[column] = encoder.fit_transform(dataset[column])


# --- Cell 14 ---
dataset

# --- Cell 15 ---
dataset.describe()

# --- Markdown ---
# # Checking for Outliers


# --- Cell 17 ---
fig, axs = plt.subplots(ncols=6,nrows=3,figsize=(20,10))
index = 0
axs = axs.flatten()
for k,v in dataset.items():
    # sns.boxplot(y=v, ax=axs[index])
    index+=1

fig.delaxes(axs[index])
plt.tight_layout(pad=0.3, w_pad=0.5,h_pad = 4.5) # for styling by giving padding

# --- Cell 18 ---
# deleting some outliers in 2 columns degree_p and hsc_p
dataset = dataset[~(dataset['degree_p']>=90)]
dataset = dataset[~(dataset['hsc_p']>=95)]

# --- Markdown ---
# # Checking for Correlation


# --- Cell 20 ---
dataset.corr()

# --- Cell 21 ---
# heatmap for checking correlation or linearity

plt.figure(figsize=(20,10))
# sns.heatmap(dataset.corr().abs(), annot=True)

# --- Markdown ---
# Correlation between the features are atmost 0.9 so they are not multi-correlated


# --- Cell 23 ---
dataset.shape

# --- Cell 24 ---
# checking distributions of all features
fig, axs = plt.subplots(ncols=6,nrows=3,figsize=(20,10))
index = 0
axs = axs.flatten()
for k,v in dataset.items():
    # sns.distplot(v, ax=axs[index])
    index+=1

fig.delaxes(axs[index]) # deleting the 18th figure
plt.tight_layout(pad=0.3, w_pad=0.2,h_pad = 4.5)

# --- Cell 25 ---
x = dataset.loc[:,dataset.columns!='status'] # all features are used
y = dataset.loc[:, 'status'] # label is status of placement

# --- Cell 26 ---
x

# --- Cell 27 ---
y

# --- Cell 28 ---
sc= StandardScaler()
x_scaled = sc.fit_transform(x) # for standardising the features
x_scaled = pd.DataFrame(x_scaled)

# --- Cell 29 ---
x_train,x_test, y_train, y_test = train_test_split(x_scaled,y,test_size=0.18, random_state=0)

# --- Markdown ---
# # Using Logistic Regression


# --- Cell 31 ---
lr = LogisticRegression()

# --- Cell 32 ---
lr.fit(x_train, y_train)

# --- Cell 33 ---
y_pred = lr.predict(x_test)

# --- Cell 34 ---
y_pred

# --- Cell 35 ---
y_test

# --- Cell 36 ---
accuracy_score(y_test, y_pred)

# --- Cell 37 ---
lr.score(x_train,y_train)

# --- Cell 38 ---
confusion_matrix(y_test, y_pred)

# --- Cell 39 ---
print("\n=== Logistic Regression ===")
print(classification_report(y_test,y_pred))

# --- Markdown ---
# # Using Naive Bayes Classifier - Gaussian Naive Bayes


# --- Cell 41 ---
nbclassifier = GaussianNB()

# --- Cell 42 ---
nbclassifier.fit(x_train, y_train)

# --- Cell 43 ---
y_pred_nb = nbclassifier.predict(x_test)

# --- Cell 44 ---
accuracy_score(y_test, y_pred_nb)

# --- Cell 45 ---
nbclassifier.score(x_train, y_train)

# --- Cell 46 ---
confusion_matrix(y_test, y_pred_nb)

# --- Cell 47 ---
print("\n=== Gaussian Naive Bayes ===")
print(classification_report(y_test,y_pred_nb))

# --- Markdown ---
# # Using SVM Linear Kernel


# --- Cell 49 ---
clf = svm.SVC(kernel="linear")

# --- Cell 50 ---
clf.fit(x_train, y_train)

# --- Cell 51 ---
y_pred_svm = clf.predict(x_test)

# --- Cell 52 ---
accuracy_score(y_test, y_pred_svm)

# --- Cell 53 ---
clf.score(x_train, y_train)

# --- Cell 54 ---
confusion_matrix(y_test, y_pred_svm)

# --- Cell 55 ---
print("\n=== Support Vector Machine (SVM) ===")
print(classification_report(y_test, y_pred_svm))

# --- Markdown ---
#  We conclude that Logistic Regression works better with better accuracy but difference in scores is highest among three.
#  
#  Gaussian Naive Bayes was less accurate but the difference in known and unknown data was lesser.
#  
# # So, Naive Bayes was better for not overfitting the data
# 
# # Logistic Regression was better for accuracy
# 
# # But, SVM gave better accuracy with least difference in score.
# 
# # So, Our final model would use SVM for Student Placement Prediction.


# --- Cell 57 ---


