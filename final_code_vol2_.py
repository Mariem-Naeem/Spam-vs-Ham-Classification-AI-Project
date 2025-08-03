import numpy as np
from tkinter import messagebox
from sklearn.feature_selection import SelectKBest, chi2
import re
import joblib
from matplotlib import pyplot as plt
from collections import Counter
from wordcloud import WordCloud
from sklearn.linear_model import LogisticRegression
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import tkinter as tk




df = pd.read_csv('spam_ham_dataset.csv')

df.head() #btrg3 first 5 rows mn data df.head(n) n = num of rows

df.shape #kam row , kam col size of data # tuple

df.info() #btrg3 kol features w data types



df.isnull().sum() #btrg3 sum of null values in all features (cols)

df.duplicated().sum() #btrg3 sum of duplicates in all features (cols)

label_mapping = {'spam': 1, 'ham': 0}
df['label'] = df['label'].map(label_mapping) #3mlt mapping replaced spam and ham with 0 and 1
df.head() #brg3 rows after mapping

df.describe() #bageeb describtion data mean , var , q1 , q2 , ... etc (statistics)

df.drop_duplicates(inplace=True) #lw false m4 hy modify fe original data
df.dropna(inplace=True)


nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')

#feature engineering

# X = df.iloc[0:,2]
# y = df.iloc[:,-1]


# feature selection


#print(df.corr()) #realtion between features w y (label)


# kbest = SelectKBest(chi2, k=1)#rg3ly feature wa7d ykoon 2l best
# kbest.fit_transform(X, y)#apply 3la x , y
# print(kbest.get_support()) # btrg3 2l col 2ly 25tartoo

#df.drop(df.iloc[:,1])

X=df['text']
y=df['label']



# 7tohm kolohm fe string wa7ed
text = ' '.join(df['text'])

# split text to words 3n ba3d
words = text.split()

# calc word zahret kam marra
word_counts = Counter(words)

# 4oof 2ktr words 2tkrrt
top_n = 10
common_words = word_counts.most_common(top_n)
words, counts = zip(*common_words) #words -> common words , counts -> num of occurs



# newcol=[]
# for i in data["text"]:
#     newcol.append(len(i))
# def split_text(text):
#     subject, body = text.split('\n', 1)
#     return pd.Series([subject, body], index=['Subject', 'Body'])
#
# #ba split 3la 2l satr 2lly ba3doo text to subject and body
#
# # Apply the function to the 'text' column
# df[['text', 'Body']] = df['text'].apply(split_text) #h3ml keda 3l kol el cols fe data frame
# def preprocess_text(text):
#     # Lowercasing
#     text = text.lower() #lower casing
#
#     # Handling Special Characters and URLs
#     # Replace URLs with a special token
#     text = re.sub(r'http\S+', 'URL', text) #regural expressions b replace urls
#     # Remove other special characters
#     text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
#
#     # Handling Email Headers
#     lines = text.split('\n')
#     # Remove headers that start with "Subject:"
#     lines = [line for line in lines if not line.startswith("Subject:")] #remove sbjects mn kolo 34an fe mails mn 8eer subjects
#     text = '\n'.join(lines)
#
#     # Tokenization
#     tokens = word_tokenize(text)
#
#     # Removing stopwords
#     stop_words = set(stopwords.words('english'))
#     tokens = [token for token in tokens if token not in stop_words]
#
#     # Lemmatization
#     lemmatizer = WordNetLemmatizer()
#     tokens = [lemmatizer.lemmatize(token) for token in tokens] #byrg3 2l word to thier base forms mn 2l dictionary
#
#     # Join tokens back into a single string
#     preprocessed_text = ' '.join(tokens) #final text ba3d 2l preprocess w steps of tokens
#
#     return preprocessed_text
#



#Term Frequency tf 2l klma 2tkrrt kam marra
#idf overall rarity across text kolo bedy kol word score or weight

vectorizer = TfidfVectorizer(max_features=2000) #2000 terms m44 data features kol ma tzeed bt return wider range of vocabs
X_features = vectorizer.fit_transform(X) #b3ml cutomization ll feature bta3y fe vectors


X_train, X_test, y_train, y_test = train_test_split(X_features, y, test_size=0.2, stratify=y, random_state=42)


lr_model = LogisticRegression(C=1.0, solver='liblinear')
lr_model.fit(X_train, y_train)


y_pred = lr_model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print("Logistic regression Accuracy:", accuracy)

# Train an SVM model
svm_model = SVC(kernel='rbf', C=1.0)  # Adjust hyperparameters as needed
svm_model.fit(X_train, y_train)

# Make predictions on the test set
y_pred_svm = svm_model.predict(X_test)

# Calculate accuracy (for SVM)
svm_accuracy = accuracy_score(y_test, y_pred_svm)
print("SVM Accuracy:", svm_accuracy)



decision_tree=DecisionTreeClassifier(criterion='entropy')
decision_tree.fit(X_train,y_train)
y_predicted_decision=decision_tree.predict(X_test)
accuracy_tree = accuracy_score(y_test,y_predicted_decision)
print("Decision tree accuracy",accuracy_tree)





# Create a KNN classifier
knn_model = KNeighborsClassifier(n_neighbors=5)  # k num of clusters

# Train the model
knn_model.fit(X_train, y_train)

# Make predictions
y_pred = knn_model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)
print("Knn Accuracy:", accuracy)





# Create a Random Forest classifier
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)

# Train the model
rf_model.fit(X_train, y_train)

# Make predictions
y_pred = rf_model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)
print("Random forest Accuracy:", accuracy)




def draw_graph():


    # Create a bar chart of the most common words
    plt.bar(words, counts)
    plt.xlabel('Word')
    plt.ylabel('Count')
    plt.title(f'Top {top_n} Most Common Words')
    plt.xticks(rotation=45)
    plt.show()


def pie_chart():

    # pie chart precent of ham w spam in data

  #  df['label_num'].plot(kind='hist', bins=20, title='label_num')
    plt.gca().spines[['top', 'right', ]].set_visible(False)

    label_counts = df['label'].value_counts()
    plt.pie(label_counts, labels=label_counts.index, autopct='%1.1f%%')
    plt.title('Distribution of Labels')
    plt.show()


def text_freq():
    text_lengths = df['text'].str.len()
    plt.hist(text_lengths, bins=30)
    plt.xlabel('Text Length')
    plt.ylabel('Frequency')
    plt.title('Text Length Distribution')
    plt.show()


def predict_spam():
    try:
        # Get user inputs
        feature3 = entry_data['text'].get()
        if not feature3:
            messagebox.showerror("Error", "Please enter some text to predict.")


        #feature buffer
        z = [ feature3]

        # 23ml df mn input
        input_df = pd.DataFrame([z], columns=[ 'text'])  #2ly hy5o4 h3tbro text col

        # apply 2l vectorizer
        text_features = vectorizer.transform(input_df['text'])

        # Concatenate numerical features with text features
        input_features = text_features

        # Choose the selected model for prediction
        selected_model = model_selection.get()
        if selected_model == "Logistic Regression":
            model = lr_model
        elif selected_model == "Svm":
            model = svm_model
        elif selected_model == "Decision Tree":
            model = decision_tree
        elif selected_model == "Knn":
            model = knn_model
        elif selected_model == "Random Forest":
            model = rf_model
        else:
            messagebox.showerror("Error", "Please select a model.")
            return


        prediction = model.predict(input_features)[0] #5od input feature rg3ly first element (first data point de y pred)

        # Show result
        result_text.delete(1.0, tk.END) #i can delete text 2ly da5lto mn index 1 fr text box l7d a5r 7rf
        result_text.insert(tk.END, f"Predicted Label: {'Spam' if prediction == 1 else 'Not Spam'}")

    except Exception as e:
        messagebox.showerror("Error", f"An error occurred: {str(e)}")


#23ml tkinter window
# bta3 usus
root = tk.Tk()
root.title("Spam Email Prediction")
root.geometry("400x400")  # Set window size

# user input
labels = [ 'text']
entry_data = {}

for i, label in enumerate(labels):
    tk.Label(root, text=label + ":").grid(row=i, column=0)
    entry_data[label] = tk.Entry(root)
    entry_data[label].grid(row=i, column=1)

tk.Label(root, text="Select Model:").grid(row=len(labels), column=0)
model_selection = tk.StringVar(root)
model_selection.set("Logistic Regression")  # Default selection
model_dropdown = tk.OptionMenu(root, model_selection, "Logistic Regression",
                               "Svm", "Decision Tree",
                               "Knn", "Random Forest")
model_dropdown.grid(row=len(labels), column=1)

# Button to predict
tk.Button(root, text="Predict", command=predict_spam).grid(row=len(labels) + 1, columnspan=2)

# Text field to display result
result_text = tk.Text(root, height=2, width=40)
result_text.grid(row=len(labels) + 2, columnspan=2)

graph_button = tk.Button(root, text="Show Graph", command=lambda: create_graph_window())
graph_button.grid(row=4, columnspan=2, pady=10)

def create_graph_window():

    graph_window = tk.Tk()


    graph_window.title("Email Spam Classification - Graph")

    pie_buton = tk.Button(graph_window, text="HAM vs SPAM", command=lambda: pie_chart())

    bar_button = tk.Button(graph_window, text="Most Common Words", command=lambda: draw_graph())

    text_lenght_bton = tk.Button(graph_window, text="Text Freq", command=lambda: text_freq())

    text_lenght_bton.grid(row=10, columnspan=2, pady=5)
    bar_button.grid(row=20, columnspan=2, pady=15)
    pie_buton.grid(row=4, columnspan=2, pady=10)

    graph_window.mainloop()



# Run the Tkinter event loop
root.mainloop()