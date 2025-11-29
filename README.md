# 🎫 AI Customer Support Ticket Classifier

An intelligent ML-powered system that automatically classifies customer support tickets and predicts priority levels.

## 🎯 Features

- **Automatic Classification**: Categorizes tickets into different types
- **Priority Prediction**: Determines urgency level (Critical/High/Medium/Low)
- **Department Routing**: Suggests the appropriate department
- **Confidence Scores**: Shows prediction confidence with visual charts
- **Word Cloud Analysis**: Visualizes key terms in tickets

## 🛠️ Tech Stack

- **Machine Learning**: Scikit-learn, TF-IDF Vectorization, Logistic Regression
- **Frontend**: Streamlit
- **Data Processing**: Pandas, NumPy
- **Visualization**: Matplotlib, Seaborn, WordCloud

## 📊 Model Performance

- Ticket Type Classification Accuracy: ~90%+
- Priority Prediction Accuracy: ~85%+
- Training Data: Customer support ticket dataset

## 🚀 Live Demo

[Try the app here](#) *(Add your Streamlit link after deployment)*

## 💻 Local Setup
```bash
pip install -r requirements.txt
streamlit run app.py
```

## 📁 Project Structure
```
├── app.py                    # Main Streamlit application
├── tfidf_vectorizer.pkl      # Trained TF-IDF vectorizer
├── ticket_type_model.pkl     # Ticket classification model
├── priority_model.pkl        # Priority prediction model
├── le_ticket_type.pkl        # Label encoder for ticket types
├── le_priority.pkl           # Label encoder for priorities
├── model_info.json           # Model metadata and statistics
└── requirements.txt          # Python dependencies
```

## 👨‍💻 Author

Built with ❤️ using Python, Scikit-learn, and Streamlit

---

**Note**: This project demonstrates practical ML engineering skills including data preprocessing, model training, deployment, and building user-friendly interfaces.
