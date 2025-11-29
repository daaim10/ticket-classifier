import streamlit as st
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud
import re
import json
import seaborn as sns

# Page configuration
st.set_page_config(
    page_title="🎫 Ticket Classifier",
    page_icon="🎫",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        text-align: center;
        color: #666;
        font-size: 1.2rem;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        text-align: center;
    }
    .stTextArea textarea {
        font-size: 1.1rem;
    }
    </style>
""", unsafe_allow_html=True)

# Load models and encoders
@st.cache_resource
def load_models():
    """Load all trained models and encoders"""
    try:
        vectorizer = joblib.load('tfidf_vectorizer.pkl')
        ticket_type_model = joblib.load('ticket_type_model.pkl')
        priority_model = joblib.load('priority_model.pkl')
        le_ticket_type = joblib.load('le_ticket_type.pkl')
        le_priority = joblib.load('le_priority.pkl')
        
        # Load model info if available
        try:
            with open('model_info.json', 'r') as f:
                model_info = json.load(f)
        except:
            model_info = None
        
        return vectorizer, ticket_type_model, priority_model, le_ticket_type, le_priority, model_info
    except Exception as e:
        st.error(f"Error loading models: {e}")
        st.stop()

# Load models
vectorizer, ticket_type_model, priority_model, le_ticket_type, le_priority, model_info = load_models()

# Text cleaning function
def clean_text(text):
    """Clean and preprocess text"""
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    text = re.sub(r'\S+@\S+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# Prediction function
def predict_ticket(text):
    """Predict ticket type and priority with confidence scores"""
    # Clean text
    cleaned = clean_text(text)
    
    if len(cleaned) == 0:
        return None
    
    # Vectorize
    text_tfidf = vectorizer.transform([cleaned])
    
    # Predict ticket type
    type_pred = ticket_type_model.predict(text_tfidf)[0]
    type_proba = ticket_type_model.predict_proba(text_tfidf)[0]
    type_name = le_ticket_type.inverse_transform([type_pred])[0]
    type_confidence = np.max(type_proba) * 100
    
    # Get all class probabilities for ticket type
    type_proba_dict = {
        le_ticket_type.inverse_transform([i])[0]: prob * 100 
        for i, prob in enumerate(type_proba)
    }
    
    # Predict priority
    priority_pred = priority_model.predict(text_tfidf)[0]
    priority_proba = priority_model.predict_proba(text_tfidf)[0]
    priority_name = le_priority.inverse_transform([priority_pred])[0]
    priority_confidence = np.max(priority_proba) * 100
    
    # Get all class probabilities for priority
    priority_proba_dict = {
        le_priority.inverse_transform([i])[0]: prob * 100 
        for i, prob in enumerate(priority_proba)
    }
    
    return {
        'ticket_type': type_name,
        'type_confidence': type_confidence,
        'type_probabilities': type_proba_dict,
        'priority': priority_name,
        'priority_confidence': priority_confidence,
        'priority_probabilities': priority_proba_dict,
        'cleaned_text': cleaned,
        'word_count': len(cleaned.split())
    }

# Department mapping
def get_department(ticket_type):
    """Map ticket type to department"""
    dept_mapping = {
        'Technical issue': '💻 IT Department',
        'Billing inquiry': '💰 Finance Department',
        'Product inquiry': '🛍️ Sales Department',
        'Cancellation request': '📞 Customer Service',
        'Refund request': '💳 Refunds Department',
        'Product setup': '🔧 Technical Support',
        'Account access': '🔐 Account Management',
        'General inquiry': '📋 General Support'
    }
    return dept_mapping.get(ticket_type, '📋 General Support')

# Priority emoji mapping
def get_priority_emoji(priority):
    """Get emoji for priority level"""
    emoji_mapping = {
        'Critical': '🔴',
        'High': '🟠',
        'Medium': '🟡',
        'Low': '🟢'
    }
    return emoji_mapping.get(priority, '⚪')

# Main UI
st.markdown('<h1 class="main-header">🎫 AI Support Ticket Classifier</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Intelligent ticket classification and priority prediction powered by Machine Learning</p>', unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.header("ℹ️ About This System")
    st.info("""
    This AI-powered system automatically:
    
    ✅ **Classifies** tickets into categories  
    ✅ **Predicts** urgency levels  
    ✅ **Routes** to the right department  
    ✅ **Provides** confidence scores
    
    Built with TF-IDF vectorization and Logistic Regression.
    """)
    
    if model_info:
        st.header("📊 Model Statistics")
        st.metric("Training Samples", f"{model_info['training_size']:,}")
        st.metric("Test Samples", f"{model_info['test_size']:,}")
        st.metric("Type Accuracy", f"{model_info['ticket_type_accuracy']:.2%}")
        st.metric("Priority Accuracy", f"{model_info['priority_accuracy']:.2%}")
    
    st.header("📝 Sample Tickets")
    sample_tickets = {
        "🔴 Critical - Server Down": "My server has been down since this morning and I cannot access any files. This is urgent and affecting our entire team!",
        "🟡 Billing Query": "I was charged twice for my last purchase. Can you please check my account and refund the duplicate charge?",
        "🟢 General Question": "I would like to know how to reset my password for the customer portal",
        "🟠 Technical Issue": "The application is running very slow and taking forever to load pages. This has been happening for the past week.",
        "🔴 Security Alert": "I received a suspicious email claiming to be from your company asking for my login credentials"
    }
    
    selected_sample = st.selectbox("Try a sample ticket:", [""] + list(sample_tickets.keys()))

# Main content area
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("📧 Enter Support Ticket")
    
    # Use sample ticket if selected
    default_text = sample_tickets.get(selected_sample, "")
    
    ticket_text = st.text_area(
        "Paste or type your support ticket below:",
        value=default_text,
        height=200,
        placeholder="Example: My account is locked and I cannot login to the system. I've tried resetting my password but still getting errors...",
        help="Enter the ticket subject and description"
    )
    
    col_btn1, col_btn2, col_btn3 = st.columns([1, 1, 2])
    
    with col_btn1:
        classify_button = st.button("🔍 Classify Ticket", type="primary", use_container_width=True)
    
    with col_btn2:
        clear_button = st.button("🗑️ Clear", use_container_width=True)

with col2:
    st.subheader("💡 Tips")
    st.markdown("""
    **For best results:**
    - Include both subject and description
    - Be specific about the issue
    - Mention urgency if critical
    - Provide error messages if any
    """)

# Clear button action
if clear_button:
    st.rerun()

# Classification
if classify_button and ticket_text:
    with st.spinner("🤖 Analyzing ticket..."):
        result = predict_ticket(ticket_text)
        
        if result is None:
            st.error("⚠️ Please enter a valid ticket description.")
        else:
            st.success("✅ Classification Complete!")
            
            # Results display
            st.markdown("---")
            st.subheader("📋 Classification Results")
            
            # Main metrics in cards
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.markdown(f"""
                <div style='background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                            padding: 1.5rem; border-radius: 10px; color: white;'>
                    <h3 style='margin:0; color: white;'>📁 Ticket Type</h3>
                    <h2 style='margin:0.5rem 0; color: white;'>{result['ticket_type']}</h2>
                    <p style='margin:0; font-size: 0.9rem;'>Confidence: {result['type_confidence']:.1f}%</p>
                </div>
                """, unsafe_allow_html=True)
            
            with col2:
                priority_emoji = get_priority_emoji(result['priority'])
                st.markdown(f"""
                <div style='background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%); 
                            padding: 1.5rem; border-radius: 10px; color: white;'>
                    <h3 style='margin:0; color: white;'>{priority_emoji} Priority</h3>
                    <h2 style='margin:0.5rem 0; color: white;'>{result['priority']}</h2>
                    <p style='margin:0; font-size: 0.9rem;'>Confidence: {result['priority_confidence']:.1f}%</p>
                </div>
                """, unsafe_allow_html=True)
            
            with col3:
                department = get_department(result['ticket_type'])
                st.markdown(f"""
                <div style='background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%); 
                            padding: 1.5rem; border-radius: 10px; color: white;'>
                    <h3 style='margin:0; color: white;'>🏢 Department</h3>
                    <h2 style='margin:0.5rem 0; font-size: 1.5rem; color: white;'>{department}</h2>
                    <p style='margin:0; font-size: 0.9rem;'>Auto-routed</p>
                </div>
                """, unsafe_allow_html=True)
            
            st.markdown("---")
            
            # Detailed Analysis Section
            st.subheader("📊 Detailed Analysis")
            
            tab1, tab2, tab3 = st.tabs(["📈 Confidence Scores", "☁️ Word Cloud", "📝 Ticket Info"])
            
            with tab1:
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("**Ticket Type Probabilities:**")
                    type_df = pd.DataFrame(
                        list(result['type_probabilities'].items()),
                        columns=['Type', 'Probability']
                    ).sort_values('Probability', ascending=False)
                    
                    fig, ax = plt.subplots(figsize=(8, 4))
                    colors = ['#667eea' if i == 0 else '#cccccc' for i in range(len(type_df))]
                    ax.barh(type_df['Type'], type_df['Probability'], color=colors)
                    ax.set_xlabel('Confidence (%)')
                    ax.set_title('Ticket Type Classification Scores')
                    plt.tight_layout()
                    st.pyplot(fig)
                
                with col2:
                    st.markdown("**Priority Probabilities:**")
                    priority_df = pd.DataFrame(
                        list(result['priority_probabilities'].items()),
                        columns=['Priority', 'Probability']
                    ).sort_values('Probability', ascending=False)
                    
                    fig, ax = plt.subplots(figsize=(8, 4))
                    colors = ['#f5576c' if i == 0 else '#cccccc' for i in range(len(priority_df))]
                    ax.barh(priority_df['Priority'], priority_df['Probability'], color=colors)
                    ax.set_xlabel('Confidence (%)')
                    ax.set_title('Priority Classification Scores')
                    plt.tight_layout()
                    st.pyplot(fig)
            
            with tab2:
                if len(result['cleaned_text']) > 10:
                    wordcloud = WordCloud(
                        width=800, 
                        height=400, 
                        background_color='white',
                        colormap='viridis',
                        max_words=50
                    ).generate(result['cleaned_text'])
                    
                    fig, ax = plt.subplots(figsize=(12, 6))
                    ax.imshow(wordcloud, interpolation='bilinear')
                    ax.axis('off')
                    ax.set_title('Key Terms in Ticket', fontsize=16, fontweight='bold')
                    st.pyplot(fig)
                else:
                    st.info("Ticket text too short for word cloud visualization.")
            
            with tab3:
                col1, col2 = st.columns(2)
                
                with col1:
                    st.metric("Word Count", result['word_count'])
                    st.metric("Character Count", len(ticket_text))
                
                with col2:
                    st.metric("Cleaned Word Count", len(result['cleaned_text'].split()))
                    st.metric("Cleaned Char Count", len(result['cleaned_text']))
                
                st.markdown("**Cleaned Text Preview:**")
                st.text_area("", result['cleaned_text'], height=100, disabled=True)
            
            # Recommendation section
            st.markdown("---")
            st.subheader("💡 Recommendations")
            
            if result['priority'] in ['Critical', 'High']:
                st.error(f"""
                🚨 **URGENT ACTION REQUIRED**
                - This ticket requires immediate attention
                - Estimated response time: < 1 hour
                - Escalate to senior support if needed
                """)
            elif result['priority'] == 'Medium':
                st.warning(f"""
                ⚠️ **Standard Priority**
                - Handle within 4-8 hours
                - Assign to appropriate team member
                """)
            else:
                st.info(f"""
                ✅ **Low Priority**
                - Can be handled within 24 hours
                - Add to regular queue
                """)

elif classify_button and not ticket_text:
    st.warning("⚠️ Please enter a ticket description before classifying.")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666; padding: 2rem;'>
    <p><strong>🎯 Customer Support Ticket Classifier</strong></p>
    <p>Built with Streamlit • TF-IDF • Scikit-learn</p>
</div>
""", unsafe_allow_html=True)
```
