import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
import re

# 1. إعدادات الصفحة
st.set_page_config(page_title="نظام كشف التعليقات", layout="centered")

# دالة تنظيف النص (لضمان الدقة البرمجية)
def clean_text(text):
    text = str(text)
    text = re.sub(r'[\u0617-\u061A\u064B-\u0652]', '', text)  
    text = re.sub(r'[^\w\s؟]', ' ', text)  
    text = re.sub(r'\d+', '', text)  
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# 2. تدريب الموديل في الخلفية (صامت)
@st.cache_resource
def simple_train():
    # قراءة البيانات من ملفك
    df = pd.read_csv("row_eviews_Dataset.csv", sep=";")
    
    # توحيد الفئات
    df['Class'] = df['Class'].replace({'Truthful': 'Real'})
    
    # تنظيف النصوص
    df['Text'] = df['Text'].apply(clean_text)
    
    # بناء الـ Vectorizer والموديل على عمود النص فقط
    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1,2))
    X = vectorizer.fit_transform(df['Text'])
    y = df['Class']
    
    model = LinearSVC()
    model.fit(X, y)
    
    return model, vectorizer

# تشغيل التدريب مع رسالة انتظار خفيفة
with st.spinner('يتم تشغيل النظام...'):
    model, vectorizer = simple_train()

# 3. واجهة المستخدم (التعديلات الجديدة)
st.title("نظام كشف التعليقات") # العنوان الجديد اللي طلبتيه
st.write("أدخلي نص التعليق أدناه للتحقق من مصداقيته.")

user_text = st.text_area("نص التعليق:", height=150, placeholder="اكتبي التعليق هنا...")

if st.button("تحليل التعليق"):
    if user_text.strip() == "":
        st.warning("الرجاء كتابة تعليق أولاً!")
    else:
        # معالجة النص
        cleaned_input = clean_text(user_text)
        vec_input = vectorizer.transform([cleaned_input])
        
        # التنبؤ
        prediction = model.predict(vec_input)[0]
        
        # عرض النتيجة بشكل مرتب
        if prediction == 'Real':
            st.success("✅ النتيجة: هذا التعليق يبدو **حقيقي (Real)**.")
        else:
            st.error("🚨 النتيجة: هذا التعليق قد يكون **وهمي (Fake)**.")

# مسحنا التذييل الخاص بمشروع التخرج بناءً على طلبك