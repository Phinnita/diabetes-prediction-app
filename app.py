import streamlit as st
import numpy as np
import joblib

# 1. Set หน้าตาและธีมเบื้องต้นของเว็บเบราว์เซอร์
st.set_page_config(page_title="AI Diabetes Screen - Green Theme", page_icon="🟢", layout="centered")

# ตกแต่งสไตล์ CSS ปรับโทนสีเขียวและหน้าตาปุ่มให้สวยงามเป็นมิตร
st.markdown("""
    <style>
    /* เปลี่ยนสีปุ่มกดวิเคราะห์ให้เป็นสีเขียวสุขภาพ */
    div.stButton > button:first-child {
        background-color: #2e7d32;
        color: white;
        border-radius: 8px;
        border: none;
        font-weight: bold;
        padding: 0.6rem 2rem;
        transition: all 0.3s ease;
    }
    div.stButton > button:first-child:hover {
        background-color: #1b5e20;
        color: #e8f5e9;
        box-shadow: 0 4px 8px rgba(0,0,0,0.15);
    }
    /* เส้นคั่นสไตล์สีเขียวอ่อน */
    hr {
        border-top: 2px solid #c8e6c9;
    }
    /* ตกแต่งหัวข้อหัวเว็บ */
    h1 {
        color: #1b5e20;
    }
    h2, h3 {
        color: #2e7d32;
    }
    </style>
""", unsafe_allow_html=True)

# 2. โหลดโมเดล SVM และ Scaler
@st.cache_resource
def load_model():
    data = joblib.load("diabetes_svm_system.pkl")
    return data["model"], data["scaler"]

try:
    model, scaler = load_model()
except FileNotFoundError:
    st.error("❌ ไม่พบไฟล์ 'diabetes_svm_system.pkl' กรุณาตรวจสอบตำแหน่งไฟล์")
    st.stop()

# 3. ส่วนหัวของหน้าเว็บ
st.title("🟢 ระบบคัดกรองและประเมินความเสี่ยงโรคเบาหวานขั้นสูง")
st.write("วิเคราะห์สภาวะร่างกายเชิงลึกด้วยปัญญาประดิษฐ์ (AI SVM) ร่วมกับดัชนีชี้วัดสุขภาพและพฤติกรรมการบริโภค")
st.markdown("<hr>", unsafe_allow_html=True)

# 4. ส่วนที่ 1: ข้อมูลทั่วไปและดัชนีมวลกาย
st.subheader("👤 1. ข้อมูลทั่วไปและสรีระวิทยา")
col_a, col_b = st.columns(2)

with col_a:
    gender = st.radio("เพศสภาพ (Gender)", ["หญิง (Female)", "ชาย (Male)"])
    age = st.slider("อายุ (ปี)", min_value=1, max_value=120, value=30)
    
with col_b:
    weight = st.number_input("น้ำหนักตัว (กิโลกรัม)", min_value=10.0, max_value=250.0, value=60.0, step=0.1)
    height = st.number_input("ส่วนสูง (เซนติเมตร)", min_value=100.0, max_value=250.0, value=165.0, step=0.1)

# คำนวณ BMI อัตโนมัติหลังบ้าน
height_m = height / 100.0
bmi = weight / (height_m ** 2)

# แสดงกล่องแจ้งเตือน BMI สีเขียวมินต์สบายตา
st.info(f"📊 ดัชนีมวลกาย (BMI) ของคุณคือ: **{bmi:.2f}**")

st.markdown("<hr>", unsafe_allow_html=True)

# 5. ส่วนที่ 2: ประวัติครอบครัวและอาการบ่งชี้
st.subheader("🧬 2. ประวัติพันธุกรรมและอาการบ่งชี้")
col_c, col_d = st.columns(2)

with col_c:
    family_history = st.selectbox(
        "มีญาติสายตรง (พ่อ แม่ พี่ น้อง) เป็นโรคเบาหวานหรือไม่?",
        ["ไม่มีเลย", "มี 1 คน", "มีมากกว่า 1 คน"]
    )
    if family_history == "ไม่มีเลย":
        pedigree = 0.25
    elif family_history == "มี 1 คน":
        pedigree = 0.55
    else:
        pedigree = 0.85

    exercise = st.selectbox(
        "ความถี่ในการออกกำลังกาย",
        ["แทบไม่ได้ออกกำลังกายเลย", "1-2 วัน/สัปดาห์ (ปานกลาง)", "3 วันขึ้นไป/สัปดาห์ (สม่ำเสมอ)"]
    )

with col_d:
    st.write("🚨 **คุณมีอาการเหล่านี้บ่อยครั้งหรือไม่?**")
    symptom_urine = st.checkbox("ปัสสาวะบ่อยผิดปกติ (โดยเฉพาะตอนกลางคืน)")
    symptom_thirst = st.checkbox("กระหายน้ำบ่อย คอแห้ง หิวน้ำตลอดเวลา")
    symptom_wounds = st.checkbox("เป็นแผลแล้วหายช้ากว่าปกติ หรือผิวหนังแห้งคัน")

st.markdown("<hr>", unsafe_allow_html=True)

# 6. ส่วนที่ 3: สัดส่วนอาหาร (%)
st.subheader("🍽️ 3. สัดส่วนอาหารพฤติกรรมการกินในแต่ละวัน")
pct_sweets = st.slider("ของหวาน / ชานม / น้ำอัดลม (%)", min_value=0, max_value=100, value=15)
pct_carbs = st.slider("แป้งขัดสี / ข้าวขาว / เส้นก๋วยเตี๋ยว (%)", min_value=0, max_value=100, value=45)
pct_healthy = st.slider("ผักใบเขียว / โปรตีนไขมันต่ำ / ธัญพืช (%)", min_value=0, max_value=100, value=30)

st.markdown("<hr>", unsafe_allow_html=True)

# 7. ส่วนที่ 4: ข้อมูลจากผลตรวจเลือด (ผลแล็บ)
st.subheader("🩸 4. ข้อมูลการตรวจร่างกายทางแพทย์ (ประมาณการได้จากบ้าน)")
col1, col2 = st.columns(2)

with col1:
    if gender == "ชาย (Male)":
        pregnancies = 0
    else:
        pregnancies = st.number_input("จำนวนครั้งที่เคยตั้งครรภ์ (กรอก 0 ถ้าไม่เคย)", min_value=0, max_value=20, value=0, step=1)
        
    glucose = st.number_input("ระดับน้ำตาลในเลือด (หากไม่ทราบค่าแล็บ ให้คงค่าปกติไว้ที่ 90-100) [mg/dL]", min_value=0, max_value=300, value=95, step=1)

with col2:
    blood_pressure = st.number_input("ความดันโลหิตช่วงล่าง (หากไม่ทราบค่าแล็บ ให้คงค่ามาตรฐานไว้ที่ 70-80) [mm Hg]", min_value=0, max_value=200, value=75, step=1)
    
    skin_type = st.selectbox(
        "ประเมินความหนาของชั้นไขมันใต้ผิวหนัง (กะปริมาณคร่าวๆ ตามรูปร่าง)",
        ["บาง / ผอมเพรียว", "สมส่วน / มาตรฐานทั่วไป", "เริ่มท้วม / มีเนื้อมีหนัง", "อ้วน / ท้วมมาก"]
    )
    if skin_type == "บาง / ผอมเพรียว":
        skin_thickness = 10
    elif skin_type == "สมส่วน / มาตรฐานทั่วไป":
        skin_thickness = 20
    elif skin_type == "เริ่มท้วม / มีเนื้อมีหนัง":
        skin_thickness = 35
    else:
        skin_thickness = 50

    insulin = st.number_input("ระดับอินซูลินในเลือด (หากไม่ทราบค่าแล็บ ให้คงค่ามาตรฐานไว้ที่ 80) [mu U/ml]", min_value=0, max_value=900, value=80, step=1)

st.markdown("<hr>", unsafe_allow_html=True)

# 8. การประมวลผลลัพธ์
btn_col1, btn_col2 = st.columns([4, 1])

with btn_col1:
    submit = st.button("🔮 เริ่มวิเคราะห์ความเสี่ยงองค์รวมเชิงลึก", use_container_width=True)
with btn_col2:
    # ปุ่มรีเซ็ตหน้าเว็บเพื่อล้างข้อมูล
    reset = st.button("🔄 ล้างข้อมูล", use_container_width=True)
    if reset:
        st.rerun()

if submit:
    # ส่งตัวแปรหลักเข้าโมเดล AI SVM ตัวเดิม
    input_data = np.array([[pregnancies, glucose, blood_pressure, skin_thickness, insulin, bmi, pedigree, age]])
    input_scaled = scaler.transform(input_data)
    ai_prediction = model.predict(input_scaled)[0]
    
    st.markdown("### 📝 รายงานผลการตรวจคัดกรองสุขภาพ:")
    
    # 🌟 แถบประเมินความเสี่ยงด้วยสีและข้อความเด่นชัด
    if ai_prediction == 1:
        st.error("🔴 **ผลลัพธ์จาก AI: มีความเสี่ยงสูงทางการแพทย์ที่จะเป็นโรคเบาหวาน**")
        st.markdown("<div style='background-color:#ffebee; padding:15px; border-left:6px solid #c62828; border-radius:4px; color:#c62828; font-weight:bold;'>⚠️ คำแนะนำ: ควรนัดหมายแพทย์เพื่อตรวจค่าน้ำตาลสะสม (HbA1c) ในเลือดอย่างละเอียดโดยเร็วที่สุดเพื่อความถูกต้องแม่นยำครับ</div>", unsafe_allow_html=True)
    else:
        st.success("🟢 **ผลลัพธ์จาก AI: สัญญาณชีพและผลแล็บทางร่างกายอยู่ในเกณฑ์ปกติ (เสี่ยงต่ำ)**")
        st.markdown("<div style='background-color:#e8f5e9; padding:15px; border-left:6px solid #2e7d32; border-radius:4px; color:#2e7d32; font-weight:bold;'>🎉 คำแนะนำ: ร่างกายของคุณยังอยู่ในเกณฑ์ดีเยี่ยม รักษาวินัยการกินและการใช้ชีวิตที่ดีแบบนี้ต่อไปนะครับ</div>", unsafe_allow_html=True)
        
    # วิเคราะห์ข้อมูลทางกายภาพและ BMI
    st.markdown("### ⚖️ วิเคราะห์สรีระและดัชนีมวลกาย:")
    if bmi >= 25.0:
        st.warning(f"• น้ำหนักตัวของคุณเกินเกณฑ์มาตรฐาน (BMI: {bmi:.2f}) ซึ่งความอ้วนหรือน้ำหนักเกินเป็นหนึ่งในตัวเร่งปฏิกิริยาหลักที่ทำให้เซลล์ในร่างกายเกิดภาวะดื้ออินซูลิน")
    else:
        st.write(f"• ดัชนีมวลกายอยู่ในเกณฑ์เหมาะสมตามมาตรฐานสากล (BMI: {bmi:.2f})")
        
    # วิเคราะห์พฤติกรรมการบริโภคและการออกกำลังกาย
    st.markdown("### 🥗 พฤติกรรมการใช้ชีวิตและการรับประทานอาหาร:")
    st.write(f"- 🍭 สัดส่วนน้ำตาลและของหวานในแต่ละวัน: **{pct_sweets}%** " + ("*(สูงเกินเกณฑ์ มีโอกาสเกิดน้ำตาลสะสมสะสมในตับ)*" if pct_sweets > 30 else "*(อยู่ในเกณฑ์ควบคุมได้ดี ปลอดภัย)*"))
    
    if exercise == "แทบไม่ได้ออกกำลังกายเลย":
        st.warning("• พฤติกรรมเนือยนิ่ง: การขาดกิจกรรมทางกายทำให้อัตราการนำน้ำตาลในกระแสเลือดไปเผาผลาญที่กล้ามเนื้อลดต่ำลง")
        
    # วิเคราะห์อาการบ่งชี้สุ่มเสี่ยง
    symptoms_count = sum([symptom_urine, symptom_thirst, symptom_wounds])
    if symptoms_count > 0:
        st.markdown("### ⚠️ อาการบ่งชี้ทางคลินิกที่ต้องเฝ้าระวัง:")
        st.warning(f"• พบสัญญาณอาการข้างเคียงร่วมของโรคเบาหวานจำนวน {symptoms_count} อาการ แม้ว่าผลแล็บที่กรอกมาอาจจะยังปกติอยู่ แต่ไม่ควรนิ่งนอนใจ")

# 9. Medical Disclaimer ท้ายเว็บเพิ่มความน่าเชื่อถือสมจริงสากล
st.markdown("<br><br><hr>", unsafe_allow_html=True)
st.caption("ℹ️ **ข้อจำกัดความรับผิดชอบทางการแพทย์ (Medical Disclaimer):** ระบบนี้เป็นเพียงแบบประเมินและคัดกรองความเสี่ยงเบื้องต้นด้วยแบบจำลองคณิตศาสตร์ปัญญาประดิษฐ์ (AI) เท่านั้น ไม่สามารถใช้ทดแทนการวินิจฉัยโรค การรักษา หรือการตรวจชิ้นเนื้อและเลือดโดยตรงจากสถานพยาบาลและแพทย์ผู้เชี่ยวชาญได้")