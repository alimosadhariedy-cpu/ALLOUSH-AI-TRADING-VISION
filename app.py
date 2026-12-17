
import streamlit as st
import numpy as np
import cv2
from PIL import Image
from datetime import datetime
import pandas as pd

st.set_page_config(page_title="ALLOUSH AI Trading Vision", page_icon="📈", layout="wide")

st.markdown("""
<style>
.block-container{padding-top:1.2rem;max-width:1100px}
.hero{padding:22px;border-radius:18px;background:linear-gradient(120deg,#101b35,#183b55);color:white}
.metric{padding:14px;border:1px solid #334155;border-radius:14px;background:#111827}
.small{color:#94a3b8;font-size:13px}
.stButton>button{border-radius:12px;font-weight:700}
</style>
""", unsafe_allow_html=True)

if "history" not in st.session_state:
    st.session_state.history = []

st.markdown('<div class="hero"><h1>ALLOUSH AI</h1><h3>TRADING VISION</h3><p>تحليل بصري للشموع — نسخة تجريبية قابلة للتطوير</p></div>', unsafe_allow_html=True)
st.warning("تنبيه: هذه أداة تحليل تعليمي وليست توصية مالية. صورة واحدة لا تكفي للتنبؤ الموثوق بحركة السوق، ولا توجد نسبة نجاح مضمونة. لا تنفّذ صفقة اعتماداً على الإشارة وحدها.")

with st.sidebar:
    st.header("إعدادات التحليل")
    pair = st.text_input("زوج التداول / الأصل", "EUR/USD")
    candle_tf = st.selectbox("الإطار الزمني للشمعة", ["5 ثوانٍ","15 ثانية","30 ثانية","دقيقة","5 دقائق","15 دقيقة","ساعة"])
    expiry = st.selectbox("مدة التقييم المطلوبة", [45, 60, 90, 120, 180, 300], index=0, format_func=lambda x: f"{x} ثانية")
    st.caption("مدة التقييم ليست مؤقتاً متصلاً بالسوق؛ التحليل يعتمد على الصورة المرفوعة فقط.")
    st.divider()
    st.caption("الإصدار 0.1.0 — تحليل بصري تجريبي")

st.subheader("1) ارفع صورة الشارت")
uploaded = st.file_uploader("صورة واضحة تظهر الشموع ومحور السعر والوقت", type=["png","jpg","jpeg","webp"])
if uploaded:
    image = Image.open(uploaded).convert("RGB")
    arr = np.array(image)
    st.image(image, caption=f"الصورة المرفوعة — {image.width} × {image.height}", use_container_width=True)
    st.subheader("2) تحديد منطقة الشموع")
    c1,c2,c3,c4 = st.columns(4)
    with c1: left = st.slider("بداية المنطقة عرضياً %", 0, 80, 10)
    with c2: right = st.slider("نهاية المنطقة عرضياً %", 20, 100, 95)
    with c3: top = st.slider("أعلى المنطقة رأسياً %", 0, 80, 5)
    with c4: bottom = st.slider("أسفل المنطقة رأسياً %", 20, 100, 90)
    x1,x2 = int(image.width*left/100), int(image.width*right/100)
    y1,y2 = int(image.height*top/100), int(image.height*bottom/100)
    if x2 <= x1 or y2 <= y1:
        st.error("حدود القص غير صحيحة.")
        roi = None
    else:
        roi = arr[y1:y2, x1:x2]
        st.image(roi, caption="منطقة التحليل المحددة", use_container_width=True)

    def analyze_chart(rgb):
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        # Common chart candle colors; masks intentionally broad and therefore approximate.
        green = cv2.inRange(hsv, np.array([32,55,45]), np.array([95,255,255]))
        red1 = cv2.inRange(hsv, np.array([0,65,45]), np.array([12,255,255]))
        red2 = cv2.inRange(hsv, np.array([168,65,45]), np.array([180,255,255]))
        red = cv2.bitwise_or(red1, red2)
        h,w = green.shape
        # Aggregate colored pixels into narrow vertical columns, then group adjacent columns.
        gcol = (green > 0).sum(axis=0)
        rcol = (red > 0).sum(axis=0)
        active = (gcol + rcol) >= max(3, int(h*0.012))
        groups=[]
        idx=np.where(active)[0]
        if len(idx):
            start=prev=idx[0]
            for v in idx[1:]:
                if v-prev > 3:
                    groups.append((start,prev))
                    start=v
                prev=v
            groups.append((start,prev))
        candles=[]
        for a,b in groups:
            if b-a+1 > max(24, int(w*.08)): 
                continue
            subg=green[:,a:b+1] > 0
            subr=red[:,a:b+1] > 0
            gc=int(subg.sum()); rc=int(subr.sum())
            total=gc+rc
            if total < max(8,int(h*.025)): continue
            color="صاعدة" if gc>rc else "هابطة"
            ys,xs=np.where((subg|subr))
            if len(ys)==0: continue
            candles.append({"x":(a+b)/2,"top":int(ys.min()),"bottom":int(ys.max()),
                            "color":color,"pixels":total,"green":gc,"red":rc})
        candles=sorted(candles,key=lambda z:z["x"])
        return candles, green, red

    if roi is not None and st.button("حلّل الشموع الآن", type="primary", use_container_width=True):
        candles, gm, rm = analyze_chart(roi)
        if len(candles) < 3:
            st.error("لم أتمكن من تمييز 3 شموع ملونة على الأقل. جرّب صورة أوضح، أو عدّل منطقة القص لتشمل الشموع فقط.")
        else:
            recent=candles[-12:]
            up=sum(c["color"]=="صاعدة" for c in recent)
            down=len(recent)-up
            # Image-coordinate trend: lower y means visually higher on chart.
            centers=np.array([(c["top"]+c["bottom"])/2 for c in recent],dtype=float)
            slope=float(np.polyfit(np.arange(len(centers)),centers,1)[0])
            net=float(centers[0]-centers[-1])
            color_bias=(up-down)/len(recent)
            trend_bias=np.tanh(net/max(8, np.std(centers)*2))
            score=0.58*color_bias+0.42*trend_bias
            if score > .20: direction="ميل صاعد"
            elif score < -.20: direction="ميل هابط"
            else: direction="محايد / غير واضح"
            strength=min(85, int(50+abs(score)*35))
            # Explicitly not a calibrated probability.
            st.session_state.last_result={
                "الوقت":datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "الزوج":pair,"الإطار":candle_tf,"مدة التقييم":f"{expiry} ثانية",
                "الشموع المرصودة":len(candles),"آخر شموع":len(recent),
                "الصاعد":up,"الهابط":down,"الميل":direction,
                "مؤشر قوة النمط":f"{strength}/100 (غير معاير)"
            }
            st.subheader("3) نتيجة التحليل")
            a,b,c=st.columns(3)
            a.metric("الشموع التي رصدها النظام",len(candles))
            b.metric("شموع صاعدة / هابطة",f"{up} / {down}")
            c.metric("مؤشر قوة النمط",f"{strength}/100")
            if direction=="ميل صاعد":
                st.success("الميل المرصود: صاعد ↑")
            elif direction=="ميل هابط":
                st.error("الميل المرصود: هابط ↓")
            else:
                st.info("الميل المرصود: محايد — لا توجد إشارة واضحة")
            st.write(f"**الزوج:** {pair}  |  **إطار الشارت:** {candle_tf}  |  **مدة التقييم المختارة:** {expiry} ثانية")
            st.caption("المؤشر يقيس توافق ألوان الشموع واتجاه مواقعها داخل الصورة فقط. ليس احتمالاً إحصائياً للربح، ولا يحلل تدفق الأسعار الحي أو الأخبار أو السبريد.")
            st.subheader("الشموع التي تم رصدها (آخر 12)")
            df=pd.DataFrame([{"الترتيب":i+1,"اللون":c["color"],"موضع أفقي":round(c["x"])} for i,c in enumerate(recent)])
            st.dataframe(df, use_container_width=True, hide_index=True)
            st.session_state.history.append(st.session_state.last_result)
            st.info("لتحسين الدقة لاحقاً: نحتاج صوراً معيارية من أزواج وإطارات زمنية مختلفة، ثم اختباراً تاريخياً خارج العينة قبل عرض أي معدل نجاح.")

else:
    st.info("ارفع لقطة شاشة للشارت للبدء. يفضّل إخفاء أي بيانات حساب أو معلومات شخصية قبل الرفع.")

st.divider()
st.subheader("سجل التحليلات")
if st.session_state.history:
    st.dataframe(pd.DataFrame(st.session_state.history), use_container_width=True, hide_index=True)
    csv=pd.DataFrame(st.session_state.history).to_csv(index=False).encode("utf-8-sig")
    st.download_button("تنزيل سجل التحليلات CSV", csv, "alloush_analysis_history.csv", "text/csv")
else:
    st.caption("لا توجد تحليلات محفوظة في هذه الجلسة بعد.")

st.caption("ملاحظة الخصوصية: في هذا النموذج، تُعالج الصورة داخل جلسة التطبيق ولا يتم إرسالها إلى خدمة ذكاء اصطناعي خارجية. سجل الجلسة مؤقت.")
