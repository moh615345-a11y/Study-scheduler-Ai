# دليل ربط Supabase PostgreSQL ونشر رابط عام على Render

هذا الدليل يوضح لك بالخطوات كيف تجعل المشروع **يعمل على أي جهاز من أي مكان** باستخدام قاعدة بيانات **Supabase PostgreSQL** السحابية واستضافة **Render** المجانية.

## أولاً: إنشاء قاعدة البيانات على Supabase (دقيقتان)
1. افتح [https://supabase.com](https://supabase.com) وسجّل حساباً مجانياً.
2. اضغط **New Project** واختر:
   - اسم المشروع: `study-scheduler-ai`
   - **Database Password**: اختر كلمة مرور قوية **واحفظها** عندك (بدون رموز غريبة مثل `@` أو `#` أو `%` حتى لا تحتاج URL encoding).
   - **Region**: اختر أقرب منطقة لك (مثلاً `Europe (Frankfurt)` أو `eu-central-1`).
3. بعد إنشاء المشروع، اضغط زر **Connect** في أعلى الصفحة، ثم اختر تبويب **URI** تحت **Session pooler** (المناسب جداً مع Render لأنه يدعم IPv4).
4. انسخ الرابط، واستبدل `[YOUR-PASSWORD]` بكلمة مرور قاعدة البيانات التي اخترتها:
   ```text
   postgresql://postgres.PROJECT_REF:YOUR_PASSWORD@aws-0-eu-central-1.pooler.supabase.com:5432/postgres?sslmode=require
   ```

## ثانياً: التجربة من جهازك في VS Code (محلياً مع قاعدة البيانات السحابية)
1. فك ضغط المشروع وافتحه في VS Code.
2. انسخ ملف `.env.example` إلى ملف جديد باسم `.env` في نفس مجلد `app.py`.
3. ضع رابط Supabase في السطر الأول:
   ```env
   DATABASE_URL=postgresql://postgres.PROJECT_REF:YOUR_PASSWORD@aws-0-eu-central-1.pooler.supabase.com:5432/postgres?sslmode=require
   GEMINI_API_KEY=your_optional_key_here
   ```
4. افتح Terminal في VS Code وشغّل:
   ```bash
   pip install -r requirements.txt
   python test_engine.py
   python -m uvicorn app:app --host 0.0.0.0 --port 8000 --reload
   ```
5. افتح `http://127.0.0.1:8000/api/health` في المتصفح:
   يجب أن ترى:
   ```json
   {"status":"ok","service":"cognitive-load-scheduler-v3","database_backend":"postgresql (supabase)","is_cloud_db":true}
   ```
   *(أول تشغيل ينشئ كل الجداول والحسابات التجريبية تلقائياً داخل Supabase — يمكنك رؤيتها من Table Editor في لوحة Supabase).*

## ثالثاً: رفع المشروع والحصول على رابط عام (Render)
1. أنشئ Repository جديد (Private أو Public) على **GitHub** وارفع إليه ملفات المشروع.
   - تأكد أن ملف `.env` **غير مرفوع** (ملف `.gitignore` يحميه تلقائياً).
2. ادخل على [https://render.com](https://render.com) وسجّل الدخول بحساب GitHub.
3. اضغط **New +** ← **Web Service** واختر الـ Repository الخاص بالمشروع.
4. الإعدادات (أو تلقائياً عبر `render.yaml`):
   - **Runtime**: `Python 3`
   - **Build Command**: `pip install -r requirements.txt`
   - **Start Command**: `uvicorn app:app --host 0.0.0.0 --port $PORT`
   - **Plan**: `Free`
5. في قسم **Environment Variables** أضف:
   - `DATABASE_URL` = رابط Supabase PostgreSQL (نفس الرابط أعلاه).
   - `GEMINI_API_KEY` = مفتاح Gemini (اختياري).
   - `ALLOW_DEMO_LOGIN` = `1`
6. اضغط **Create Web Service**. خلال دقيقتين سيعطيك Render رابطاً عاماً مثل:
   `https://study-scheduler-ai.onrender.com`
   أي جهاز (موبايل / لابتوب / زميلك في الكلية) يفتح نفس الرابط ويتشارك نفس قاعدة البيانات السحابية على Supabase فوراً!

## ملاحظة مهمة حول الأمان
- **لا تشارك** `DATABASE_URL` أو `GEMINI_API_KEY` في GitHub أو في الشات مع أي شخص.
- قبل العرض الرسمي أمام الدكتور، افتح الرابط العام قبلها بدقيقة لأن الخطة المجانية في Render قد تدخل في وضع سكون (sleep) بعد 15 دقيقة من عدم الاستخدام.
