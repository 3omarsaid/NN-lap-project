# دليل التعلم الشامل والمادة الدراسية — NeuroBenchmark Lab
*(Learning Guide & Engineering Notebook)*

> **ملاحظة:** هذا الدليل مكتوب بالعامية المصرية الهندسية مع الحفاظ على كل المصطلحات التقنية (Technical Terms) باللغة الإنجليزية كما هي، ليكون مرجعك الدراسي واستعدادك الكامل لمناقشة المشروع وأي مقابلة عمل (Technical Interview).

---

## 1. الرؤية الأكاديمية: إيه فكرة المشروع بالضبط؟

فكرة **NeuroBenchmark Lab** مبنية على سؤال جوهري في التعلم العميق:  
**"إزاي شكل ونوع الداتا (Data Modality & Topology) بيحدد نوع الشبكة العصبية والـ Hyperparameters الأنسب لها؟"**

المشروع يغطي ويدمج المحاضرات والسكاشن اللي أخذتوها في المصادر:
- **المحور الأول (Tabular & Regression/Classification):** شبكات الـ MLP، وظاهرة الـ Overfitting على الداتا الصغيرة والمشوشة، والمقارنة المباشرة بين حلول التعميم (Dropout، L2 Regularization، Early Stopping).
- **المحور الثاني (Computer Vision & CNNs):** إثبات ليه الـ MLP فاشل ومكلف جداً في الصور، وليه الـ CNN بيكتسح الصور بأقل من عُشر عدد الـ Parameters بفضل الـ Convolutions والـ Pooling والـ Augmentation.

---

## 2. مفاهيم المحور الأول: الداتا الجدولية وظاهرة الـ Overfitting

### أ. التقسيم الذهبي (Train / Validation / Test Split)
- **Train Set (70%):** الداتا الوحيدة اللي الـ Model بيشوفها ويحسب عليها الـ Gradients ويعدل أوزانه (`optimizer.step()`).
- **Validation Set (15%):** بنقيس عليها الأداء في نهاية كل Epoch عشان نكشف الـ Overfitting ونحدد أفضل Hyperparameters أو نعمل Early Stopping. **الـ Model مابيعدلش أوزانه عليها أبداً.**
- **Test Set (15%):** الخزنة المغلقة. **بتتفتح مرة واحدة فقط في نهاية المشروع كتقييم نهائي غير متحيز.** أي استخدام للـ Test Set أثناء التدريب يعتبر خيانة علمية (Data Leakage).

---

### ب. ليه بيحصل Overfitting وإزاي بنعالجه؟ (منهج نوتبوك 3)
لو عندك داتا صغيرة ومشوشة (مثلاً 30 عينة لكل كلاس)، وموديل MLP كبير (3 طبقات خفية):
- **الأعراض:** الـ Train Loss يفضل ينزل ويقترب من الصفر والـ Train Accuracy توصل 100%، بينما الـ Validation Loss بعد كام Epoch يبتدي يرتفع فجأة والـ Accuracy تنهار.
- **السبب:** الموديل حفظ النقط الفردية والنويز (Noise) بدل ما يتعلم النمط الحقيقي (True Underlying Distribution).

#### الحلول الثلاثة المقارنة في البلاتفورم:
1. **الـ Dropout (Solution 1):**
   - في كل Forward Pass، بنطفي نسبة عشوائية من الـ Neurons (مثلاً $p = 0.4$) ونخلي مخرجاتها بصفر.
   - **السر الهندسي:** ده بيجبر الشبكة إنها ما تعتمدش على نيرون معين "بطل"، فبتتعلم تمثيلات مكررة وقوية (Redundant Robust Representations).
   - *ملاحظة إنترفيو:* بنستخدم Dropout في الـ Training فقط، لكن في الـ Inference بنقفله عبر `model.eval()`.
2. **الـ L2 Regularization / Weight Decay (Solution 2):**
   - بنضيف عقاب (Penalty) في دالة الـ Loss على أحجام الأوزان الكبيرة:  
     $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{original}} + \frac{\lambda}{2} \sum w_i^2$$
   - **السر الهندسي:** الأوزان الكبيرة جداً بتخلي الـ Decision Boundary متعرج وحاد جداً (حساس لأي نويز). الـ L2 بيجبر الأوزان تفضل صغيرة وقريبة من الصفر، فينتج عنه Decision Boundary ناعم وسلس يعمم بشكل أفضل.
3. **الـ Early Stopping (Solution 3):**
   - بنراقب الـ Validation Loss كل Epoch؛ أول ما يقف عن التحسن لعدد معين من الـ Epochs (الـ Patience = 10 مثلاً)، بنوقف التدريب فوراً ونسترجع أوزان أحسن Epoch مرت علينا (Best Checkpoint).

---

## 3. مفاهيم المحور الثاني: الرؤية الحاسوبية والـ CNNs (منهج نوتبوك 8)

### أ. الصورة كـ Tensor
- الصورة في PyTorch بتكون Tensor بأبعاد `(C, H, W)`:
  - $C$: عدد القنوات (Channels)؛ 1 للصور الرمادية (Grayscale كـ MNIST)، و 3 للصور الملونة (RGB).
  - $H, W$: الارتفاع والعرض بالبكسل ($28 \times 28$).
- الـ Batch بيكون 4D Tensor: `(N, C, H, W)` حيث $N$ هو الـ Batch Size.

---

### ب. ليه الـ MLP فاشل في الصور والـ CNN ضروري؟
تخيل صورة MNIST عادية $28 \times 28 = 784$ بكسل:
1. **انفجار عدد الـ Parameters (Parameter Explosion):**  
   لو دخلناها على طبقة خفية بـ 128 نيرون في MLP:
   $$\text{Weights} = 784 \times 128 = 100,352 \text{ بارامتر في أول طبقة فقط!}$$
   بينما في الـ **CNN**: أول طبقة `Conv2d(1, 16, kernel_size=3)`:
   $$\text{Weights} = 16 \times (1 \times 3 \times 3) + 16 (\text{biases}) = 160 \text{ بارامتر فقط!}$$
2. **فقدان العلاقات المكانية (Loss of Spatial Locality):**  
   في الـ MLP بنعمل `Flatten` للصورة لمتجه 1D، فالبكسل رقم 1 ميعرفش إنه كان جنب البكسل رقم 28. الـ CNN بيحافظ على شكل الصورة ثنائي الأبعاد 2D.
3. **عدم وجود Translation Invariance:**  
   في الـ MLP، لو رقم 7 مرسوم في الزاوية اليمين فوق، الأوزان اللي بتتعلم تكتشفه مختلفة تماماً عن لو اترسم في النص. في الـ CNN، نفس الـ Kernel (الفلتر) بيلف على الصورة كلها، فلو شاف الـ 7 في أي مكان هيكتشفه بنفس الفلتر (Weight Sharing).

---

### ج. ميكانيكا طبقة الـ Convolution
- **الـ Kernel:** مصفوفة صغيرة (مثلاً $3 \times 3$) بتنزلق فوق الصورة وتعمل Dot Product مع البكسلات لاستخراج ميزات (Features) زي الحواف الرأسية، الأفقية، والمنحنيات.
- **قانون حساب أبعاد المخرج (Output Dimension Formula):**  
  $$W_{\text{out}} = \left\lfloor \frac{W_{\text{in}} - K + 2P}{S} \right\rfloor + 1$$
  - $K$: حجم الفلتر (Kernel Size).
  - $S$: مقدار القفزة (Stride).
  - $P$: التبطين بحواف أصفار (Padding).

---

### د. طبقات التجميع (Pooling Layers)
- وظيفتها تصغير أبعاد الـ Feature Maps بنسبة 50% مع الحفاظ على أهم الميزات (`MaxPool2d(2)`).
- **أهم معلومة إنترفيو:** طبقة الـ Pooling تحتوي على **صفر من الـ Learnable Parameters**! هي مجرد عملية رياضية ثابتة (Fixed Mathematical Operation) بتاخد أعلى قيمة أو المتوسط.

---

### هـ. زيادة البيانات (Data Augmentation) عبر `transforms.v2`
- بنعمل تعديلات عشوائية طفيفة على الصور أثناء الـ Training فقط (دوران خفيف `RandomRotation(15)`، إزاحة خفيفة `RandomAffine`).
- **الميزة:** بنولد صور جديدة ومختلفة في كل Epoch بدون ما نستهلك بايت واحد إضافي من الـ RAM أو الـ Disk، وده بيمنع الـ Overfitting على الصور.

---

## 4. أسئلة المقابلات الشخصية المتوقعة (Interview Q&A)

### س1: ما هو الفرق الجوهري بين `nn.CrossEntropyLoss` و `nn.BCEWithLogitsLoss`؟
**الإجابة:**  
- `nn.BCEWithLogitsLoss`: مخصص للـ Binary Classification (مخرج واحد $y \in \{0, 1\}$). بيطبق الـ Sigmoid داخلياً مع الـ Binary Cross Entropy بطريقة عددية مستقرة (Log-Sum-Exp Trick) لمنع الـ Overflow والـ Underflow.
- `nn.CrossEntropyLoss`: مخصص للـ Multiclass Classification ($C$ مخرجات). بيطبق الـ Softmax داخلياً مع الـ Negative Log Likelihood (NLL). لذلك الموديل بيخرج **Logits غير مطبق عليها Softmax** لتجنب عدم الاستقرار العددي.

### س2: ليه بنحتاج نكتب `model.eval()` و `torch.no_grad()` أثناء الـ Validation والـ Inference؟
**الإجابة:**  
1. `model.eval()`: بيغير سلوك الطبقات الحساسة للنمط:
   - بيعطل الـ **Dropout** تماماً عشان كل النيرونات تشتغل وتشارك.
   - بيجمد الـ **BatchNorm** ويخليه يستخدم الإحصائيات المتراكمة (`running_mean`, `running_var`) بدل إحصائيات الـ Batch الحالي.
2. `with torch.no_grad()`: بيوقف محرك الـ Autograd عن بناء شجرة الاشتقاق (Computation Graph)، وده بيوفر نصف الذاكرة ويسرع الحسابات أثناء التقييم لأننا مش محتاجين نعمل Backprop.

### س3: لو قارنا بين MLP و CNN على تصنيف صور، مين هيحتاج بارامترات أكثر ومين هيعمم أحسن؟
**الإجابة:**  
الـ MLP هيحتاج عدد بارامترات ضخم جداً بسبب الـ Fully Connected Layers اللي بتوصل كل بكسل بكل نيرون، ومع ذلك أداؤه هيكون أضعف لأنه بيفقد العلاقات المكانية (Spatial Correlation).  
بينما الـ CNN بيحتاج عدد بارامترات أقل بكثير بفضل الـ Weight Sharing ومشاركة الفلاتر عبر الصورة كلها، وبيحقق Generalization أعلى بكثير لقدرته على استخراج الميزات المحلية (Local Features).

---

## 5. مسرد المصطلحات الشامل (Glossary)

| المصطلح (Term) | المعنى بالعامية الهندسية |
|---|---|
| **Spatial Locality** | ترابط البكسلات المتجاورة مكانياً في الصورة لتشكيل معنى أو ميزة مفيدة. |
| **Weight Sharing** | استخدام نفس مصفوفة الأوزان (الـ Kernel) للمرور على الصورة كاملة بدل وزن منفصل لكل بكسل. |
| **Feature Map** | مصفوفة المخرجات الناتجة عن تطبيق فلتر الـ Convolution على الصورة. |
| **Data Augmentation** | توليد نسخ معدلة عشوائياً من البيانات أثناء التدريب لزيادة قدرة النموذج على التعميم. |
| **Logits** | القيم الخام غير المعايرة (Unnormalized Scores) الخارجة مباشرة من آخر طبقة خطية قبل الـ Softmax أو الـ Sigmoid. |
| **Generalization Gap** | الفرق بين أداء الموديل على بيانات التدريب وأدائه على بيانات التحقق ($|\text{Loss}_{\text{val}} - \text{Loss}_{\text{train}}|$). |
| **Early Stopping Patience** | عدد الـ Epochs المسموح بها للموديل بدون تحقيق تحسن في الـ Validation Loss قبل اتخاذ قرار إيقاف التدريب. |
