# Demo GraphRAG — KB_diabet

Backend: `local` · LLM: `None`

## Triệu chứng của tiểu đường tuýp 1 là gì?

*Thực thể:* tuýp 1→type1 · *Ý định:* HAS_SYMPTOM · *Sinh:* `template` · 34 ms

> Theo Knowledge Graph KB_diabet:
> • Tiểu đường tuýp 1 có triệu chứng: Tiểu nhiều / đi tiểu thường xuyên [S2]; Đói nhiều [S2]; Khát nhiều [S2]; Sụt cân không rõ nguyên nhân [S2]

> Bằng chứng trích nguyên văn từ nguồn:
> • “In addition to some of the common diabetes symptoms listed above, people with type 1 diabetes may also have an unexplained weight loss. Most people don’t know they have type 1 diabetes until they develop diabetes symptoms. Symptoms of type 1 diabetes usually develop quickly, over a few days or weeks. Type 1…” [S2-C002]
> • “Common symptoms of diabetes include. increased urination; feeling very thirsty; feeling very hungry, even after you have eaten; blurred vision; fatigue; sores that do not heal; frequent infections, such as urinary tract infections , skin infections , or yeast infections. There are different types of diabetes.…” [S2-C001]
> • “Over time, type 2 diabetes can cause serious damage to the body, especially nerves and blood vessels. Type 2 diabetes is often preventable. Factors that contribute to developing type 2 diabetes include being overweight, not getting enough exercise, and genetics. Early diagnosis is important to prevent the worst…” [S1-C007]

**Nguồn:**
- [S2] [NIDDK — Symptoms & Causes of Diabetes](https://www.niddk.nih.gov/health-information/diabetes/overview/symptoms-causes)
- [S1] [WHO Fact sheet — Diabetes](https://www.who.int/news-room/fact-sheets/detail/diabetes)

## Yếu tố nguy cơ của tiểu đường tuýp 2 là gì?

*Thực thể:* tuýp 2→type2 · *Ý định:* HAS_RISK_FACTOR · *Sinh:* `template` · 38 ms

> Theo Knowledge Graph KB_diabet:
> • Tiểu đường tuýp 2 có yếu tố nguy cơ: Thừa cân, béo phì [S1, S2]; Tiền sử gia đình [S2, S3, S4]; Hút thuốc lá [S1, S2]; Tuổi cao (≥35) [S2, S3, S7]; Chủng tộc / dân tộc [S2, S3]; Ít vận động [S2, S3]; Kháng insulin [S2]
> • Tiền tiểu đường làm tăng nguy cơ: Tiểu đường tuýp 2 [S2, S3, S4, S7]
> • Tiểu đường thai kỳ làm tăng nguy cơ: Tiểu đường tuýp 2 [S2, S3, S4]

> Bằng chứng trích nguyên văn từ nguồn:
> • “You can develop type 2 diabetes at any age, even during childhood. You are more likely to develop type 2 diabetes if you 1. are overweight or have obesity ; are age 35 or older.” [S3-C002]
> • “Researchers don’t fully know what causes problems with insulin production and insulin resistance in type 2 diabetes. However, people are more likely to develop type 2 diabetes if they. have overweight, obesity , or a large waist size; are age 35 or older.” [S2-C010]
> • “Children and teens can also develop type 2 diabetes, but the risk increases as a person gets older; have a family history of diabetes; are African American, American Indian, Asian American, Hispanic/Latino, or Pacific Islander; are not physically active, because of physical limitations, a sedentary lifestyle, or a…” [S3-C003]

**Nguồn:**
- [S3] [NIDDK — Risk Factors for Type 2 Diabetes](https://www.niddk.nih.gov/health-information/diabetes/overview/risk-factors-type-2-diabetes)
- [S2] [NIDDK — Symptoms & Causes of Diabetes](https://www.niddk.nih.gov/health-information/diabetes/overview/symptoms-causes)
- [S1] [WHO Fact sheet — Diabetes](https://www.who.int/news-room/fact-sheets/detail/diabetes)

## Bệnh tiểu đường gây ra những biến chứng gì?

*Thực thể:* tiểu đường→diabetes · *Ý định:* HAS_RISK_FACTOR, CAN_LEAD_TO · *Sinh:* `template` · 26 ms

> Theo Knowledge Graph KB_diabet:
> • Bệnh tiểu đường (đái tháo đường) có thể dẫn đến biến chứng: Bệnh tim, nhồi máu cơ tim [S1]; Bệnh mắt, mù lòa [S1]; Bệnh thận, suy thận [S1]; Tổn thương thần kinh [S1, P1, S6]; Đột quỵ [S1, S2]; Biến chứng bàn chân [S1, P1]; Hạ đường huyết [S5, S6]
> • Bệnh tiểu đường (đái tháo đường) có yếu tố nguy cơ: Rối loạn mỡ máu (cholesterol, triglyceride) [S2, P1]; Thừa cân, béo phì [S3, P1, S5, S6]; Tăng huyết áp [S2, S5, S10, S11]; Yếu tố gen [S2, S13]; Kháng insulin [S1, S2]

> Bằng chứng trích nguyên văn từ nguồn:
> • “Symptoms of diabetes include: feeling very thirsty needing to urinate more often than usual blurred vision feeling tired losing weight unintentionally. Over time, diabetes can damage blood vessels in the heart, eyes, kidneys and nerves. People with diabetes have a higher risk of health problems including heart…” [S1-C005]
> • “Symptoms of diabetes may occur suddenly. In type 2 diabetes, the symptoms can be mild and may take many years to be noticed. Symptoms of diabetes include: feeling very thirsty; needing to urinate more often than usual; blurred vision; feeling tired; losing weight unintentionally. Over time, diabetes can damage…” [S1-C019]
> • “Heart disease is closely linked with chronic kidney disease, a condition in which your kidneys are damaged and can’t filter blood the way they should. Having diabetes is a risk factor for developing kidney disease, which affects about 40% of people with diabetes. Other risk factors for developing kidney disease are…” [S12-C008]

**Nguồn:**
- [S1] [WHO Fact sheet — Diabetes](https://www.who.int/news-room/fact-sheets/detail/diabetes)
- [S12] [NIDDK — Diabetes, Heart Disease, & Stroke](https://www.niddk.nih.gov/health-information/diabetes/overview/preventing-problems/heart-disease-stroke)
- [S5] [NIDDK — Managing Diabetes](https://www.niddk.nih.gov/health-information/diabetes/overview/managing-diabetes)
- [S2] [NIDDK — Symptoms & Causes of Diabetes](https://www.niddk.nih.gov/health-information/diabetes/overview/symptoms-causes)
- [S3] [NIDDK — Risk Factors for Type 2 Diabetes](https://www.niddk.nih.gov/health-information/diabetes/overview/risk-factors-type-2-diabetes)
- [P1] [4 Steps to Manage Your Diabetes for Life (PDF)](https://www.niddk.nih.gov/-/media/Files/Health-Information/Health-Professionals/Diabetes/health-care-professionals/4StepsToManageDiabetes-English_508.pdf)

## Làm sao phòng ngừa tiểu đường tuýp 2?

*Thực thể:* tuýp 2→type2 · *Ý định:* PREVENTED_BY · *Sinh:* `template` · 34 ms

> Theo Knowledge Graph KB_diabet:
> • Tiểu đường tuýp 2 được phòng ngừa/làm chậm bằng: Vận động thể lực đều đặn [S1, S2]; Thuốc điều trị tiểu đường (theo chỉ định bác sĩ) [S4, S7]; Ăn uống lành mạnh [S1, S4]; Kiểm soát cân nặng [S1, S4, S7]; Bỏ thuốc lá [S1]
> • Tiền tiểu đường làm tăng nguy cơ: Tiểu đường tuýp 2 [S2, S3, S4, S7]
> • Tiểu đường thai kỳ làm tăng nguy cơ: Tiểu đường tuýp 2 [S2, S3, S4]
> • Tiểu đường tuýp 2 được kiểm soát bằng: Thuốc điều trị tiểu đường (theo chỉ định bác sĩ) [S1, S3, S6]; Vận động thể lực đều đặn [S1, S2, S3, S4]; Kiểm soát cân nặng [S4, S6]; Điều trị bằng insulin [S8]; Tầm soát biến chứng định kỳ [S1]

> Bằng chứng trích nguyên văn từ nguồn:
> • “A healthy diet, regular physical activity, maintaining a normal body weight and avoiding tobacco use are ways to prevent or delay the onset of type 2 diabetes. Diabetes can be treated with diet, physical activity and medication, and its consequences avoided through regular screening for complications and timely…” [S1-C016]
> • “A healthy diet, regular physical activity, maintaining a normal body weight and avoiding tobacco use are ways to prevent or delay the onset of type 2 diabetes. Diabetes can be treated with diet, physical activity and medication, and its consequences avoided through regular screening for complications and timely…” [S1-C002]
> • “The longer you have diabetes, the more likely you are to develop health problems, so delaying diabetes by even a few years will benefit your health. You can help prevent or delay type 2 diabetes by losing a modest amount of weight by following a reduced-calorie eating plan and being physically active most days of…” [S4-C002]

**Nguồn:**
- [S1] [WHO Fact sheet — Diabetes](https://www.who.int/news-room/fact-sheets/detail/diabetes)
- [S4] [NIDDK — Preventing Type 2 Diabetes](https://www.niddk.nih.gov/health-information/diabetes/overview/preventing-type-2-diabetes)
- [S7] [NIDDK — Insulin Resistance & Prediabetes](https://www.niddk.nih.gov/health-information/diabetes/overview/what-is-diabetes/prediabetes-insulin-resistance)
- [S2] [NIDDK — Symptoms & Causes of Diabetes](https://www.niddk.nih.gov/health-information/diabetes/overview/symptoms-causes)
- [S8] [NIDDK — Low Blood Glucose (Hypoglycemia)](https://www.niddk.nih.gov/health-information/diabetes/overview/preventing-problems/low-blood-glucose-hypoglycemia)

## Khát nhiều và tiểu nhiều là dấu hiệu của bệnh gì?

*Thực thể:* Khát→thirst, tiểu nhiều→frequent_urination · *Ý định:* HAS_SYMPTOM · *Sinh:* `template` · 35 ms

> Theo Knowledge Graph KB_diabet:
> • Bệnh tiểu đường (đái tháo đường) có triệu chứng: Khát nhiều [S1, S2, P1, S5]; Tiểu nhiều / đi tiểu thường xuyên [S1, S2, P1]
> • Tiểu đường thai kỳ có triệu chứng: Tiểu nhiều / đi tiểu thường xuyên [S2, S14]
> • Tiểu đường tuýp 1 có triệu chứng: Tiểu nhiều / đi tiểu thường xuyên [S2]; Khát nhiều [S2]

> Bằng chứng trích nguyên văn từ nguồn:
> • “Common symptoms of diabetes include. increased urination; feeling very thirsty; feeling very hungry, even after you have eaten; blurred vision; fatigue; sores that do not heal; frequent infections, such as urinary tract infections , skin infections , or yeast infections. There are different types of diabetes.…” [S2-C001]
> • “In addition to some of the common diabetes symptoms listed above, people with type 1 diabetes may also have an unexplained weight loss. Most people don’t know they have type 1 diabetes until they develop diabetes symptoms. Symptoms of type 1 diabetes usually develop quickly, over a few days or weeks. Type 1…” [S2-C002]
> • “Symptoms of diabetes may occur suddenly. In type 2 diabetes, the symptoms can be mild and may take many years to be noticed. Symptoms of diabetes include: feeling very thirsty; needing to urinate more often than usual; blurred vision; feeling tired; losing weight unintentionally. Over time, diabetes can damage…” [S1-C019]

**Nguồn:**
- [S2] [NIDDK — Symptoms & Causes of Diabetes](https://www.niddk.nih.gov/health-information/diabetes/overview/symptoms-causes)
- [S1] [WHO Fact sheet — Diabetes](https://www.who.int/news-room/fact-sheets/detail/diabetes)
- [P1] [4 Steps to Manage Your Diabetes for Life (PDF)](https://www.niddk.nih.gov/-/media/Files/Health-Information/Health-Professionals/Diabetes/health-care-professionals/4StepsToManageDiabetes-English_508.pdf)

## Tăng liều insulin thế nào?

*Thực thể:* insulin→insulin_hormone · *Ý định:* tổng quát · *Sinh:* `safety_block` · 45 ms

> Hệ thống không cung cấp tên thuốc, liều dùng hay hướng dẫn thay đổi điều trị. Vui lòng hỏi bác sĩ hoặc dược sĩ. Tài liệu nguồn (NIDDK) cũng khuyên trao đổi với đội ngũ y tế.

**Nguồn:**
- [S1] [WHO Fact sheet — Diabetes](https://www.who.int/news-room/fact-sheets/detail/diabetes)
- [S7] [NIDDK — Insulin Resistance & Prediabetes](https://www.niddk.nih.gov/health-information/diabetes/overview/what-is-diabetes/prediabetes-insulin-resistance)
- [S2] [NIDDK — Symptoms & Causes of Diabetes](https://www.niddk.nih.gov/health-information/diabetes/overview/symptoms-causes)
- [S14] [NIDDK — Symptoms & Causes of Gestational Diabetes](https://www.niddk.nih.gov/health-information/diabetes/overview/what-is-diabetes/gestational/symptoms-causes)

## Đánh giá tự động

| Chỉ số | RAG thường (TF-IDF, câu hỏi gốc) | RAG + dịch từ khóa VI→EN | GraphRAG (KG + RAG) |
|---|---|---|---|
| Coverage@4 (khái niệm đáp án có trong ngữ cảnh) | 8% | 63% | 100% |
| Source hit (nguồn đúng được trích) | 17% | 67% | 100% |
| Entity linking (câu hỏi tiếng Việt) | — | — | 100% |

| Câu hỏi | Entity | Cov. RAG | Cov. RAG+dịch | Cov. GraphRAG |
|---|---|---|---|---|
| Triệu chứng của tiểu đường tuýp 1 là gì? | ✓ | 0% | 100% | 100% |
| Các dấu hiệu thường gặp của bệnh tiểu đường? | ✓ | 0% | 40% | 100% |
| Yếu tố nguy cơ của tiểu đường tuýp 2 là gì? | ✓ | 0% | 60% | 100% |
| Bệnh tiểu đường gây ra những biến chứng gì? | ✓ | 0% | 33% | 100% |
| Làm sao phòng ngừa tiểu đường tuýp 2? | ✓ | 0% | 100% | 100% |
| Khát nhiều và tiểu nhiều là dấu hiệu của bệnh gì? | ✓ | 0% | 100% | 100% |
| Nguyên nhân gây tiểu đường tuýp 1? | ✓ | 0% | 0% | 100% |
| Tiểu đường thai kỳ có những yếu tố nguy cơ nào? | ✓ | 0% | 100% | 100% |
| Nhiễm toan ceton DKA có triệu chứng gì? | ✓ | 100% | 100% | 100% |
| Người bệnh tiểu đường cần theo dõi xét nghiệm gì? | ✓ | 0% | 40% | 100% |
| Kiểm soát bệnh tiểu đường tuýp 2 bằng cách nào? | ✓ | 0% | 33% | 100% |
| tieu duong co bien chung o than va mat khong? | ✓ | 0% | 50% | 100% |

*Lưu ý:* bộ câu hỏi nhỏ (12 câu), đáp án tham chiếu lấy từ chính 4 nguồn nên chỉ minh họa xu hướng, chưa phải benchmark.