"""Ontology cho Knowledge Graph bệnh tiểu đường.

Mỗi thực thể có:
  - id        : khóa duy nhất trong Neo4j
  - type      : nhãn Neo4j (Disease, Symptom, RiskFactor, Test, Complication, Treatment, BodyPart)
  - name      : tên tiếng Anh (khớp với văn bản nguồn tiếng Anh)
  - name_vi   : tên tiếng Việt (hiển thị trong câu trả lời)
  - en        : các alias tiếng Anh để nhận diện thực thể trong tài liệu nguồn
  - vi        : các alias tiếng Việt để nhận diện thực thể trong câu hỏi người dùng

Thực thể chỉ được đưa vào Knowledge Graph nếu thực sự xuất hiện trong nguồn
(3 trang web + PDF). Quan hệ chỉ được tạo khi có câu/đoạn bằng chứng trong nguồn.
"""

ENTITY_TYPES = ["Disease", "Symptom", "RiskFactor", "Test", "Complication", "Treatment", "BodyPart"]

E = lambda id, type, name, name_vi, en, vi: {  # noqa: E731
    "id": id, "type": type, "name": name, "name_vi": name_vi, "en": en, "vi": vi}

ENTITIES = [
    # ---------------- Disease ----------------
    E("diabetes", "Disease", "Diabetes", "Bệnh tiểu đường (đái tháo đường)",
      ["diabetes"], ["tiểu đường", "đái tháo đường", "dai thao duong", "tieu duong", "bệnh đường huyết"]),
    E("type1", "Disease", "Type 1 diabetes", "Tiểu đường tuýp 1",
      ["type 1 diabetes", "type 1"], ["tuýp 1", "type 1", "típ 1", "loại 1", "tuyp 1"]),
    E("type2", "Disease", "Type 2 diabetes", "Tiểu đường tuýp 2",
      ["type 2 diabetes", "type 2"], ["tuýp 2", "type 2", "típ 2", "loại 2", "tuyp 2"]),
    E("gestational", "Disease", "Gestational diabetes", "Tiểu đường thai kỳ",
      ["gestational diabetes", "during pregnancy"], ["thai kỳ", "mang thai", "mang bầu", "thai ky"]),
    E("prediabetes", "Disease", "Prediabetes", "Tiền tiểu đường",
      ["prediabetes"], ["tiền tiểu đường", "tien tieu duong"]),
    E("dka", "Complication", "Diabetic ketoacidosis (DKA)", "Nhiễm toan ceton (DKA)",
      ["diabetic ketoacidosis", "dka", "ketoacidosis"], ["nhiễm toan", "ceton", "xeton", "dka"]),

    # ---------------- Symptom ----------------
    E("frequent_urination", "Symptom", "Frequent urination", "Tiểu nhiều / đi tiểu thường xuyên",
      ["increased urination", "urinate more often", "urinating often", "pass urine", "frequent urination", "urinating more"],
      ["tiểu nhiều", "đi tiểu", "tiểu đêm", "tieu nhieu"]),
    E("thirst", "Symptom", "Increased thirst", "Khát nhiều",
      ["thirst", "thirsty"], ["khát", "khat nuoc", "uống nhiều nước"]),
    E("hunger", "Symptom", "Increased hunger", "Đói nhiều",
      ["very hungry", "hungry", "hunger", "eating more"], ["đói", "ăn nhiều", "thèm ăn"]),
    E("blurred_vision", "Symptom", "Blurred vision", "Nhìn mờ",
      ["blurred vision", "blurry vision", "vision changes"], ["nhìn mờ", "mờ mắt", "nhin mo"]),
    E("fatigue", "Symptom", "Fatigue / tiredness", "Mệt mỏi",
      ["fatigue", "tired", "very tired", "tiredness", "feeling tired", "less tired"], ["mệt", "mệt mỏi", "uể oải"]),
    E("slow_healing", "Symptom", "Sores that do not heal", "Vết thương lâu lành",
      ["sores that do not heal", "slow-healing", "heal better", "wounds"], ["lâu lành", "vết thương", "vết loét"]),
    E("infections", "Symptom", "Frequent infections", "Hay bị nhiễm trùng",
      ["frequent infections", "urinary tract infections", "skin infections", "yeast infections", "bladder infections"],
      ["nhiễm trùng", "nhiễm khuẩn", "nấm"]),
    E("weight_loss", "Symptom", "Unexplained weight loss", "Sụt cân không rõ nguyên nhân",
      ["unexplained weight loss", "losing weight", "lose weight without trying", "weight loss"],
      ["sụt cân", "giảm cân không rõ", "gầy đi"]),
    E("numbness", "Symptom", "Numbness or tingling in hands/feet", "Tê bì, ngứa ran tay chân",
      ["numbness", "tingling"], ["tê", "ngứa ran", "châm chích"]),
    E("fruity_breath", "Symptom", "Fruity-smelling breath", "Hơi thở có mùi trái cây",
      ["fruity-smelling breath", "fruity breath"], ["hơi thở", "mùi trái cây"]),
    E("nausea", "Symptom", "Nausea or vomiting", "Buồn nôn, nôn",
      ["nausea", "vomiting"], ["buồn nôn", "nôn"]),

    # ---------------- RiskFactor ----------------
    E("overweight", "RiskFactor", "Overweight / obesity", "Thừa cân, béo phì",
      ["overweight", "obesity", "obese", "excess weight", "body weight", "healthy weight"],
      ["thừa cân", "béo phì", "béo", "cân nặng", "bmi"]),
    E("inactivity", "RiskFactor", "Physical inactivity", "Ít vận động",
      ["physically inactive", "physical inactivity", "not physically active", "lack of physical activity"],
      ["ít vận động", "lười vận động", "ngồi nhiều", "không tập"]),
    E("family_history", "RiskFactor", "Family history of diabetes", "Tiền sử gia đình",
      ["family history", "parent, brother, or sister"],
      ["gia đình", "di truyền", "bố mẹ", "người thân"]),
    E("age", "RiskFactor", "Age 35 or older", "Tuổi cao (≥35)",
      ["age 35 or older", "are age 35", "older age", "35 or older", "age 45"],
      ["tuổi", "lớn tuổi", "người già", "cao tuổi"]),
    E("high_blood_pressure", "RiskFactor", "High blood pressure", "Tăng huyết áp",
      ["high blood pressure", "hypertension"], ["huyết áp cao", "tăng huyết áp", "cao huyết áp"]),
    E("cholesterol", "RiskFactor", "Abnormal cholesterol / triglycerides", "Rối loạn mỡ máu (cholesterol, triglyceride)",
      ["cholesterol", "triglyceride", "hdl"], ["mỡ máu", "cholesterol", "triglyceride", "mo mau"]),
    E("pcos", "RiskFactor", "Polycystic ovary syndrome (PCOS)", "Hội chứng buồng trứng đa nang",
      ["polycystic ovary syndrome", "pcos"], ["buồng trứng đa nang", "pcos"]),
    E("insulin_resistance", "RiskFactor", "Insulin resistance", "Kháng insulin",
      ["insulin resistance", "cannot effectively use the insulin", "don't use insulin well", "do not use insulin well"],
      ["kháng insulin", "đề kháng insulin"]),
    E("genes", "RiskFactor", "Genes / heredity", "Yếu tố gen",
      ["genes", "genetic", "gene mutation", "inherited"], ["gen", "đột biến gen"]),
    E("autoimmune", "RiskFactor", "Autoimmune reaction", "Phản ứng tự miễn",
      ["immune system", "autoimmune", "attacks and destroys"], ["tự miễn", "miễn dịch"]),
    E("tobacco", "RiskFactor", "Tobacco use / smoking", "Hút thuốc lá",
      ["tobacco", "smoking", "smoke"], ["thuốc lá", "hút thuốc"]),
    E("unhealthy_diet", "RiskFactor", "Unhealthy diet", "Chế độ ăn không lành mạnh",
      ["unhealthy diet", "sugar-sweetened", "sugar sweetened"], ["ăn uống không lành mạnh", "đồ ngọt", "nước ngọt"]),
    E("ethnicity", "RiskFactor", "Race / ethnicity", "Chủng tộc / dân tộc",
      ["african american", "hispanic", "latino", "american indian", "asian american", "pacific islander", "alaska native"],
      ["chủng tộc", "dân tộc", "người châu á"]),
    E("acanthosis", "RiskFactor", "Acanthosis nigricans", "Dày sừng gai đen",
      ["acanthosis nigricans"], ["gai đen", "acanthosis"]),
    E("depression", "RiskFactor", "Depression", "Trầm cảm",
      ["depression"], ["trầm cảm"]),

    # ---------------- Test ----------------
    E("a1c", "Test", "A1C (HbA1c) test", "Xét nghiệm HbA1c",
      ["a1c", "hba1c", "glycated haemoglobin", "glycated hemoglobin"], ["hba1c", "a1c", "đường huyết trung bình"]),
    E("fpg", "Test", "Fasting plasma glucose test", "Đường huyết lúc đói",
      ["fasting plasma glucose", "fasting glucose", "fasting blood"], ["lúc đói", "đường huyết đói", "nhịn ăn"]),
    E("ogtt", "Test", "Oral glucose tolerance test", "Nghiệm pháp dung nạp glucose",
      ["glucose tolerance test", "ogtt"], ["dung nạp glucose", "ogtt"]),
    E("blood_glucose", "Test", "Blood glucose / blood sugar check", "Đo đường huyết",
      ["blood glucose", "blood sugar", "glucose meter", "glucose level"],
      ["đường huyết", "đường máu", "glucose", "đo đường", "đường trong máu"]),
    E("bp_check", "Test", "Blood pressure check", "Đo huyết áp",
      ["blood pressure goal", "blood pressure check", "check your blood pressure", "blood pressure"], ["đo huyết áp", "huyết áp"]),
    E("eye_exam", "Test", "Dilated eye exam", "Khám mắt",
      ["eye exam", "dilated eye"], ["khám mắt"]),
    E("foot_exam", "Test", "Foot check", "Khám bàn chân",
      ["foot exam", "check your feet", "foot check"], ["khám chân", "kiểm tra bàn chân"]),
    E("kidney_test", "Test", "Kidney function tests", "Xét nghiệm chức năng thận",
      ["kidney test", "urine test", "kidney function"], ["xét nghiệm thận", "chức năng thận"]),

    # ---------------- Complication ----------------
    E("heart_disease", "Complication", "Heart disease / heart attack", "Bệnh tim, nhồi máu cơ tim",
      ["heart attack", "heart disease", "cardiovascular"], ["bệnh tim", "nhồi máu", "tim mạch", "đau tim"]),
    E("stroke", "Complication", "Stroke", "Đột quỵ", ["stroke"], ["đột quỵ", "tai biến"]),
    E("kidney_disease", "Complication", "Kidney disease / failure", "Bệnh thận, suy thận",
      ["kidney failure", "kidney disease", "kidney problems", "kidney damage", "kidneys to stop working"], ["thận", "suy thận"]),
    E("eye_disease", "Complication", "Eye disease / blindness", "Bệnh mắt, mù lòa",
      ["blindness", "eye disease", "eye problems", "vision loss", "going blind", "retinopathy", "trouble seeing"], ["mù", "bệnh mắt", "võng mạc", "mắt", "thị lực"]),
    E("nerve_damage", "Complication", "Nerve damage (neuropathy)", "Tổn thương thần kinh",
      ["nerve damage", "neuropathy", "nerves"], ["thần kinh", "tổn thương thần kinh"]),
    E("amputation", "Complication", "Lower-limb amputation", "Cắt cụt chi dưới",
      ["amputation"], ["cắt cụt", "đoạn chi"]),
    E("gum_disease", "Complication", "Teeth and gum problems", "Bệnh răng nướu",
      ["gum problems", "gum disease", "teeth"], ["răng", "nướu", "lợi"]),
    E("foot_problems", "Complication", "Foot problems / ulcers", "Biến chứng bàn chân",
      ["foot problems", "foot ulcers", "feet"], ["bàn chân", "loét chân"]),
    E("hypoglycemia", "Complication", "Low blood sugar (hypoglycemia)", "Hạ đường huyết",
      ["low blood glucose", "low blood sugar", "hypoglycemia", "hypoglycaemia"], ["hạ đường huyết", "đường huyết thấp"]),

    # ---------------- Treatment / management / prevention ----------------
    E("insulin_therapy", "Treatment", "Insulin therapy", "Điều trị bằng insulin",
      ["take insulin", "insulin injections", "need insulin", "insulin therapy", "use insulin", "insulin pump"],
      ["tiêm insulin", "điều trị insulin"]),
    E("medicines", "Treatment", "Diabetes medicines", "Thuốc điều trị tiểu đường (theo chỉ định bác sĩ)",
      ["medication", "medicines", "medicine", "metformin", "pills"], ["thuốc"]),
    E("healthy_eating", "Treatment", "Healthy eating", "Ăn uống lành mạnh",
      ["healthy diet", "healthy food", "meal plan", "healthy eating", "healthy food choices", "eating plan"], ["ăn uống", "dinh dưỡng", "chế độ ăn", "ăn gì"]),
    E("physical_activity", "Treatment", "Regular physical activity", "Vận động thể lực đều đặn",
      ["physical activity", "physically active", "move more", "exercise", "walking"],
      ["vận động", "tập thể dục", "thể dục", "tập luyện", "đi bộ"]),
    E("weight_management", "Treatment", "Weight management", "Kiểm soát cân nặng",
      ["lose weight", "losing weight", "healthy weight", "normal body weight", "weight loss"],
      ["giảm cân", "kiểm soát cân nặng"]),
    E("quit_smoking", "Treatment", "Quit smoking", "Bỏ thuốc lá",
      ["quit smoking", "stop smoking", "avoiding tobacco"], ["bỏ thuốc", "cai thuốc"]),
    E("self_management", "Treatment", "Diabetes self-management education & support", "Giáo dục tự quản lý bệnh",
      ["self-management", "health care team", "support group", "diabetes educator"],
      ["tự quản lý", "nhóm hỗ trợ", "đội ngũ y tế"]),
    E("screening", "Treatment", "Regular screening for complications", "Tầm soát biến chứng định kỳ",
      ["screening", "regular checkups", "check-ups"], ["tầm soát", "sàng lọc", "khám định kỳ"]),

    # ---------------- BodyPart / biology ----------------
    E("pancreas", "BodyPart", "Pancreas", "Tuyến tụy", ["pancreas", "beta cells"], ["tụy", "tuyến tụy"]),
    E("insulin_hormone", "BodyPart", "Insulin (hormone)", "Hormone insulin",
      ["insulin"], ["insulin"]),
    E("blood_vessels", "BodyPart", "Blood vessels", "Mạch máu", ["blood vessels"], ["mạch máu"]),
]

ENTITY_BY_ID = {e["id"]: e for e in ENTITIES}

# Quan hệ theo cặp (loại chủ thể → loại đối tượng). Chủ thể là Disease, hoặc Complication ở trang
# chuyên đề về biến chứng đó (xem builder.extract_complication_relations).
RELATION_BY_TYPE = {
    "Symptom": "HAS_SYMPTOM",
    "RiskFactor": "HAS_RISK_FACTOR",
    "Test": "DIAGNOSED_OR_MONITORED_BY",
    "Complication": "CAN_LEAD_TO",
    "Treatment": "MANAGED_BY",
    "BodyPart": "INVOLVES",
}
# Tiêu đề mục trên trang chuyên đề cho biết mục đó nói về loại quan hệ nào. Xét theo thứ tự.
HEADING_RELATIONS = [
    ("HAS_SYMPTOM", ("Symptom",), ("symptom", "warning sign")),
    ("PREVENTED_BY", ("Treatment",), ("prevent", "lower my chances", "protect", "healthy")),
    ("CAN_LEAD_TO", ("Complication",), ("problems does", "complications of", "affect my")),
    ("HAS_RISK_FACTOR", ("RiskFactor", "Treatment"), ("more likely", "most likely", "increases my chances", "cause")),
    ("DIAGNOSED_OR_MONITORED_BY", ("Test",), ("diagnose", "how can i tell")),
    ("MANAGED_BY", ("Treatment",), ("treat",)),
]
PREVENTION_TRIGGERS = ["prevent", "delay", "lower your chance", "lower your risk", "reduce your risk"]
RISK_TRIGGERS = ["risk", "more likely", "chance of developing", "cause"]

RELATION_VI = {
    "HAS_SYMPTOM": "có triệu chứng",
    "HAS_RISK_FACTOR": "có yếu tố nguy cơ",
    "DIAGNOSED_OR_MONITORED_BY": "được chẩn đoán/theo dõi bằng",
    "CAN_LEAD_TO": "có thể dẫn đến biến chứng",
    "MANAGED_BY": "được kiểm soát bằng",
    "PREVENTED_BY": "được phòng ngừa/làm chậm bằng",
    "INVOLVES": "liên quan đến",
    "IS_A": "là một dạng của",
    "INCREASES_RISK_OF": "làm tăng nguy cơ",
}

# Ý định câu hỏi tiếng Việt / tiếng Anh → loại quan hệ cần duyệt trên đồ thị.
INTENTS = {
    "HAS_SYMPTOM": ["triệu chứng", "dấu hiệu", "biểu hiện", "symptom", "sign", "nhận biết"],
    "HAS_RISK_FACTOR": ["nguy cơ", "nguyên nhân", "yếu tố", "tại sao bị", "vì sao", "ai dễ", "risk", "cause", "gây ra"],
    "DIAGNOSED_OR_MONITORED_BY": ["xét nghiệm", "chẩn đoán", "kiểm tra", "đo", "test", "diagnos", "phát hiện", "theo dõi"],
    "CAN_LEAD_TO": ["biến chứng", "hậu quả", "nguy hiểm", "ảnh hưởng", "complication", "dẫn đến", "gây hại"],
    "MANAGED_BY": ["điều trị", "chữa", "kiểm soát", "quản lý", "sống chung", "treat", "manage", "chăm sóc"],
    "PREVENTED_BY": ["phòng", "ngừa", "giảm nguy cơ", "tránh", "dự phòng", "prevent", "làm chậm"],
}
# Từ khóa tiếng Anh để mở rộng truy vấn (câu hỏi tiếng Việt → nguồn tiếng Anh)
INTENT_EN = {
    "HAS_SYMPTOM": "symptoms signs",
    "HAS_RISK_FACTOR": "risk factors causes more likely",
    "DIAGNOSED_OR_MONITORED_BY": "test diagnosis check blood glucose A1C",
    "CAN_LEAD_TO": "complications damage heart kidney eye nerve",
    "MANAGED_BY": "manage treatment care medicine insulin",
    "PREVENTED_BY": "prevent delay healthy diet physical activity weight",
}
