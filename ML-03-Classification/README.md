# RoV Heroes Decision Tree Classifier

โมเดลจำแนกบทบาทหลัก (Primary Role) ของฮีโร่ RoV จากค่าสเตตัสพื้นฐานด้วย **Decision Tree** พร้อมเปรียบเทียบระหว่างโมเดลเริ่มต้น (Baseline) และโมเดลที่ปรับจูนไฮเปอร์พารามิเตอร์ด้วย 5-fold Stratified Cross-Validation (`GridSearchCV`)

## โครงสร้างโปรเจกต์

```text
rov-hero-dt/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   └── rov_heroes.csv
├── outputs/
│   ├── accuracy_vs_depth.png
│   ├── baseline_vs_tuned.png
│   ├── confusion_matrix_tuned.png
│   ├── confusion_matrix.png
│   ├── decision_tree.jpg
│   └── feature_importance.png
└── src/
    ├── __init__.py
    ├── data.py
    ├── model.py
    ├── evaluate.py
    ├── plots.py
    └── train.py
รายละเอียดแต่ละโมดูล
src/data.py: โหลดข้อมูลจาก CSV ทำความสะอาดชื่อฮีโร่ (เช่น แก้ Sinrstrea เป็น Sinestrea) ลบค่าว่าง/ซ้ำ สร้าง primary_role และ uses_mana แล้วแบ่งข้อมูลแบบ Stratified (80/20)

src/model.py: เทรน Decision Tree แบบไม่จำกัดพารามิเตอร์ (Baseline) และค้นหาพารามิเตอร์ที่ดีที่สุดด้วย GridSearchCV

src/evaluate.py: คำนวณ Accuracy, Weighted Precision, Recall, F1-score และจำนวนโหนด พร้อมพิมพ์สรุปผล

src/plots.py: สร้างและบันทึกกราฟประเมินผลและโครงสร้างต้นไม้ตัดสินใจ

src/train.py: จุดรันหลักของ pipeline (รองรับ --data และ --out)

การติดตั้งและใช้งาน
ติดตั้งไลบรารีที่จำเป็น:

Bash
pip install -r requirements.txt
รันการเทรนและสร้างกราฟ:

Bash
python -m src.train --data data/rov_heroes.csv --out outputs
ฟีเจอร์และเป้าหมาย
Features (FEATURE_COLS): hp, ad, armor, mana, uses_mana (mana > 200), move_speed

Target (primary_role): fighter, tank, assassin, mage, marksman, support

ตัวอย่างผลลัพธ์
Baseline vs Tuned (outputs/baseline_vs_tuned.png): เปรียบเทียบคะแนน Accuracy, Precision, Recall และ F1 บน test set

Accuracy vs max_depth (outputs/accuracy_vs_depth.png): แสดงแนวโน้ม Train Accuracy และ 5-fold Validation Accuracy ตามความลึกของต้นไม้

Feature Importance (outputs/feature_importance.png): ความสำคัญของแต่ละฟีเจอร์ในโมเดลที่จูนแล้ว

Confusion Matrix (outputs/confusion_matrix_tuned.png, outputs/confusion_matrix.png): ตารางความคลาดเคลื่อนรายบทบาท (ทั้งจำนวนและสัดส่วน %)

Decision Tree (outputs/decision_tree.jpg): แผนภาพโครงสร้างการตัดสินใจของโมเดลที่จูนแล้ว
