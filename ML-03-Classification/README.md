# ML-03-classification

โครงการจำแนกบทบาทฮีโร่ RoV ด้วย Decision Tree (`MultiOutputClassifier` ครอบ `DecisionTreeClassifier`) โดยใช้ค่าสเตตัสพื้นฐานจาก `rov_heroes.csv` เพื่อจำแนก 6 บทบาทแบบ Multi-label ได้แก่ `fighter`, `tank`, `assassin`, `mage`, `marksman` และ `support` ครอบคลุมตั้งแต่การตรวจสอบข้อมูล การเตรียมข้อมูล การสร้างฟีเจอร์ การเปรียบเทียบโมเดล Baseline กับ Tuned การทำ 5-fold Cross-Validation การวิเคราะห์ความลึกของต้นไม้ ไปจนถึงการสร้างกราฟสรุปผล

### ข้อมูลและการตั้งค่าการทดลอง

| รายการ | รายละเอียด |
| --- | --- |
| ชุดข้อมูล | `rov_heroes.csv` (สเตตัสพื้นฐานและป้ายกำกับบทบาทแบบ Multi-label ของฮีโร่ RoV) |
| ข้อมูลดิบ | ฮีโร่ไม่ซ้ำกัน 129 ตัว (หลังตัดช่องว่าง แก้คำสะกด `Sinrstrea` → `Sinestrea` และลบแถวซ้ำ) |
| ฮีโร่หลายบทบาท | 49 ตัวที่มีผลรวมคอลัมน์บทบาท `sum > 1` |
| การเตรียมข้อมูล | ลบคอลัมน์คงที่ (`ap`, `mr`) และเพิ่มฟีเจอร์บูลีน `uses_mana` (`mana > 0`) |
| ฟีเจอร์ที่ใช้ | `hp`, `ad`, `armor`, `mana`, `move_speed`, `uses_mana` |
| เป้าหมาย (Labels) | เมทริกซ์ไบนารี 6 บทบาท: `fighter`, `tank`, `assassin`, `mage`, `marksman`, `support` |
| การแบ่งข้อมูล | Train / Test แบบ 80 / 20 แบ่งชั้นตามชุดคำตอบ (`random_state=42`, ชุดทดสอบ `n = 26`) |
| โมเดลที่ทดลอง | Dummy (`prior`), Baseline (`DecisionTreeClassifier`, `class_weight="balanced"`), Tuned (`GridSearchCV`) |
| การจูนพารามิเตอร์ | `GridSearchCV`, 5-fold CV, `scoring="f1_macro"` (`criterion`, `max_depth`, `min_samples_split`, `min_samples_leaf`, `ccp_alpha`) |
| ตัวชี้วัด | 5-fold CV Macro F1, `subset_acc`, `hamming_loss`, `jaccard_samples`, `f1_weighted`, `f1_macro`, TP/FP/FN/TN รายสาย, Confusion Matrix |

## ผังงานการทำงาน

```mermaid
flowchart TD
    A[โหลด rov_heroes.csv] --> B[ตรวจสอบและทำความสะอาดชื่อ / ข้อมูลซ้ำ]
    B --> C[ลบคอลัมน์คงที่ และสร้าง uses_mana]
    C --> D[แบ่งข้อมูล Train/Test 80/20 แบบ Stratified]
    D --> E[เทรน Dummy และ Baseline MultiOutputClassifier]
    D --> F[จูนพารามิเตอร์ด้วย GridSearchCV 5-fold CV]
    F --> G[ประเมินผลบน Test Set และตารางรายสาย]
    G --> H[บันทึกกราฟและ Feature Importance]
```

## โครงสร้างโปรเจกต์

```text
ML-03-classification/
├── README.md
├── rov_heroes.csv
├── train_rov_dt.py
└── outputs/
    ├── confusion_matrix_tuned_4.png
    ├── feature_importance_3.png
    └── f1_vs_depth_4.png
```

### ผลการจำแนก

| โมเดล | 5-fold CV Macro F1 | Test `subset_acc` | Test `hamming_loss` | Test `jaccard_samples` | Test `f1_weighted` | Test `f1_macro` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dummy (`prior`) | 0.000 | 0.000 | 0.231 | 0.000 | 0.000 | 0.000 |
| Decision Tree, baseline | 0.478 | 0.192 | 0.244 | 0.372 | 0.430 | 0.415 |
| Decision Tree, tuned | **0.544** | 0.154 | 0.263 | 0.356 | **0.456** | **0.462** |

| บทบาท (test, `n = 26`) | Support | TP | FP | FN | TN | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fighter` | 7 | 6 | 9 | 1 | 10 | 0.400 | 0.857 | 0.545 |
| `tank` | 5 | 3 | 2 | 2 | 19 | 0.600 | 0.600 | 0.600 |
| `assassin` | 8 | 2 | 6 | 6 | 12 | 0.250 | 0.250 | 0.250 |
| `mage` | 7 | 3 | 5 | 4 | 14 | 0.375 | 0.429 | 0.400 |
| `marksman` | 5 | 3 | 1 | 2 | 20 | 0.750 | 0.600 | 0.667 |
| `support` | 4 | 1 | 3 | 3 | 19 | 0.250 | 0.250 | 0.250 |

**สรุปผล:** การจูนพารามิเตอร์ช่วยให้ค่า 5-fold CV Macro F1 เพิ่มขึ้นจาก `0.478` เป็น `0.544` และ Test Macro F1 เพิ่มขึ้นจาก `0.415` เป็น `0.462` บนชุดทดสอบ สาย `marksman` (F1 `0.667`) และ `tank` (F1 `0.600`) แยกได้ชัดเจนที่สุด ขณะที่ `assassin` และ `support` (F1 `0.250`) ยังจำแนกได้ยากเนื่องจากสเตตัสพื้นฐานซ้อนทับกันและจำนวนตัวอย่างน้อย

<table>
  <tr>
    <td align="center" width="50%"><img src="outputs/confusion_matrix_tuned_4.png" alt="Confusion matrix ของโมเดลที่จูนแล้ว"></td>
    <td align="center" width="50%"><img src="outputs/feature_importance_3.png" alt="Feature importance ของโมเดลที่จูนแล้ว"></td>
  </tr>
  <tr>
    <td align="center"><b>Confusion matrix (tuned)</b><br/>โมเดลทาย <code>fighter</code> ได้แม่นยำที่สุด (6 ตัว) แต่มีแนวโน้มดึง <code>assassin</code>, <code>mage</code> และ <code>tank</code> มาเป็น <code>fighter</code> ด้วย</td>
    <td align="center"><b>Feature importance (tuned tree)</b><br/><code>hp</code> (~0.302) และ <code>mana</code> (~0.269) มีความสำคัญสูงสุด ตามด้วย <code>move_speed</code> และ <code>ad</code></td>
  </tr>
</table>

---

### การจูนพารามิเตอร์ของ Decision Tree

| พารามิเตอร์ | ช่วงที่ค้นหา | ผลกระทบต่อผลลัพธ์ |
| --- | --- | --- |
| `criterion` | `gini`, `entropy` | กำหนดเกณฑ์วัดความไม่บริสุทธิ์ในการแยกโหนดของแต่ละบทบาท |
| `max_depth` | `2, 3, 4, 5, 6` | ตัวแปรหลักในการคุม Overfitting โดย CV Macro F1 พีคช่วงความลึก 5–6 |
| `min_samples_split` | `2, 4, 6` | ลดการแตกโหนดย่อยเกินไปในกลุ่มบทบาทที่มีจำนวนน้อย |
| `min_samples_leaf` | `1, 2, 3, 4` | ทำให้ค่าทำนายในใบไม้เรียบขึ้นสำหรับบทบาทเสียงข้างน้อย |
| `ccp_alpha` | `0.0, 0.001, 0.005, 0.01` | ทำ Cost-complexity pruning เพื่อเพิ่มความเสถียรในการทำนาย |

**ข้อสรุป:** การจำกัดความลึกของต้นไม้ร่วมกับ `class_weight="balanced"` และ `MultiOutputClassifier` ช่วยรักษา Recall ของบทบาทผสมได้ดีกว่าต้นไม้ที่ปล่อยลึกอิสระ แต่ค่า `subset_acc` (`0.154`) ยังต่ำเพราะการทายทั้ง 6 ป้ายกำกับให้ถูกพร้อมกันในครั้งเดียวบน `n = 26` ค่อนข้างเข้มงวด

<table>
  <tr>
    <td align="center" width="100%"><img src="outputs/f1_vs_depth_4.png" alt="Macro F1 vs max_depth"></td>
  </tr>
  <tr>
    <td align="center"><b>Macro F1 vs max_depth</b><br/>คะแนน Train Macro F1 เพิ่มขึ้นต่อเนื่องจนแตะราว ~0.94 ขณะที่ 5-fold Validation Macro F1 พีคแถวความลึก 5–6 (~0.54) แล้วทรงตัว</td>
  </tr>
</table>

---

## เครื่องมือที่ใช้

- Python
- NumPy
- pandas
- scikit-learn
- Matplotlib

## การติดตั้งและวิธีใช้งาน

```bash
python -m venv .venv
source .venv/bin/activate   # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install numpy pandas matplotlib scikit-learn
python train_rov_dt.py
```

## สรุป

โมเดล Multi-label Decision Tree ทำคะแนน 5-fold CV Macro F1 ได้ `0.544` และ Test Macro F1 ได้ `0.462` บน `rov_heroes.csv` ดีกว่าทั้ง Dummy และ Baseline สเตตัสพื้นฐานอย่าง `hp`, `mana`, `move_speed` และ `ad` ช่วยแยกภาพรวมของบทบาทได้ระดับหนึ่ง แต่หากต้องการยกระดับความแม่นยำควรเพิ่มฟีเจอร์เชิงโดเมน (เช่น ระยะโจมตี ประเภทดาเมจ หรือ CC) หรือลองโมเดลกลุ่ม Ensemble เช่น `RandomForestClassifier` และ `ExtraTreesClassifier`
