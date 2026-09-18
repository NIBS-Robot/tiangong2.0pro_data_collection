# 📂 Dataset & Model Directory Structure

---

## 📑 Overview Index (Task ↔ Model Path)

| Category   | Task | Model Path |
|------------|------|------------|
| ☕ Coffee | Stir | `/media/ubuntu/.../model/coffe/stir` |
| ☕ Coffee | Water Pouring | `/media/ubuntu/.../model/coffe/pour_water` |
| ☕ Coffee | Seal | `/media/ubuntu/.../model/coffe/seal_all` |
| ☕ Coffee | Take a Cup & Scan Code to Get Water | `/media/ubuntu/.../model/coffe/grab_code_addwater` |
| 🍽️ Restaurant evt1b (No Skill) | One-Handed Bowl Grabbing | `/media/ubuntu/.../model/restaurant/evt1b/danshouzhuwan` |
| 🍽️ Restaurant evt1b (No Skill) | Bean Sorting 1 | `/media/ubuntu/.../model/restaurant/evt1b/yao1shaodouzi` |
| 🍽️ Restaurant evt1b (No Skill) | Bean Sorting 2 | `/media/ubuntu/.../model/restaurant/evt1b/yaoman1shaodouzi` |
| 🍽️ Restaurant evt1b (No Skill) | Bean Sorting 3 | `/media/ubuntu/.../model/restaurant/evt1b/yaoman4` |
| 🍽️ Restaurant evt1b (No Skill) | Bean Sorting 4 | `/media/ubuntu/.../model/restaurant/evt1b/yaoman4zhuashaozi` |
| 🍽️ Restaurant evt1b (No Skill) | Clean | `/media/ubuntu/.../model/restaurant/evt1b/shuangshoudasao` |
| 🍽️ Restaurant evt1b (Skill) | Cooking 1 | `/media/ubuntu/.../model/restaurant/evt1b/skill/service_rice` |
| 🍽️ Restaurant evt1b (Skill) | Cooking 2 | `/media/ubuntu/.../model/restaurant/evt1b/skill/service_rice2` |
| 🍽️ Restaurant evt1b (Skill) | Bean Sorting (Skill) | `/media/ubuntu/.../model/restaurant/evt1b/skill/yaoman4zhuashaozi` |
| 🍴 Restaurant evt11 (Skill) | Holding Plates with Both Hands | `/media/ubuntu/.../model/restaurant/evt11/duanpanzi` |
| 🍴 Restaurant evt11 (Skill) | Loading Task 1 | `/media/ubuntu/.../model/restaurant/evt11/shangliao1` |
| 🍴 Restaurant evt11 (Skill) | Loading Task 2 | `/media/ubuntu/.../model/restaurant/evt11/shangliao2` |
| 🍴 Restaurant evt11 (Skill) | Cooking 1~6 | `/media/ubuntu/.../model/restaurant/evt11/skill/service_rice_*` |
| 🍴 Restaurant evt11 (Skill) | Feeding box | `/media/ubuntu/.../model/restaurant/evt11/skill/shangliao_*` |
| 🍴 Restaurant evt11 (Skill) | Charge | `/media/ubuntu/.../model/restaurant/evt11/skill/chongdian_*` |

---

## ☕ Coffee

### ◽ No Skill  
Path: `/media/ubuntu/fc5d16ee-1ff6-413b-af69-a0bc3e62a042/coffe`

#### 🌀 Stir  
| Dataset | Description |
|---------|-------------|
| dataset_2025-04-30_16-12-47 | 100 ep, tar |
| dataset_2025-05-06_17-06-53 | 400 ep, tar |
| dataset_2025-05-14_10-43-28 | 300 ep, source+tar |
| dataset_2025-05-19_14-35-35 | 150 ep, source+tar |
| dataset_2025-05-30_14-32-33 | 100 ep, source+tar |
| dataset_2025-05-30_16-23-34 | 100 ep, source+tar |
| dataset_2025-05-30_17-00-28 | 77 ep, source+tar |

**Model**: `/media/ubuntu/.../model/coffe/stir`

**Validation Metrics**:
| Verification frequency | Success Rate |
|----------------|--------------|
| 30             | 0/30         |

---

#### 💧 Water Pouring  
| Dataset | Description |
|---------|-------------|
| dataset_2025-05-14_15-59-22 | 150 ep, source+tar |
| dataset_2025-05-23_17-51-44 | 300 ep, tar |

**Model**: `/media/ubuntu/.../model/coffe/pour_water`

**Validation Metrics**:
| Verification frequency | Success Rate |
|----------------|--------------|
| 65             | 62/65        |

---

#### 🔒 Seal  
| Dataset | Description |
|---------|-------------|
| dataset_2025-05-19_17-14-55 | 150 ep, source+tar |
| dataset_2025-05-21_11-06-23 | 150 ep, source+tar |
| dataset_2025-05-22_11-16-00 | 130 ep, source+tar |
| dataset_2025-05-26_13-48-47 | 150 ep, source+tar |
| dataset_2025-05-27_10-24-57 | 100 ep, source+tar |
| dataset_2025-05-27_14-07-25 | 100 ep, source+tar |

**Model**: `/media/ubuntu/.../model/coffe/seal_all`

**Validation Metrics**:
| Verification frequency | Success Rate |
|----------------|---------------|
| 100            | 70/100        |

---

#### 🥤 Take a Cup & Scan Code to Get Water  
| Dataset | Description |
|---------|-------------|
| dataset_2025-05-28_17-32-38 | 100 ep, source+tar |
| dataset_2025-05-29_13-52-09 | 100 ep, source+tar |
| dataset_2025-05-29_15-52-50 | 100 ep, source+tar |
| dataset_2025-05-29_18-08-17 | 100 ep, source+tar |
| dataset_2025-05-30_10-52-58 | 50 ep, source+tar |
| dataset_2025-05-30_12-17-24 | 50 ep, source+tar |
| dataset_2025-06-04_10-59-13 | 100 ep, source+tar |

**Model**: `/media/ubuntu/.../model/coffe/grab_code_addwater`

**Validation Metrics**:
| Verification frequency | Success Rate |
|----------------|---------------|
| 100            | 90/100        |

---

## 🍽️ Restaurant

### evt1b (No Skill)  
Path: `/media/ubuntu/fc5d16ee-1ff6-413b-af69-a0bc3e62a042/restaurant/robot_evt1b`

#### 🥣 One-Handed Bowl Grabbing  
| Dataset | Description |
|---------|-------------|
| dataset_2025-06-05_16-11-14 | - |
| dataset_2025-06-06_10-18-25 | - |
| dataset_2025-06-06_11-46-29 | - |
| dataset_2025-06-06_15-39-22 | - |
| dataset_2025-06-06_17-35-05 | - |

**Model**: `/media/ubuntu/.../model/restaurant/evt1b/danshouzhuwan`

**Validation Metrics**:
| Verification frequency | Success Rate |
|----------------|--------------|
| 60             | 54/60        |

---

#### 🌱 Bean Sorting  
| Dataset | Description |
|---------|-------------|
| dataset_2025-06-17_16-08-54 | bean_sort1, 300 ep |
| dataset_2025-06-18_09-56-18 | bean_sort2, 300 ep |
| dataset_2025-06-19_14-14-27 | bean_sort2, 200 ep |
| dataset_2025-06-20_09-59-58 | bean_sort3, 100 ep |
| dataset_2025-06-23_10-23-53 | bean_sort3, 100 ep |
| dataset_2025-06-25_14-39-53 | source50 |
| dataset_2025-06-26_10-08-20 | source50 |
| dataset_2025-06-26_17-50-09 | bean_sort4, 100 ep |
| dataset_2025-06-30_10-11-14 | bean_sort4, 200 ep |
| dataset_2025-07-03_09-38-45 | bean_sort4, 200 ep |

**Models**:  
- bean_sort1 → `/media/ubuntu/.../model/restaurant/evt1b/yao1shaodouzi`  
- bean_sort2 → `/media/ubuntu/.../model/restaurant/evt1b/yaoman1shaodouzi`  
- bean_sort3 → `/media/ubuntu/.../model/restaurant/evt1b/yaoman4`  
- bean_sort4 → `/media/ubuntu/.../model/restaurant/evt1b/yaoman4zhuashaozi`  

**Validation Metrics**:
| models name | Verification frequency | Success Rate |
|------------|----------------|--------------|
| bean_sort1 | 20             | 18/20        |
| bean_sort2 | 30             | 18/20        |
| bean_sort3 | 30             | 16/20        |
| bean_sort4 | 10             | 2/10         |

---

#### 🧹 Clean  
| Dataset | Description |
|---------|-------------|
| dataset_2025-07-04_11-14-51 | 340 ep |

**Model**: `/media/ubuntu/.../model/restaurant/evt1b/shuangshoudasao`

**Validation Metrics**:
| Verification frequency | Success Rate |
|----------------|--------------|
| 20             | 19/20        |

---

### evt1b (Skill)

#### 🍳 Cooking  
| Dataset | Description |
|---------|-------------|
| dataset_2025-07-10_14-45-21 | 440 ep, gripper=1 |
| dataset_2025-07-14_11-56-46 | 500 ep |

**Models**:  
- `/media/ubuntu/.../model/restaurant/evt1b/skill/service_rice`  
- `/media/ubuntu/.../model/restaurant/evt1b/skill/service_rice2`

**Validation Metrics**:
| models name | Verification frequency | Success Rate |
|--------------|----------------|--------------|
| service_rice | 20             | 14/20        |
| service_rice | 30             | 24/30        |

---

#### 🌱 Bean Sorting (Skill)  
| Dataset | Description |
|---------|-------------|
| dataset_2025-07-17_09-06-21 | 173 ep |
| dataset_2025-07-22_14-38-26 | 188 ep |

**Model**: `/media/ubuntu/.../model/restaurant/evt1b/skill/yaoman4zhuashaozi`

**Validation Metrics**:
| Verification frequency | Success Rate |
|----------------|-------------|
| 10             | 8/10        |

---

## 🍴 evt11 (Skill)  
Path: `/media/ubuntu/fc5d16ee-1ff6-413b-af69-a0bc3e62a042/restaurant/robot_evt11`

#### 🍽️ Holding Plates with Both Hands  
| Dataset | Description |
|---------|-------------|
| dataset_2025-07-07_14-17-46 | 300 ep, gripper fail |
| dataset_2025-07-10_10-41-55 | 100 ep, gripper fail |

**Model**: `/media/ubuntu/.../model/restaurant/evt11/duanpanzi`

**Validation Metrics**:
| Verification frequency | Success Rate |
|----------------|-------------|
| 10             | 9/10        |

---

#### 📦 Loading Task  
| Dataset | Description |
|---------|-------------|
| dataset_2025-07-25_10-55-19 | 150 ep |
| dataset_2025-07-28_13-28-35 | 200 ep |

**Models**:  
- Task1 → `/media/ubuntu/.../model/restaurant/evt11/shangliao1`  
- Task2 → `/media/ubuntu/.../model/restaurant/evt11/shangliao2`  

**Validation Metrics**:
| models name | Verification frequency | Success Rate |
|------------|----------------|--------------|
| shangliao1 | 10             | 0/10         |
| shangliao1 | 20             | 10/20        |

---

#### 🍳 Cooking  
| Dataset | Description |
|---------|-------------|
| dataset_2025-08-13_17-24-15 | 1000 ep, action/action_filter |
| dataset_2025-08-18_10-06-11 | 1000 ep, action/action_filter |
| dataset_2025-08-19_10-23-50 | 1000 ep, action/action_filter |
| dataset_2025-08-19_10-23-50 | 1000 ep, action/action_filter |
| dataset_2025-08-20_17-48-20 | 1000 ep, action/action_filter |
| dataset_2025-08-22_15-03-05 | 1000 ep, action/action_filter |

**Models**:  
- `/media/ubuntu/.../model/restaurant/evt11/skill/service_rice_1`  
- `/media/ubuntu/.../model/restaurant/evt11/skill/service_rice_2`
- `/media/ubuntu/.../model/restaurant/evt11/skill/service_rice_3`  
- `/media/ubuntu/.../model/restaurant/evt11/skill/service_rice_4`
- `/media/ubuntu/.../model/restaurant/evt11/skill/service_rice_5`  
- `/media/ubuntu/.../model/restaurant/evt11/skill/service_rice_6`

**Validation Metrics**:
| models name | Verification frequency | Success Rate |
|--------------|----------------|--------------|
| service_rice | 20             | 16/20        |
| service_rice | 20             | 16/20        |
| service_rice | 20             | 16/20        |
| service_rice | 20             | 16/20        |
| service_rice | 20             | 16/20        |
| service_rice | 20             | 16/20        |

---

#### Feeding box  
| Dataset | Description |
|---------|-------------|
| dataset_2025-08-25_16-21-26 | 500 ep, action/action_filter |
| dataset_2025-09-08_17-16-37 | 400 ep, action/action_filter |

**Models**:  
- `/media/ubuntu/.../model/restaurant/evt11/skill/shangliao_1`  
- `/media/ubuntu/.../model/restaurant/evt11/skill/shangliao_2`

**Validation Metrics**:
| models name | Verification frequency | Success Rate |
|-------------|----------------|--------------|
| shangliao_1 | 20             | 18/20        |
| shangliao_2 | 20             | 14/20        |

---

#### Charge 
| Dataset | Description |
|---------|-------------|
| dataset_2025-08-12_17-44-26 | 200 ep, action/action_filter |
| dataset_2025-08-14_10-15-08 | 100 ep, action/action_filter |

**Models**:  
- `/media/ubuntu/.../model/restaurant/evt11/skill/chongdain_1`  
- `/media/ubuntu/.../model/restaurant/evt11/skill/chongdain_2`

**Validation Metrics**:
| models name | Verification frequency | Success Rate |
|-------------|---------------|------------|
| chongdain_1 | 5             | 0/5        |
| chongdain_2 | 5             | 0/5        |

---

#### Tea  
| Dataset | Description |
|---------|-------------|
| dataset_2025-09-12_18-17-08 | 560 ep, action/action_filter |

**Models**:  
- `/media/ubuntu/.../model/restaurant/evt11/skill/maketea_1`  
- `/media/ubuntu/.../model/restaurant/evt11/skill/maketea_2`
- `/media/ubuntu/.../model/restaurant/evt11/skill/maketea_3`

**Validation Metrics**:
| models name | Verification frequency | Success Rate |
|-------------|----------------|--------------|
| maketea_1 | 20             | 17/20        |
| maketea_2 | 20             | 16/20        |
| maketea_3 | 20             | 16/20        |

---

#### Dishes_out  
| Dataset | Description |
|---------|-------------|
| dataset_2025-09-18_10-37-22 | 150 ep, action/action_filter |

**Models**:  
- `/media/ubuntu/.../model/restaurant/evt11/skill/chucan_1`  
- `/media/ubuntu/.../model/restaurant/evt11/skill/chucan_2`
- `/media/ubuntu/.../model/restaurant/evt11/skill/chucan_3`
- `/media/ubuntu/.../model/restaurant/evt11/skill/chucan_4`

**Validation Metrics**:
| models name | Verification frequency | Success Rate |
|-------------|----------------|--------------|
| chucan_1 | 20             | 16/20        |
| chucan_2 | 20             | 16/20        |
| chucan_3 | 20             | 6/20        |
| chucan_4 | 20             | 16/20        |

---

#### Desktop_organization  
| Dataset | Description |
|---------|-------------|
| dataset_2025-09-26_11-54-52 | 210 ep, action/action_filter |

**Models**:  
- `/media/ubuntu/.../model/restaurant/evt11/zhuomianzhengli`  

**Validation Metrics**:
| models name | Verification frequency | Success Rate |
|-------------|----------------|--------------|
| chucan_1 | 20             | 16/20        |

---